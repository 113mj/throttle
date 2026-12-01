"""추론 API: 학습 코드와 같은 입력 변환, PyTorch 와 같은 출력, /decide 판단 규칙.

데이터 없이 작은 가짜 인코더와 모델을 만들어 ONNX 로 내보낸 뒤 확인한다.
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from export_onnx import Serving
from serve import Impression, create_app, encode_fast, encode_pandas
from train import CAT_COLS, PCVRNet, encode, fit_encoders, load_encoders

N = 300


@pytest.fixture(scope="module")
def fake():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.integers(0, 20, 5000) for c in CAT_COLS})
    df["time_since_last_click"] = np.where(rng.random(5000) < 0.3, -1, rng.integers(0, 10**6, 5000))
    enc = fit_encoders(df)
    sizes = [len(enc["vocab"][c]) + 1 for c in CAT_COLS]
    torch.manual_seed(0)
    model = Serving(PCVRNet(sizes), logit_offset=-1.5).eval()
    # 평가 행: 학습 때 없던 범주(OOV), 클릭 이력 없음(-1), 0초 를 섞는다
    rows = pd.DataFrame({c: rng.integers(0, 40, N) for c in CAT_COLS})
    rows["time_since_last_click"] = np.where(rng.random(N) < 0.3, -1, rng.integers(0, 10**6, N))
    rows.loc[0, "time_since_last_click"] = 0
    return enc, model, rows


@pytest.fixture(scope="module")
def paths(fake, tmp_path_factory):
    enc, model, rows = fake
    d = tmp_path_factory.mktemp("serve")
    (d / "encoders.json").write_text(json.dumps(enc))
    cats, num = encode(rows, enc)
    torch.onnx.export(model, (torch.from_numpy(cats[:2]), torch.from_numpy(num[:2])), d / "m.onnx",
                      input_names=["cats", "num"], output_names=["pcvr"],
                      dynamic_axes={"cats": {0: "batch"}, "num": {0: "batch"}, "pcvr": {0: "batch"}},
                      opset_version=17, dynamo=False)
    return d / "m.onnx", d / "encoders.json"


def payload(rows: pd.DataFrame, **extra) -> dict:
    return {"impressions": [{k: int(v) for k, v in r.items()} for r in rows.to_dict("records")], **extra}


def test_fast_encoder_matches_training_encode(fake, paths):
    _, _, rows = fake
    enc = load_encoders(paths[1])   # 서버처럼 JSON 에서 다시 읽은 인코더로
    imps = [Impression(**r) for r in payload(rows)["impressions"]]
    for fn in (encode_fast, encode_pandas):
        cats, num = fn(imps, enc)
        ref_cats, ref_num = encode(rows, enc)
        np.testing.assert_array_equal(cats, ref_cats)
        np.testing.assert_array_equal(num, ref_num)


@pytest.mark.parametrize("encoder", ["fast", "pandas"])
def test_predict_matches_pytorch(fake, paths, encoder):
    enc, model, rows = fake
    client = TestClient(create_app(*paths, encoder=encoder))
    r = client.post("/predict", json=payload(rows))
    assert r.status_code == 200
    with torch.no_grad():
        ref = model(*map(torch.from_numpy, encode(rows, enc))).numpy()
    np.testing.assert_allclose(r.json()["pcvr"], ref, atol=1e-6)
    timing = r.headers["Server-Timing"]
    assert "encode;dur=" in timing and "model;dur=" in timing


def test_decide_uses_score_threshold(fake, paths):
    _, _, rows = fake
    client = TestClient(create_app(*paths))
    cost = np.random.default_rng(1).uniform(1e-5, 1e-3, N)
    body = payload(rows, threshold=200.0)
    for imp, c in zip(body["impressions"], cost):
        imp["cost"] = float(c)
    out = client.post("/decide", json=body).json()
    p, score = np.array(out["pcvr"]), np.array(out["score"])
    np.testing.assert_allclose(score, p / cost, rtol=1e-6)
    assert out["show"] == (score >= 200.0).tolist()
    assert 0 < sum(out["show"]) < N        # 임계값이 실제로 일부만 거른다


def test_decide_rejects_missing_cost(fake, paths):
    _, _, rows = fake
    client = TestClient(create_app(*paths))
    r = client.post("/decide", json=payload(rows.head(3), threshold=1.0))
    assert r.status_code == 422
