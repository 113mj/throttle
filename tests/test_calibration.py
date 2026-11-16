"""캘리브레이션: 다운샘플링 보정식, ECE, 인코더 저장/로드."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import train
from train import downsample_negatives, encode, fit_encoders, load_encoders, metrics, sigmoid


def correct(q, w):
    """다운샘플링 보정식 p = q / (q + (1 - q) / w)."""
    return q / (q + (1 - q) / w)


def test_correction_formula_equals_logit_offset():
    # 보정식은 로짓에 log(w) 를 더하는 것과 같다 (ONNX 에 넣은 형태)
    q = np.linspace(0.001, 0.999, 999)
    logit = np.log(q / (1 - q))
    np.testing.assert_allclose(correct(q, 0.1), sigmoid(logit + np.log(0.1)), rtol=1e-12)


def test_correction_inverts_downsampling():
    # 음성을 w 비율만 남기면 관측 확률은 q = p / (p + (1 - p) w). 보정식은 이를 정확히 되돌린다
    p = np.linspace(0.001, 0.5, 500)
    w = 0.1
    q = p / (p + (1 - p) * w)
    np.testing.assert_allclose(correct(q, w), p, rtol=1e-12)


def test_downsample_negatives_keeps_all_positives():
    rng = np.random.default_rng(0)
    y = (rng.random(200_000) < 0.06).astype(int)
    idx = downsample_negatives(len(y), y, rate=0.1)
    kept = np.zeros(len(y), bool)
    kept[idx] = True
    assert kept[y == 1].all()
    assert kept[y == 0].mean() == pytest.approx(0.1, abs=0.005)


def test_downsampled_model_is_inflated_and_formula_fixes_it():
    # 실험 2 의 축소판: 다운샘플링 데이터로 학습하면 평균 예측이 부풀고, 보정식으로 돌아온다
    rng = np.random.default_rng(1)
    n = 200_000
    x = rng.normal(size=(n, 3))
    p = sigmoid(x @ np.array([0.8, -0.5, 0.3]) - 3.0)
    y = (rng.random(n) < p).astype(int)
    idx = downsample_negatives(n, y, rate=0.1)
    model = LogisticRegression(max_iter=1000).fit(x[idx], y[idx])
    q = model.predict_proba(x)[:, 1]
    assert q.mean() > 3 * y.mean()
    assert correct(q, 0.1).mean() == pytest.approx(y.mean(), rel=0.1)


def test_ece_small_when_calibrated_and_large_when_inflated():
    rng = np.random.default_rng(2)
    p = rng.beta(1, 15, size=100_000)
    y = (rng.random(len(p)) < p).astype(int)
    good = metrics(p, y)
    bad = metrics(np.clip(p * 4.5, 0, 1), y)
    assert good["ece"] < 0.005
    assert bad["ece"] > 0.1
    assert good["auc"] == pytest.approx(bad["auc"], abs=1e-3)   # 순서는 그대로라 AUC 는 같다


def test_encoders_roundtrip_through_json(tmp_path, monkeypatch):
    # JSON 은 dict 키를 문자열로 바꾼다. load_encoders 가 int 로 되돌리지 않으면 전부 OOV(0) 가 된다
    monkeypatch.setattr(train, "MIN_COUNT", 2)
    rng = np.random.default_rng(3)
    n = 1000
    df = pd.DataFrame({c: rng.integers(0, 5, n) for c in train.CAT_COLS})
    df["time_since_last_click"] = np.where(rng.random(n) < 0.5, -1, rng.integers(1, 1e5, n))
    enc = fit_encoders(df)
    path = tmp_path / "encoders.json"
    path.write_text(json.dumps(enc))
    loaded = load_encoders(path)
    cats, num = encode(df, loaded)
    np.testing.assert_array_equal(cats, encode(df, enc)[0])
    assert (cats > 0).all()

    unseen = df.head(3).assign(campaign=999)
    assert (encode(unseen, loaded)[0][:, 0] == 0).all()    # 처음 보는 범주는 0번
