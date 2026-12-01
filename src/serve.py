"""pCVR 추론 API (FastAPI + ONNX Runtime).

  uvicorn serve:app --app-dir src --port 8000
  curl -s localhost:8000/predict -H 'Content-Type: application/json' \
       -d '{"impressions": [{"campaign": 18975823, "cat1": 138937, "time_since_last_click": 8879}]}'

POST /predict  노출 목록 -> 보정된 pCVR (ONNX 그래프에 sigmoid 와 보정이 들어 있다)
POST /decide   노출 목록 + 비용 + 임계값 -> 점수(pCVR / 비용)와 노출 여부 (시뮬레이터의 판단 규칙과 같다)
GET  /health

입력 변환은 두 가지를 고를 수 있다 (환경 변수 SERVE_ENCODER).
  pandas : 학습 코드의 train.encode 를 그대로 쓴다 (DataFrame 을 만든다)
  fast   : 같은 계산을 dict 조회와 numpy 로 직접 한다 (기본값). 결과는 pandas 와 같다 (tests/test_serve.py)
응답 헤더 Server-Timing 에 입력 변환(encode)과 모델 계산(model) 시간을 ms 로 넣는다.
"""
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field

from train import CAT_COLS, encode, load_encoders

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


class Impression(BaseModel):
    campaign: int
    cat1: int = 0
    cat2: int = 0
    cat3: int = 0
    cat4: int = 0
    cat5: int = 0
    cat6: int = 0
    cat7: int = 0
    cat8: int = 0
    cat9: int = 0
    time_since_last_click: float = Field(-1, description="이전 클릭 후 경과 초. 클릭 이력이 없으면 -1")
    cost: float | None = Field(None, gt=0, description="/decide 에서 필요")


class PredictRequest(BaseModel):
    impressions: list[Impression] = Field(min_length=1)


class DecideRequest(PredictRequest):
    threshold: float = Field(gt=0, description="점수(pCVR / 비용) 임계값. 컨트롤러가 정한다")


def encode_fast(rows: list[Impression], enc: dict) -> tuple[np.ndarray, np.ndarray]:
    """train.encode 와 같은 결과를 DataFrame 없이 만든다."""
    vocab = [enc["vocab"][c] for c in CAT_COLS]
    cats = np.array([[v.get(getattr(r, c), 0) for c, v in zip(CAT_COLS, vocab)] for r in rows], dtype=np.int64)
    t = np.array([r.time_since_last_click for r in rows], dtype=np.float64)
    tslc = (np.log1p(np.clip(t, 0, None)) - enc["tslc_mean"]) / enc["tslc_std"]
    num = np.stack([(t >= 0).astype(np.float32), tslc.astype(np.float32)], axis=1)
    return cats, num


def encode_pandas(rows: list[Impression], enc: dict) -> tuple[np.ndarray, np.ndarray]:
    df = pd.DataFrame([r.model_dump(exclude={"cost"}) for r in rows])
    return encode(df, enc)


ENCODERS = {"fast": encode_fast, "pandas": encode_pandas}


def create_app(model_path: Path = ART / "mlp.onnx", enc_path: Path = ART / "encoders.json",
               encoder: str = "fast", threads: int = 1) -> FastAPI:
    enc = load_encoders(enc_path)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = threads
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
    encode_fn = ENCODERS[encoder]
    app = FastAPI(title="Throttle pCVR API")

    def predict(rows: list[Impression], response: Response) -> np.ndarray:
        t0 = time.perf_counter()
        cats, num = encode_fn(rows, enc)
        t1 = time.perf_counter()
        p = sess.run(None, {"cats": cats, "num": num})[0]
        t2 = time.perf_counter()
        response.headers["Server-Timing"] = f"encode;dur={1e3 * (t1 - t0):.4f}, model;dur={1e3 * (t2 - t1):.4f}"
        return p

    @app.get("/health")
    def health():
        return {"status": "ok", "model": Path(model_path).name, "encoder": encoder}

    @app.post("/predict")
    def predict_route(req: PredictRequest, response: Response):
        return {"pcvr": predict(req.impressions, response).tolist()}

    @app.post("/decide")
    def decide_route(req: DecideRequest, response: Response):
        missing = [i for i, r in enumerate(req.impressions) if r.cost is None]
        if missing:
            response.status_code = 422
            return {"detail": f"cost 가 없는 노출: {missing[:10]}"}
        p = predict(req.impressions, response)
        score = p / np.array([r.cost for r in req.impressions])
        return {"pcvr": p.tolist(), "score": score.tolist(), "show": (score >= req.threshold).tolist()}

    return app


# uvicorn serve:app 으로 띄울 때. 산출물이 없으면 (예: 테스트 환경) 만들지 않는다
app = (create_app(encoder=os.environ.get("SERVE_ENCODER", "fast"))
       if (ART / "mlp.onnx").exists() else None)
