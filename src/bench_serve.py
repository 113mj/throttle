"""추론 API 벤치마크: 실제 서버(uvicorn)를 띄우고 HTTP 로 요청해 왕복 지연시간과 처리량을 잰다.

  1. 일치 확인: 시뮬레이션 구간 노출을 API 로 보내 train.py 예측값(preds.parquet)과 비교
  2. 지연시간 분해 (클라이언트 1개): 서버가 응답 헤더(Server-Timing)로 알려준 입력 변환, 모델 계산
     시간과, 클라이언트가 잰 왕복 시간의 나머지(HTTP, JSON, 요청 검증, 응답 생성)
  3. 부하 (연결 16개): 처리량과 p99. 서버 프로세스 1개 / 4개

ONNX 스레드는 1개. 클라이언트도 같은 컴퓨터(8코어)에서 돌아 CPU 를 나눠 쓴다.
Python 클라이언트 하나로 연결 16개를 열면 클라이언트가 먼저 막힌다(모델이 없는 /health 도 같은 처리량).
그래서 부하는 클라이언트 프로세스 4개 x 연결 4개로 나눠 건다.

출력:
  reports/serve_benchmark.csv
  reports/figures/serve_latency.png
"""
import asyncio
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import httpx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tracking
from train import CAT_COLS

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
ENCODERS = ["pandas", "fast"]
BATCH_SIZES = [1, 32, 256]
CLIENT_PROCS, CONNS_PER_PROC = 4, 4     # 부하: 연결 16개
WORKERS = [1, 4]                         # 부하 시 서버 프로세스 수
BENCH_SECONDS = 4.0
WARMUP_SECONDS = 0.5
TARGET_QPS = 30_000_000 / 86400  # 하루 3,000만 건 ≈ 초당 347건
FIELDS = [*CAT_COLS, "time_since_last_click"]


class Server:
    def __init__(self, encoder: str, workers: int = 1):
        env = {**os.environ, "SERVE_ENCODER": encoder}
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "serve:app", "--app-dir", str(ROOT / "src"),
             "--port", str(PORT), "--log-level", "warning", "--workers", str(workers)], env=env)
        for _ in range(100):
            try:
                if httpx.get(URL + "/health").json()["encoder"] == encoder:
                    return
            except httpx.TransportError:
                time.sleep(0.1)
        self.close()
        raise RuntimeError("서버가 뜨지 않았다")

    def close(self):
        self.proc.terminate()
        self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def bodies(df: pd.DataFrame, bs: int, n: int = 200) -> list[bytes]:
    """bs 개씩 묶은 요청 본문을 미리 JSON 으로 만들어 둔다 (클라이언트 직렬화 비용 제외)."""
    recs = df[FIELDS].astype(int).to_dict("records")
    return [json.dumps({"impressions": recs[i * bs:(i + 1) * bs]}).encode() for i in range(n)]


def server_timing(h: str) -> dict:
    return {k: float(v.split("=")[1]) for k, v in (p.strip().split(";") for p in h.split(","))}


async def load(payloads: list[bytes], concurrency: int, start_at: float, seconds: float) -> list[tuple]:
    """start_at(벽시계)부터 WARMUP 후 seconds 동안 concurrency 개 연결로 쉬지 않고 요청.
    (왕복 ms, encode ms, model ms) 목록. 여러 프로세스가 같은 구간을 재도록 시작 시각을 맞춘다."""
    out, i = [], 0
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=URL, limits=limits, timeout=30) as client:
        await asyncio.sleep(max(0.0, start_at - time.time()))
        t_rec = time.perf_counter() + WARMUP_SECONDS
        t_end = t_rec + seconds

        async def worker():
            nonlocal i
            while time.perf_counter() < t_end:
                body = payloads[i % len(payloads)]
                i += 1
                t0 = time.perf_counter()
                r = await client.post("/predict", content=body, headers={"Content-Type": "application/json"})
                t1 = time.perf_counter()
                r.raise_for_status()
                if t0 >= t_rec and t1 <= t_end:
                    st = server_timing(r.headers["Server-Timing"])
                    out.append((1e3 * (t1 - t0), st["encode"], st["model"]))

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    return out


def _proc_load(args) -> list[tuple]:
    return asyncio.run(load(*args))


def measure(payloads: list[bytes], procs: int, conns: int) -> list[tuple]:
    """procs 개 클라이언트 프로세스 x conns 개 연결."""
    start_at = time.time() + (2.0 if procs > 1 else 0.0)   # 프로세스가 뜰 시간
    if procs == 1:
        return _proc_load((payloads, conns, start_at, BENCH_SECONDS))
    with ProcessPoolExecutor(procs) as ex:
        parts = ex.map(_proc_load, [(payloads, conns, start_at, BENCH_SECONDS)] * procs)
        return [r for part in parts for r in part]


def summarize(rec: list[tuple], bs: int) -> dict:
    lat, enc_ms, model_ms = map(np.array, zip(*rec))
    r = {"requests_per_sec": len(rec) / BENCH_SECONDS, "rows_per_sec": len(rec) * bs / BENCH_SECONDS,
         "latency_p50_ms": np.percentile(lat, 50), "latency_p99_ms": np.percentile(lat, 99),
         "latency_mean_ms": lat.mean(), "encode_ms": enc_ms.mean(), "model_ms": model_ms.mean(),
         "other_ms": lat.mean() - enc_ms.mean() - model_ms.mean()}
    r["x_target"] = r["rows_per_sec"] / TARGET_QPS
    return r


def check_against_training(df: pd.DataFrame) -> float:
    """API 출력 == train.py 가 시뮬레이터에 넘긴 예측값."""
    preds = pd.read_parquet(ROOT / "artifacts/preds.parquet").set_index("row_id")
    sample = df.sample(5000, random_state=0)
    got = []
    for chunk in np.array_split(np.arange(len(sample)), 10):
        recs = sample.iloc[chunk][FIELDS].astype(int).to_dict("records")
        got += httpx.post(URL + "/predict", json={"impressions": recs}).json()["pcvr"]
    return float(np.abs(np.array(got) - preds.loc[sample.index, "mlp"].to_numpy()).max())


def main() -> None:
    df = pd.read_parquet(ROOT / "data/sample.parquet")
    sim = df[df.split == "sim"].sample(frac=1, random_state=0)
    payloads = {bs: bodies(sim, bs) for bs in BATCH_SIZES}

    # (입력 변환, 서버 프로세스, 클라이언트 프로세스, 프로세스당 연결)
    configs = [(e, 1, 1, 1) for e in ENCODERS]                                  # 지연시간 분해
    configs += [(e, w, CLIENT_PROCS, CONNS_PER_PROC) for e in ENCODERS for w in WORKERS
                if not (e == "pandas" and w > 1)]                                # 부하
    rows, diff = [], None
    for encoder, workers, procs, conns in configs:
        with Server(encoder, workers):
            if diff is None and encoder == "fast":
                diff = check_against_training(sim)
                print(f"API vs train.py 예측: 5,000건 최대 차이 {diff:.2e}")
                assert diff < 1e-5, "API 출력이 학습 시 예측과 다르다"
            for bs in BATCH_SIZES:
                r = {"encoder": encoder, "workers": workers, "connections": procs * conns, "batch_size": bs,
                     **summarize(measure(payloads[bs], procs, conns), bs)}
                rows.append(r)
                print(f"  {encoder:6s} workers={workers} conns={r['connections']:<3} bs={bs:<4}"
                      f"{r['rows_per_sec']:>10,.0f} rows/s  p50={r['latency_p50_ms']:.2f}ms "
                      f"p99={r['latency_p99_ms']:.2f}ms  [encode {r['encode_ms']:.3f} / "
                      f"model {r['model_ms']:.3f} / 그 외 {r['other_ms']:.3f} ms]")
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS / "serve_benchmark.csv", index=False)
    plot(table, REPORTS / "figures/serve_latency.png")

    with tracking.run("serving", "bench_serve", params={
            "onnx_threads": 1, "bench_seconds": BENCH_SECONDS, "check_max_diff": diff,
            "client_procs": CLIENT_PROCS, "conns_per_proc": CONNS_PER_PROC}):
        one = table.query("encoder == 'fast' and connections == 1 and batch_size == 1").iloc[0]
        tracking.log_metrics({"max_rows_per_sec": table.rows_per_sec.max(),
                              "single_p50_ms": one.latency_p50_ms, "single_p99_ms": one.latency_p99_ms})
        for f in (REPORTS / "serve_benchmark.csv", REPORTS / "figures/serve_latency.png"):
            tracking.log_artifact(f)


def plot(table: pd.DataFrame, path: Path) -> None:
    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    parts = {"model_ms": ("model (ONNX)", "#eb6834"), "encode_ms": ("input encoding", "#2a78d6"),
             "other_ms": ("HTTP, JSON, validation", "#c9c7c1")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=surface)

    t = table[table.connections == 1].reset_index(drop=True)
    labels = [f"{e}\nbatch {b}" for e, b in zip(t.encoder, t.batch_size)]
    left = np.zeros(len(t))
    for col, (name, c) in parts.items():
        a1.barh(labels, t[col], left=left, color=c, height=0.6, label=name)
        left += t[col].to_numpy()
    for y, v in enumerate(left):
        a1.text(v, y, f" {v:.2f} ms", va="center", color=ink2)
    a1.invert_yaxis()
    a1.set_xlim(0, left.max() * 1.25)
    a1.set_title("Mean request latency, 1 client", color=ink, loc="left")
    a1.set_xlabel("ms", color=ink2)
    a1.legend(frameon=False, labelcolor=ink2, loc="lower right")

    n = CLIENT_PROCS * CONNS_PER_PROC
    lines = {("pandas", 1): "#2a78d6", ("fast", 1): "#eb6834", ("fast", 4): "#1baf7a"}
    for (e, w), c in lines.items():
        s = table[(table.encoder == e) & (table.workers == w) & (table.connections == n)]
        a2.plot(s.batch_size, s.rows_per_sec, "-o", color=c, lw=2, ms=5)
        a2.annotate(f"{e}, {w} worker" + ("s" if w > 1 else ""), (s.batch_size.iloc[-1], s.rows_per_sec.iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", color=ink2)
    a2.axhline(TARGET_QPS, color=ink2, ls="--", lw=1)
    a2.annotate(f"target {TARGET_QPS:,.0f} rows/s (30M/day)", (1, TARGET_QPS), xytext=(0, 5),
                textcoords="offset points", color=ink2)
    a2.set(xscale="log", yscale="log")
    a2.margins(x=0.25)
    a2.set_title(f"Throughput over HTTP, {n} connections", color=ink, loc="left")
    a2.set_xlabel("impressions per request", color=ink2)
    a2.set_ylabel("impressions / sec (1 ONNX thread per worker)", color=ink2)

    for ax in (a1, a2):
        ax.set_facecolor(surface)
        ax.grid(color=grid, lw=0.8)
        ax.tick_params(colors=ink2)
        for sp in ax.spines.values():
            sp.set_visible(False)
    a1.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
