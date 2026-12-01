"""MLflow 기록 도우미.

MLflow 가 설치돼 있지 않으면 아무것도 하지 않는다 (기존 실행 명령과 결과는 그대로).
기록 위치: 프로젝트 루트의 mlflow.db (메타데이터) + mlruns/ (그래프, CSV 등 파일)
보기:     mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_URI = f"sqlite:///{ROOT / 'mlflow.db'}"

try:
    import mlflow
except ImportError:  # 선택 의존성
    mlflow = None


def enabled() -> bool:
    return mlflow is not None


def _experiment(name: str) -> None:
    mlflow.set_tracking_uri(DB_URI)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT / "mlruns" / name).as_uri())
    mlflow.set_experiment(name)


@contextmanager
def run(experiment: str, name: str, params: dict | None = None, tags: dict | None = None):
    """새 run 을 연다. 이미 열린 run 이 있으면 그 안에 중첩한다. run_id 를 돌려준다."""
    if mlflow is None:
        yield None
        return
    nested = mlflow.active_run() is not None
    if not nested:
        _experiment(experiment)
    with mlflow.start_run(run_name=name, nested=nested, tags=tags) as r:
        if params:
            mlflow.log_params(params)
        yield r.info.run_id


def log_metrics_to(run_id: str, metrics: dict) -> None:
    """이미 끝난 run 에 지표를 덧붙인다 (예: 학습 run 에 시뮬레이션 성과 추가)."""
    if mlflow is None or run_id is None:
        return
    client = mlflow.MlflowClient(DB_URI)
    for k, v in metrics.items():
        client.log_metric(run_id, k, float(v))


def log_metrics(metrics: dict, step: int | None = None) -> None:
    if mlflow is not None and mlflow.active_run() is not None:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)


def log_artifact(path: Path) -> None:
    if mlflow is not None and mlflow.active_run() is not None:
        mlflow.log_artifact(str(path))
