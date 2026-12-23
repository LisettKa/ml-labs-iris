from contextlib import asynccontextmanager
from collections import defaultdict
import threading
import os
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from joblib import Parallel, delayed
import numpy as np

from ml_labs.service_schemas import PredictRequest, PredictResponse, HealthResponse
from ml_labs.service_core import registry, train_dummy_models

# --- Метрики ---
_metrics_lock = threading.Lock()
_metrics = defaultdict(int)


def inc(name: str, value: int = 1):
    with _metrics_lock:
        _metrics[name] += value


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        registry.get_active_model()
    except ValueError:
        print("Активной модели нет, создаем тестовые...")
        train_dummy_models()
    yield
    print("Сервис остановлен")


app = FastAPI(title="Iris ML Service (Lab7 parallel)", lifespan=lifespan)


class PredictBatchRequest(BaseModel):
    items: list[PredictRequest]
    n_jobs: int = 1


class PredictBatchResponse(BaseModel):
    predictions: list[PredictResponse]
    n_jobs: int
    elapsed_ms: float


def _predict_one(req: PredictRequest, model, version: str) -> dict:
    features = np.array(
        [[req.sepal_length, req.sepal_width, req.petal_length, req.petal_width]]
    )
    pred = int(model.predict(features)[0])
    prob = float(np.max(model.predict_proba(features)))
    class_names = ["setosa", "versicolor", "virginica"]
    return {
        "prediction": pred,
        "class_name": class_names[pred],
        "probability": prob,
        "model_version": version,
    }


@app.get("/health", response_model=HealthResponse)
def health():
    inc("health_requests")
    active_v = registry.registry.get("active_version")
    return {"status": "ok", "active_model_version": active_v or "none"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    inc("requests_total")
    try:
        model, version = registry.get_active_model()
        return _predict_one(req, model, version)
    except Exception:
        inc("errors_total")
        raise


@app.post("/predict/batch", response_model=PredictBatchResponse)
def predict_batch(req: PredictBatchRequest):
    inc("batch_requests")
    t0 = time.perf_counter()
    model, version = registry.get_active_model()
    max_cores = os.cpu_count() or 1
    n_jobs = max(1, min(req.n_jobs, max_cores))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_predict_one)(item, model, version) for item in req.items
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return {
        "predictions": results,
        "n_jobs": n_jobs,
        "elapsed_ms": elapsed_ms,
    }


@app.get("/models")
def list_models():
    inc("models_requests")
    return registry.registry


@app.post("/promote/{version}")
def promote_model(version: str):
    inc("promote_requests")
    try:
        registry.promote(version)
        return {"status": "success", "active_version": version}
    except ValueError as e:
        inc("errors_total")
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/rollback")
def rollback_model():
    inc("rollback_requests")
    try:
        prev = registry.rollback()
        return {"status": "success", "active_version": prev}
    except ValueError as e:
        inc("errors_total")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/metrics")
def metrics():
    with _metrics_lock:
        return {
            "requests_total": _metrics["requests_total"],
            "batch_requests": _metrics["batch_requests"],
            "errors_total": _metrics["errors_total"],
            "health_requests": _metrics["health_requests"],
            "models_requests": _metrics["models_requests"],
            "promote_requests": _metrics["promote_requests"],
            "rollback_requests": _metrics["rollback_requests"],
        }
