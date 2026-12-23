from contextlib import asynccontextmanager
from collections import defaultdict
import threading

from fastapi import FastAPI, HTTPException
from ml_labs.service_schemas import PredictRequest, PredictResponse, HealthResponse
from ml_labs.service_core import registry, train_dummy_models
import numpy as np

# --- Счётчики метрик (потокобезопасные) ---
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


app = FastAPI(title="Iris ML Service", lifespan=lifespan)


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
        features = np.array(
            [[req.sepal_length, req.sepal_width, req.petal_length, req.petal_width]]
        )
        pred = int(model.predict(features)[0])
        prob = float(np.max(model.predict_proba(features)))
        class_names = ["setosa", "versicolor", "virginica"]
        inc("predict_success")
        return {
            "prediction": pred,
            "class_name": class_names[pred],
            "probability": prob,
            "model_version": version,
        }
    except Exception:
        inc("errors_total")
        raise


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
            "predict_success": _metrics["predict_success"],
            "errors_total": _metrics["errors_total"],
            "health_requests": _metrics["health_requests"],
            "models_requests": _metrics["models_requests"],
            "promote_requests": _metrics["promote_requests"],
            "rollback_requests": _metrics["rollback_requests"],
        }
