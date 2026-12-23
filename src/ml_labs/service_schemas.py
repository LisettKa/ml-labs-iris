from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    # По профилю P1: строка признаков
    sepal_length: float = Field(..., ge=0, le=10, description="Длина чашелистика")
    sepal_width: float = Field(..., ge=0, le=10, description="Ширина чашелистика")
    petal_length: float = Field(..., ge=0, le=10, description="Длина лепестка")
    petal_width: float = Field(..., ge=0, le=10, description="Ширина лепестка")


class PredictResponse(BaseModel):
    prediction: int
    class_name: str
    probability: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    active_model_version: str


class ModelInfo(BaseModel):
    version: str
    hash: str
    status: str
    metrics: dict
