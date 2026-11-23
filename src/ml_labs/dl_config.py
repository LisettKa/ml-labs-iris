from pydantic import BaseModel, Field
from typing import Literal


class DLDataConfig(BaseModel):
    path: str = "data/raw/iris.csv"
    batch_size: int = Field(default=16, gt=0)
    random_state: int = 42


class DLModelConfig(BaseModel):
    hidden_size_1: int = Field(default=64, gt=0)  # По варианту 01: MLP 64->32
    hidden_size_2: int = Field(default=32, gt=0)
    lr: float = Field(default=0.01, gt=0)
    epochs: int = Field(default=100, gt=0)

    # Правило ранней остановки
    patience: int = Field(
        default=10, gt=0, description="Сколько эпох ждать улучшения val_loss"
    )
    min_delta: float = Field(
        default=1e-4, description="Минимальное улучшение для сброса patience"
    )

    mode: Literal["full", "chunks"] = "full"


class Lab3Config(BaseModel):
    data: DLDataConfig = DLDataConfig()
    model: DLModelConfig = DLModelConfig()
    target_col: str = "target"
