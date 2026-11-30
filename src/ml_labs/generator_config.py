from pydantic import BaseModel, Field
from typing import Literal


class DriftConfig(BaseModel):
    shift_mean: float = Field(
        default=0.0, description="Сдвиг средних (добавляется к признакам)"
    )
    class_balance: float = Field(
        default=1.0, description="Изменение долей классов (1.0 - без изменений)"
    )
    label_flip_rate: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Доля перевернутых меток"
    )


class GeneratorConfig(BaseModel):
    mode: Literal["similar", "random"] = "similar"
    n_samples: int = Field(default=150, gt=0)
    random_state: int = Field(default=42)
    drift: DriftConfig = DriftConfig()
    target_col: str = "target"
