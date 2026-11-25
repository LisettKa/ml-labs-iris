from typing import List, Literal
from pydantic import BaseModel, Field


class ValidatorConfig(BaseModel):
    data_path: str = "data/raw/iris.csv"
    target_column: str = "target"
    # Шаг 1 ТЗ: обязательное описание валидируемых признаков в схеме
    features: List[str] = Field(
        default=[
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)",
        ],
        description="Имена числовых признаков для расчета статистик",
    )
    # Способ оценки близости по профилю P1
    distance_metric: Literal["mahalanobis", "euclidean"] = "mahalanobis"
    chunk_size: int = Field(default=30, gt=0, description="Размер чанка")

    # Пороги валидации и регуляризации
    distance_threshold: float = Field(
        default=4.7, gt=0.0, description="Порог OOD (радиус Махаланобиса)"
    )
    confidence_threshold: float = Field(
        default=0.60, gt=0.0, le=1.0, description="Порог уверенности модели"
    )
    ridge_eps: float = Field(
        default=1e-4, gt=0.0, description="Регуляризация ковариационной матрицы"
    )

    # Границы допустимых ошибок
    max_frr_allowed: float = Field(
        default=0.05, description="Максимальная доля ложных отказов на своих данных"
    )
    min_trr_allowed: float = Field(
        default=0.99, description="Минимальная полнота отсева OOD"
    )

    random_state: int = 42
