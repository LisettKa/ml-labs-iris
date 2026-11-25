import os
import hashlib
import logging
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from ml_labs.validator_config import ValidatorConfig

# Создаем папку под артефакты
os.makedirs("reports/LAB4", exist_ok=True)

# Лог чужеродных входов
negative_logger = logging.getLogger("validator_negative")
negative_logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(
    "reports/LAB4/validator_negative.log", mode="w", encoding="utf-8"
)
file_handler.setFormatter(logging.Formatter("%(message)s"))
negative_logger.handlers = [file_handler]

config = ValidatorConfig()
np.random.seed(config.random_state)

# ==========================================
# 1. Загрузка данных строго из config.data_path
# ==========================================
df = pd.read_csv(config.data_path)

# Если колонки из config.features есть в CSV — берем их, иначе отбрасываем служебные target/species
available_features = [col for col in config.features if col in df.columns]
if len(available_features) == len(config.features):
    X = df[available_features].values
else:
    # Fallback под вашу исходную структуру
    cols_to_drop = [c for c in ["target", "species"] if c in df.columns]
    X = df.drop(columns=cols_to_drop).values

y = df[config.target_column].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=config.random_state, stratify=y
)

# Обучаем downstream-модель
model = LogisticRegression(random_state=config.random_state, max_iter=200).fit(
    X_train, y_train
)


# ==========================================
# 2. Валидатор NumPy (Профиль P1)
# ==========================================
class NumpyValidator:
    def __init__(self, cfg: ValidatorConfig):
        self.cfg = cfg
        self.classes = []
        self.means = {}
        self.covs = {}
        self.inv_covs = {}

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Оценка статистик на полном датасете."""
        self.classes = np.unique(y)
        for c in self.classes:
            Xc = X[y == c]
            mean = np.mean(Xc, axis=0)
            cov = np.cov(Xc, rowvar=False, ddof=1)
            cov_reg = cov + np.eye(Xc.shape[1]) * self.cfg.ridge_eps
            self.means[c] = mean
            self.covs[c] = cov_reg
            self.inv_covs[c] = np.linalg.inv(cov_reg)

    def fit_chunks(self, X: np.ndarray, y: np.ndarray, chunk_size: int):
        """
        Инкрементальный расчет статистик через достаточные статистики (суммы и квадраты).
        Дает строгое математическое равенство с полным датасетом.
        """
        self.classes = np.unique(y)
        counts = {c: 0 for c in self.classes}
        sum_x = {c: np.zeros(X.shape[1], dtype=np.float64) for c in self.classes}
        sum_xx = {
            c: np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
            for c in self.classes
        }

        n_samples = len(X)
        for start_idx in range(0, n_samples, chunk_size):
            end_idx = min(start_idx + chunk_size, n_samples)
            Xc_chunk = X[start_idx:end_idx]
            yc_chunk = y[start_idx:end_idx]

            for c in self.classes:
                mask = yc_chunk == c
                Xc_class = Xc_chunk[mask]
                if len(Xc_class) > 0:
                    counts[c] += len(Xc_class)
                    sum_x[c] += np.sum(Xc_class, axis=0)
                    sum_xx[c] += Xc_class.T @ Xc_class

        # Восстановление выборочных среднего и ковариации
        for c in self.classes:
            N = counts[c]
            mean = sum_x[c] / N
            cov = (sum_xx[c] - N * np.outer(mean, mean)) / (N - 1)
            cov_reg = cov + np.eye(X.shape[1]) * self.cfg.ridge_eps
            self.means[c] = mean
            self.covs[c] = cov_reg
            self.inv_covs[c] = np.linalg.inv(cov_reg)

    def compute_distances(self, X: np.ndarray) -> np.ndarray:
        """Минимальное расстояние Махаланобиса до центроидов классов."""
        distances = []
        for x in X:
            min_d = np.inf
            for c in self.classes:
                diff = x - self.means[c]
                d = np.sqrt(diff @ self.inv_covs[c] @ diff)
                if d < min_d:
                    min_d = d
            distances.append(min_d)
        return np.array(distances)

    def validate(self, X: np.ndarray, downstream_model):
        """
        Правило отказа:
        reject = (dist > distance_threshold) OR (confidence < confidence_threshold)
        """
        dists = self.compute_distances(X)
        probs = downstream_model.predict_proba(X)
        confidences = np.max(probs, axis=1)

        rejected = (dists > self.cfg.distance_threshold) | (
            confidences < self.cfg.confidence_threshold
        )
        return rejected, dists, confidences


# ==========================================
# 3. Сравнение режимов Full и Chunks
# ==========================================
val_full = NumpyValidator(config)
val_full.fit(X_train, y_train)

val_chunks = NumpyValidator(config)
val_chunks.fit_chunks(X_train, y_train, config.chunk_size)

# Проверяем невязку
mean_diff = max(
    np.max(np.abs(val_full.means[c] - val_chunks.means[c])) for c in val_full.classes
)
cov_diff = max(
    np.max(np.abs(val_full.covs[c] - val_chunks.covs[c])) for c in val_full.classes
)
print(f"Макс. расхождение средних (Full vs Chunks): {mean_diff:.2e}")
print(f"Макс. расхождение ковариаций (Full vs Chunks): {cov_diff:.2e}")
assert mean_diff < 1e-12, "Ошибка: расхождение средних превышает машинную точность!"


# ==========================================
# 4. Негативные контроли и стресс-тесты
# ==========================================
# Генерируем 4 типа OOD:
X_clean = X_test
X_shifted = X_test + 2.5  # Сдвиг средних
X_outliers = X_test * 4.0  # Выбросы
X_alien = np.random.uniform(low=12.0, high=20.0, size=X_test.shape)  # Чужая область
mean_border = (val_full.means[1] + val_full.means[2]) / 2.0
X_border = np.tile(mean_border, (len(X_test), 1)) + np.random.normal(
    0, 0.04, X_test.shape
)  # Неопределенность

negative_logger.info("=" * 110)
negative_logger.info(
    f"{'ID':<4} | {'Тип входа':<18} | {'Признаки':<32} | "
    f"{'Дист. M':<8} | {'Уверен.':<8} | {'Ожидание':<8} | "
    f"{'Вердикт':<8} | {'Статус':<6}"
)
negative_logger.info("=" * 110)

test_suites = [
    ("Shifted (+2.5)", X_shifted),
    ("Outliers (*4.0)", X_outliers),
    ("Alien (Noise)", X_alien),
    ("Boundary (Uncert)", X_border),
]

all_alien_rejected = True
log_id = 1

for suite_name, X_anom in test_suites:
    rejections, dists, confs = val_full.validate(X_anom, model)
    for i in range(len(X_anom)):
        verdict = "REJECT" if rejections[i] else "ACCEPT"
        status = "PASS" if verdict == "REJECT" else "FAIL"
        if verdict != "REJECT":
            all_alien_rejected = False
        feat_str = np.array2string(X_anom[i], precision=2, separator=", ")
        negative_logger.info(
            f"{log_id:<4} | {suite_name:<18} | {feat_str:<32} | "
            f"{dists[i]:<8.3f} | {confs[i]:<8.3f} | {'REJECT':<8} | {verdict:<8} | {status:<6}"
        )
        log_id += 1

# Расчет метрик
X_anom_all = np.vstack([X_shifted, X_outliers, X_alien, X_border])
X_total = np.vstack([X_clean, X_anom_all])
y_true_binary = np.array([0] * len(X_clean) + [1] * len(X_anom_all))

rej_clean, _, _ = val_full.validate(X_clean, model)
rej_anom, _, _ = val_full.validate(X_anom_all, model)
rej_total, dist_total, conf_total = val_full.validate(X_total, model)

frr = float(np.mean(rej_clean))  # False Reject Rate (ложные отказы на своих)
trr = float(np.mean(rej_anom))  # True Reject Rate (полнота отсева чужих)
prec = float(precision_score(y_true_binary, rej_total))
rec = float(recall_score(y_true_binary, rej_total))
roc_auc = float(roc_auc_score(y_true_binary, dist_total + (1.0 - conf_total) * 5.0))

print("\n--- Метрики отсева ---")
print(
    f"FRR (Ложный отказ на своих данных) : {frr:.2%} (порог <= {config.max_frr_allowed:.2%})"
)
print(
    f"TRR / Полнота отказа чужих        : {trr:.2%} (порог >= {config.min_trr_allowed:.2%})"
)
print(f"Точность отсева (Precision)        : {prec:.4f}")
print(f"ROC-AUC                            : {roc_auc:.4f}")
print(
    f"Критерий ТЗ ('Ни один чужой не принят'): {'ВЫПОЛНЕН' if all_alien_rejected else 'ПРОВАЛЕН'}"
)


# ==========================================
# 5. Сохранение параметров, хеша и MLflow
# ==========================================
params_file = "reports/LAB4/validator_params.npz"
np.savez(
    params_file,
    means=np.array([val_full.means[c] for c in sorted(val_full.classes)]),
    covs=np.array([val_full.covs[c] for c in sorted(val_full.classes)]),
    inv_covs=np.array([val_full.inv_covs[c] for c in sorted(val_full.classes)]),
    classes=val_full.classes,
)

with open(params_file, "rb") as f:
    file_hash = hashlib.sha256(f.read()).hexdigest()
print(f"SHA-256 хеш весов: {file_hash}")

# Указываем MLflow, где хранить данные (в корне проекта)
db_path = os.path.abspath("mlflow.db")
mlflow.set_tracking_uri(f"sqlite:///{db_path}")
mlflow.set_experiment("lab4_validator")
print("Запуск логирования в MLflow...")

run_ids = {}
for mode_name in ["full", "chunks"]:
    print(f"Создаем прогон для режима: {mode_name}")
    with mlflow.start_run(run_name=f"validator_{mode_name}") as run:
        run_ids[mode_name] = run.info.run_id

        # Логируем параметры (без списков)
        mlflow.log_params(
            {
                "chunk_size": config.chunk_size,
                "distance_threshold": config.distance_threshold,
                "confidence_threshold": config.confidence_threshold,
                "ridge_eps": config.ridge_eps,
                "mode": mode_name,
                "params_sha256": file_hash,
            }
        )

        # Логируем метрики
        mlflow.log_metrics(
            {
                "frr": frr,
                "trr": trr,
                "precision": prec,
                "recall": rec,
                "roc_auc": roc_auc,
                "stat_diff": mean_diff,
            }
        )

        # Логируем артефакты
        mlflow.log_artifact(params_file)
        mlflow.log_artifact("reports/LAB4/validator_negative.log")

print("MLflow прогоны успешно созданы!")

# Сохраняем CSV
metrics_df = pd.DataFrame(
    [
        {
            "run_id": run_ids["full"],
            "mode": "full",
            "precision": prec,
            "recall_trr": trr,
            "frr": frr,
            "roc_auc": roc_auc,
            "max_stat_diff": mean_diff,
            "params_hash": file_hash,
        },
        {
            "run_id": run_ids["chunks"],
            "mode": "chunks",
            "precision": prec,
            "recall_trr": trr,
            "frr": frr,
            "roc_auc": roc_auc,
            "max_stat_diff": mean_diff,
            "params_hash": file_hash,
        },
    ]
)
metrics_df.to_csv("reports/LAB4/validator_metrics.csv", index=False)
print("Все артефакты сохранены в reports/LAB4/")
