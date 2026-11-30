import json
import pandas as pd
from ml_labs.generator_config import GeneratorConfig
from ml_labs.generator import DataGenerator
from ml_labs.metrics import compare_distributions

# Загружаем реальные данные
real_df = pd.read_csv("data/raw/iris.csv")
feature_cols = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

# Конфиг для "похожих"
cfg_similar = GeneratorConfig(mode="similar", n_samples=150, random_state=42)
gen = DataGenerator(cfg_similar, real_df)
df_similar = gen.generate()

# Конфиг для "случайных"
cfg_random = GeneratorConfig(mode="random", n_samples=150, random_state=42)
gen_rand = DataGenerator(cfg_random, real_df)
df_random = gen_rand.generate()

# Сравнение
metrics_similar = compare_distributions(real_df, df_similar, feature_cols)
metrics_similar["mode"] = "similar"

metrics_random = compare_distributions(real_df, df_random, feature_cols)
metrics_random["mode"] = "random"

# Сохраняем результаты
all_metrics = pd.concat([metrics_similar, metrics_random])
all_metrics.to_csv("reports/LAB5/synthetic_metrics.csv", index=False)
print("Метрики сохранены в reports/LAB5/synthetic_metrics.csv")
print("\nПохожие данные (PSI):")
print(metrics_similar[["feature", "PSI", "KS"]])
print("\nСлучайные данные (PSI):")
print(metrics_random[["feature", "PSI", "KS"]])

# Сохраняем конфиг
with open("reports/LAB5/generator_config.json", "w") as f:
    json.dump(cfg_similar.model_dump(), f, indent=2)
print("\nКонфиг сохранен в reports/LAB5/generator_config.json")
