import numpy as np
import pandas as pd
from ml_labs.generator_config import GeneratorConfig


class DataGenerator:
    def __init__(self, config: GeneratorConfig, real_data: pd.DataFrame = None):
        self.cfg = config
        self.real_data = real_data
        self.rng = np.random.default_rng(self.cfg.random_state)
        self.feature_cols = [
            c for c in real_data.columns if c not in [self.cfg.target_col, "species"]
        ]

    def generate(self) -> pd.DataFrame:
        if self.cfg.mode == "similar":
            df = self._generate_similar()
        else:
            df = self._generate_random()

        df = self._apply_drift(df)
        return df

    def _generate_similar(self) -> pd.DataFrame:
        """
        Гауссы классов + бутстрэп.
        Мы оцениваем среднее и ковариацию для каждого класса на реальных данных,
        а затем генерируем новые точки из многомерного нормального распределения.
        """
        if self.real_data is None:
            raise ValueError("Для режима 'similar' нужны реальные данные.")

        X = self.real_data[self.feature_cols].values
        y = self.real_data[self.cfg.target_col].values
        classes = np.unique(y)

        # Считаем статистики по классам
        stats = {}
        for c in classes:
            X_c = X[y == c]
            stats[c] = {
                "mean": np.mean(X_c, axis=0),
                "cov": np.cov(X_c, rowvar=False) + np.eye(X_c.shape[1]) * 1e-5,
            }

        # Генерируем данные
        n_per_class = self.cfg.n_samples // len(classes)
        generated_rows = []
        generated_labels = []

        for c in classes:
            n = n_per_class
            # Бутстрэп: иногда просто берем реальные точки (с возвращением)
            if self.rng.random() < 0.5:
                idx = self.rng.choice(
                    len(self.real_data[self.real_data[self.cfg.target_col] == c]),
                    n,
                    replace=True,
                )
                sample = (
                    self.real_data[self.real_data[self.cfg.target_col] == c]
                    .iloc[idx][self.feature_cols]
                    .values
                )
            else:
                # Гаусс: генерируем из нормального распределения
                sample = self.rng.multivariate_normal(
                    stats[c]["mean"], stats[c]["cov"], n
                )

            generated_rows.append(sample)
            generated_labels.append(np.full(n, c))

        X_gen = np.vstack(generated_rows)
        y_gen = np.concatenate(generated_labels)

        df = pd.DataFrame(X_gen, columns=self.feature_cols)
        df[self.cfg.target_col] = y_gen
        return df

    def _generate_random(self) -> pd.DataFrame:
        """Случайные данные (шум в допустимых пределах)."""
        X = self.real_data[self.feature_cols].values
        mins = X.min(axis=0)
        maxs = X.max(axis=0)

        # Генерируем равномерный шум в пределах [min, max]
        X_rand = self.rng.uniform(mins, maxs, size=(self.cfg.n_samples, X.shape[1]))
        # Метки случайные
        y_rand = self.rng.integers(0, 3, size=self.cfg.n_samples)

        df = pd.DataFrame(X_rand, columns=self.feature_cols)
        df[self.cfg.target_col] = y_rand
        return df

    def _apply_drift(self, df: pd.DataFrame) -> pd.DataFrame:
        """Применяет ручки дрейфа."""
        # 1. Сдвиг средних
        if self.cfg.drift.shift_mean != 0.0:
            df[self.feature_cols] += self.cfg.drift.shift_mean

        # 2. Изменение долей классов (упрощенно: дублируем класс 0)
        if self.cfg.drift.class_balance != 1.0:
            class_0 = df[df[self.cfg.target_col] == 0]
            n_extra = int(len(df) * (self.cfg.drift.class_balance - 1.0))
            if n_extra > 0:
                extra = class_0.sample(
                    n=n_extra, replace=True, random_state=self.cfg.random_state
                )
                df = pd.concat([df, extra], ignore_index=True)

        # 3. Переворот меток
        if self.cfg.drift.label_flip_rate > 0.0:
            n_flip = int(len(df) * self.cfg.drift.label_flip_rate)
            flip_idx = self.rng.choice(df.index, n_flip, replace=False)
            df.loc[flip_idx, self.cfg.target_col] = (
                df.loc[flip_idx, self.cfg.target_col] + 1
            ) % 3

        return df
