import pytest
import pandas as pd
from ml_labs.generator_config import GeneratorConfig, DriftConfig
from ml_labs.generator import DataGenerator


@pytest.fixture
def real_data():
    return pd.read_csv("data/raw/iris.csv")


def test_reproducibility(real_data):
    """Проверка, что с одинаковым seed данные совпадают побайтово."""
    cfg = GeneratorConfig(mode="similar", n_samples=30, random_state=123)
    gen1 = DataGenerator(cfg, real_data).generate()
    gen2 = DataGenerator(cfg, real_data).generate()
    pd.testing.assert_frame_equal(gen1, gen2)


def test_no_reproducibility_without_seed(real_data):
    """Негативный контроль: при смене seed данные должны различаться."""
    cfg1 = GeneratorConfig(mode="similar", n_samples=30, random_state=1)
    cfg2 = GeneratorConfig(mode="similar", n_samples=30, random_state=2)
    gen1 = DataGenerator(cfg1, real_data).generate()
    gen2 = DataGenerator(cfg2, real_data).generate()
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(gen1, gen2)


def test_drift_shift(real_data):
    """Проверка ручки сдвига средних."""
    cfg = GeneratorConfig(
        mode="similar", n_samples=30, drift=DriftConfig(shift_mean=5.0)
    )
    df_drift = DataGenerator(cfg, real_data).generate()
    cfg_norm = GeneratorConfig(mode="similar", n_samples=30)
    df_norm = DataGenerator(cfg_norm, real_data).generate()

    assert (
        df_drift["sepal length (cm)"].mean() > df_norm["sepal length (cm)"].mean() + 4.0
    )


def test_pydantic_validation():
    """Проверка, что pydantic отклоняет плохой конфиг."""
    with pytest.raises(ValueError):
        GeneratorConfig(mode="invalid_mode")
    with pytest.raises(ValueError):
        GeneratorConfig(n_samples=-10)


def test_random_mode(real_data):
    """Проверка генерации в режиме 'random'."""
    cfg = GeneratorConfig(mode="random", n_samples=30)
    df = DataGenerator(cfg, real_data).generate()

    assert len(df) == 30
    assert df.isnull().sum().sum() == 0
    # В случайном режиме метки могут быть любыми
    assert set(df["target"].unique()).issubset({0, 1, 2})


def test_drift_class_balance(real_data):
    """Проверка ручки изменения долей классов."""
    cfg = GeneratorConfig(
        mode="similar", n_samples=30, drift=DriftConfig(class_balance=1.5)
    )
    df = DataGenerator(cfg, real_data).generate()

    # При class_balance > 1.0 данных должно стать больше
    assert len(df) > 30
    # Класс 0 должен доминировать
    assert df["target"].value_counts()[0] > 10


def test_drift_label_flip(real_data):
    """Проверка ручки переворота меток."""
    cfg = GeneratorConfig(
        mode="similar", n_samples=30, drift=DriftConfig(label_flip_rate=0.5)
    )
    df_flipped = DataGenerator(cfg, real_data).generate()

    cfg_norm = GeneratorConfig(mode="similar", n_samples=30)
    df_norm = DataGenerator(cfg_norm, real_data).generate()

    # Из-за переворота метки не должны совпадать с нормальными
    matches = (df_flipped["target"].values == df_norm["target"].values).sum()
    assert matches < 30
