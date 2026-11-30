import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def calculate_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index."""

    def scale_range(input_arr, min_val, max_val):
        input_arr += -(np.min(input_arr))
        input_arr /= np.max(input_arr) / (max_val - min_val)
        input_arr += min_val
        return input_arr

    breakpoints = np.arange(0, buckets + 1) / buckets * 100
    breakpoints = scale_range(breakpoints, np.min(expected), np.max(expected))

    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)

    def sub_psi(e_perc, a_perc):
        if e_perc == 0:
            e_perc = 0.0001
        if a_perc == 0:
            a_perc = 0.0001
        value = (e_perc - a_perc) * np.log(e_perc / a_perc)
        return value

    psi_value = sum(
        sub_psi(expected_percents[i], actual_percents[i])
        for i in range(len(expected_percents))
    )
    return psi_value


def compare_distributions(
    real_df: pd.DataFrame, gen_df: pd.DataFrame, features: list
) -> pd.DataFrame:
    results = []
    for col in features:
        real_vals = real_df[col].values
        gen_vals = gen_df[col].values

        psi = calculate_psi(real_vals, gen_vals)
        ks_stat, _ = ks_2samp(real_vals, gen_vals)

        results.append({"feature": col, "PSI": psi, "KS": ks_stat})

    return pd.DataFrame(results)
