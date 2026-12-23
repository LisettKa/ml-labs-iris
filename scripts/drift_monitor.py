import httpx
import numpy as np
import pandas as pd
from pathlib import Path
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

BASE = "http://127.0.0.1:8000"
OUT = Path("reports/LAB7")
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

RENAME_TO_API = {
    "sepal length (cm)": "sepal_length",
    "sepal width (cm)": "sepal_width",
    "petal length (cm)": "petal_length",
    "petal width (cm)": "petal_width",
}

ref_df = pd.read_csv("data/raw/iris.csv").sample(100, random_state=42)
ref_features = ref_df[FEATURES].copy()


def make_schema():
    return DataDefinition(numerical_columns=FEATURES)


def generate_stream(n, drift=False, seed=0):
    rng = np.random.default_rng(seed)
    if not drift:
        sample = ref_features.sample(n, replace=True, random_state=seed).reset_index(
            drop=True
        )
        noise = rng.normal(0, 0.01, size=sample.shape)
        return pd.DataFrame(sample.values + noise, columns=FEATURES)

    rows = []
    for _ in range(n):
        row = {
            "sepal length (cm)": float(np.clip(rng.normal(6.5, 0.5), 0.1, 9.9)),
            "sepal width (cm)": float(np.clip(rng.normal(3.0, 0.3), 0.1, 9.9)),
            "petal length (cm)": float(np.clip(rng.normal(5.0, 0.7), 0.1, 9.9)),
            "petal width (cm)": float(np.clip(rng.normal(1.8, 0.4), 0.1, 9.9)),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def predict_batch(client, df):
    renamed = df.rename(columns=RENAME_TO_API)
    items = renamed.to_dict(orient="records")
    r = client.post("/predict/batch", json={"items": items, "n_jobs": 2})
    r.raise_for_status()
    return r.json()["predictions"]


def extract_drift(snapshot):
    data = snapshot.dict()
    for metric in data.get("metrics", []):
        name = metric.get("metric_name", "")
        if "DriftedColumnsCount" in name:
            value = metric.get("value", {})
            if isinstance(value, dict):
                return value.get("share", None)
    return None


def run_stream(name, drift, window_size=50, n_windows=6):
    client = httpx.Client(base_url=BASE, timeout=60.0)
    rows = []
    for w in range(n_windows):
        df = generate_stream(window_size, drift=drift, seed=1000 + w)
        preds = predict_batch(client, df)
        df["prediction"] = [p["prediction"] for p in preds]

        ref_ds = Dataset.from_pandas(ref_features, data_definition=make_schema())
        cur_ds = Dataset.from_pandas(
            df.drop(columns=["prediction"]), data_definition=make_schema()
        )

        report = Report([DataDriftPreset(columns=FEATURES)])
        snapshot = report.run(reference_data=ref_ds, current_data=cur_ds)
        share = extract_drift(snapshot)

        rows.append(
            {
                "stream": name,
                "window": w,
                "drift_share": share,
                "drift_detected": (share is not None and share > 0.5),
            }
        )
        print(f"{name} window={w} drift_share={share}")
    client.close()
    return rows


if __name__ == "__main__":
    all_rows = []
    all_rows += run_stream("clean", drift=False)
    all_rows += run_stream("shift", drift=True)
    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(OUT / "drift_metrics.csv", index=False)
    print(f"Saved {OUT / 'drift_metrics.csv'}")
