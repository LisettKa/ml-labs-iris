import time
import csv
import statistics
import httpx
import numpy as np
from pathlib import Path

BASE = "http://127.0.0.1:8000"
N_ITEMS = 200
REPEATS = 5


def make_payload(n_jobs):
    rng = np.random.default_rng(42)
    items = []
    for _ in range(N_ITEMS):
        items.append(
            {
                "sepal_length": float(rng.uniform(4.0, 8.0)),
                "sepal_width": float(rng.uniform(2.0, 4.5)),
                "petal_length": float(rng.uniform(1.0, 7.0)),
                "petal_width": float(rng.uniform(0.1, 2.5)),
            }
        )
    return {"items": items, "n_jobs": n_jobs}


def run():
    rows = []
    with httpx.Client(base_url=BASE, timeout=60.0) as client:
        # прогрев
        client.post("/predict/batch", json=make_payload(1))
        client.post("/predict/batch", json=make_payload(2))

        for n_jobs in [1, 2, 4]:
            for rep in range(REPEATS):
                payload = make_payload(n_jobs)
                t0 = time.perf_counter()
                r = client.post("/predict/batch", json=payload)
                elapsed = time.perf_counter() - t0
                r.raise_for_status()
                data = r.json()
                throughput = N_ITEMS / elapsed
                rows.append(
                    {
                        "n_jobs": n_jobs,
                        "repeat": rep,
                        "elapsed_s": round(elapsed, 4),
                        "throughput_items_per_s": round(throughput, 2),
                        "server_elapsed_ms": round(data["elapsed_ms"], 2),
                        "n_items": N_ITEMS,
                    }
                )
                print(
                    f"n_jobs={n_jobs} rep={rep} "
                    f"elapsed={elapsed:.4f}s throughput={throughput:.1f}/s"
                )
    out = Path("reports/LAB7/parallel_benchmark.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}")

    # сводка
    for n_jobs in [1, 2, 4]:
        vals = [r["elapsed_s"] for r in rows if r["n_jobs"] == n_jobs]
        print(f"n_jobs={n_jobs}: mean={statistics.mean(vals):.4f}s")


if __name__ == "__main__":
    run()
