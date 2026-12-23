from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import FileResponse
import httpx
import time
import threading
import logging
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")  # без GUI, чтобы работало в фоне


MAIN = "http://127.0.0.1:8000"
LOG = Path("reports/LAB6/monitor.log")
LOG.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=LOG,
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    encoding="utf-8",
)

history = {"t": [], "requests": [], "errors": []}
MAX_POINTS = 500
_plot_lock = threading.Lock()


def poll():
    while True:
        try:
            with httpx.Client(base_url=MAIN, timeout=2) as c:
                h = c.get("/health").json()
                m = c.get("/metrics").json()
            history["t"].append(time.time())
            history["requests"].append(m.get("requests_total", 0))
            history["errors"].append(m.get("errors_total", 0))
            if len(history["t"]) > MAX_POINTS:
                for k in history:
                    history[k] = history[k][-MAX_POINTS:]
            logging.info(f"health={h} metrics={m}")
        except Exception as e:
            logging.error(f"poll failed: {e}")
        time.sleep(2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=poll, daemon=True).start()
    yield


app = FastAPI(title="Monitor Service", lifespan=lifespan)


@app.get("/status")
def status():
    return {
        "history_len": len(history["t"]),
        "last_requests": history["requests"][-1] if history["requests"] else None,
        "last_errors": history["errors"][-1] if history["errors"] else None,
    }


@app.get("/plot")
def plot():
    with _plot_lock:
        fig, ax = plt.subplots()
        ax.plot(history["requests"], label="requests_total")
        ax.plot(history["errors"], label="errors_total")
        ax.legend()
        ax.set_xlabel("poll iteration")
        ax.set_ylabel("count")
        ax.set_title("Monitor: requests_total / errors_total")
        out = Path("reports/LAB6/monitor_requests.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return FileResponse(out)
