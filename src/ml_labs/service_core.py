import json
import joblib
import hashlib
import threading
from pathlib import Path
from datetime import datetime
from sklearn.linear_model import LogisticRegression
import pandas as pd


class ModelRegistry:
    def __init__(self, registry_path="reports/LAB6/registry.json"):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.models = {}
        self.registry = {}
        self._load_registry()

    def _load_registry(self):
        if self.registry_path.exists():
            with open(self.registry_path, "r") as f:
                self.registry = json.load(f)
        else:
            self.registry = {"versions": {}, "active_version": None, "history": []}

    def _save_registry(self):
        with open(self.registry_path, "w") as f:
            json.dump(self.registry, f, indent=2, ensure_ascii=False)

    def _now(self):
        return datetime.utcnow().isoformat() + "Z"

    def register_model(
        self,
        version: str,
        model_path: str,
        status: str = "preparing",
        expected_hash: str = None,
    ):
        path = Path(model_path)
        if not path.exists():
            raise ValueError(f"Файл модели не найден: {model_path}")

        with open(path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()

        # Негативный контроль: хеш не совпадает — отклоняем
        if expected_hash is not None and file_hash != expected_hash:
            raise ValueError(
                f"Хеш модели не совпадает: ожидался {expected_hash}, получен {file_hash}"
            )

        with self.lock:
            self.registry["versions"][version] = {
                "path": str(path),
                "hash": file_hash,
                "status": status,
                "metrics": {"accuracy": 0.95},
                "status_history": [
                    {"status": status, "timestamp": self._now(), "reason": "register"}
                ],
            }
            self.models[version] = joblib.load(path)
            self._save_registry()
        return file_hash

    def _set_status(self, version: str, new_status: str, reason: str):
        entry = self.registry["versions"][version]
        entry["status"] = new_status
        entry.setdefault("status_history", []).append(
            {"status": new_status, "timestamp": self._now(), "reason": reason}
        )

    def promote(self, version: str):
        """Атомарное переключение активной версии."""
        with self.lock:
            if version not in self.registry["versions"]:
                raise ValueError("Версия не найдена")
            if version not in self.models:
                self.models[version] = joblib.load(
                    self.registry["versions"][version]["path"]
                )

            prev = self.registry.get("active_version")
            if prev and prev != version:
                self._set_status(prev, "retired", f"promoted {version}")

            self._set_status(version, "working", "promote")
            self.registry["active_version"] = version
            self.registry.setdefault("history", []).append(
                {
                    "action": "promote",
                    "version": version,
                    "prev": prev,
                    "timestamp": self._now(),
                }
            )
            self._save_registry()
            print(f"Версия {version} теперь активна!")
            return version

    def rollback(self):
        with self.lock:
            promotes = [
                h for h in self.registry.get("history", []) if h["action"] == "promote"
            ]
            if not promotes:
                raise ValueError("Нет истории переключений для отката")
            last = promotes[-1]
            prev = last.get("prev")
            if not prev or prev not in self.registry["versions"]:
                raise ValueError("Предыдущая версия не найдена")
            current = self.registry.get("active_version")
            if current:
                self._set_status(current, "retired", f"rollback to {prev}")
            self._set_status(prev, "working", "rollback")
            self.registry["active_version"] = prev
            self.registry["history"].append(
                {"action": "rollback", "version": prev, "timestamp": self._now()}
            )
            self._save_registry()
            print(f"Откат к версии {prev}")
            return prev

    def get_active_model(self):
        with self.lock:
            active_v = self.registry.get("active_version")
            if not active_v:
                raise ValueError("Нет активной версии")
            if active_v not in self.models:
                path = self.registry["versions"][active_v]["path"]
                self.models[active_v] = joblib.load(path)
            return self.models[active_v], active_v


registry = ModelRegistry()


def train_dummy_models():
    """Создаёт две версии модели (v1 и v2)."""
    df = pd.read_csv("data/raw/iris.csv")
    X = df.drop(columns=["target", "species"]).values
    y = df["target"].values

    model_v1 = LogisticRegression(max_iter=100).fit(X, y)
    Path("reports/LAB6").mkdir(parents=True, exist_ok=True)
    joblib.dump(model_v1, "reports/LAB6/model_v1.joblib")
    registry.register_model("v1", "reports/LAB6/model_v1.joblib", status="working")

    model_v2 = LogisticRegression(max_iter=200, C=0.5).fit(X, y)
    joblib.dump(model_v2, "reports/LAB6/model_v2.joblib")
    registry.register_model("v2", "reports/LAB6/model_v2.joblib", status="trial")

    registry.promote("v1")
