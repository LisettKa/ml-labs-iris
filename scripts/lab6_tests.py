import httpx
import time
import logging
import json
from pathlib import Path

# --- Логирование в файл и в консоль ---
log_path = Path("reports/LAB6/service_tests.log")
log_path.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

BASE_URL = "http://127.0.0.1:8000"

GOOD_PAYLOAD = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}

# Счётчики для итогового вердикта
SUMMARY = {"total": 0, "failed": 0}


def check(name, response, expected_status):
    """Логирует результат проверки и обновляет счётчики."""
    SUMMARY["total"] += 1
    ok = response.status_code == expected_status
    if not ok:
        SUMMARY["failed"] += 1
    body_preview = response.text[:300].replace("\n", " ")
    logger.info(
        f"[{'PASS' if ok else 'FAIL'}] {name}: "
        f"status={response.status_code} (expected {expected_status}) | {body_preview}"
    )
    return ok


def run_contract_tests(client):
    logger.info("=== Контрактные тесты ===")

    # 1. Правильный запрос
    r = client.post("/predict", json=GOOD_PAYLOAD)
    check("predict: правильный вход", r, 200)

    # 2. Пропущенное поле
    r = client.post("/predict", json={"sepal_length": 5.1})
    check("predict: пропущенное поле", r, 422)

    # 3. Неверный тип
    bad_type = {**GOOD_PAYLOAD, "sepal_length": "abc"}
    r = client.post("/predict", json=bad_type)
    check("predict: неверный тип", r, 422)

    # 4. Значение вне диапазона
    out_of_range = {**GOOD_PAYLOAD, "sepal_length": 99.0}
    r = client.post("/predict", json=out_of_range)
    check("predict: значение вне диапазона", r, 422)

    # 5. /health
    r = client.get("/health")
    check("health: GET", r, 200)

    # 6. /models
    r = client.get("/models")
    check("models: GET", r, 200)

    # 7. /metrics
    r = client.get("/metrics")
    check("metrics: GET", r, 200)

    # 8. /promote несуществующей версии -> 404
    r = client.post("/promote/nonexistent_version")
    check("promote: несуществующая версия", r, 404)


def run_load_tests(client, n=100):
    logger.info(f"=== Нагрузочный тест: {n} запросов к каждому адресу ===")

    # GET-адреса
    for path in ["/health", "/models", "/metrics"]:
        errors = 0
        start = time.time()
        for _ in range(n):
            try:
                r = client.get(path)
                if r.status_code != 200:
                    errors += 1
            except Exception:
                errors += 1
        elapsed = time.time() - start
        SUMMARY["total"] += 1
        if errors:
            SUMMARY["failed"] += 1
        logger.info(
            f"[{'PASS' if errors == 0 else 'FAIL'}] GET {path}: "
            f"успешных {n - errors}/{n}, время {elapsed:.2f}s"
        )

    # POST /predict
    errors = 0
    start = time.time()
    for _ in range(n):
        try:
            r = client.post("/predict", json=GOOD_PAYLOAD)
            if r.status_code != 200:
                errors += 1
        except Exception:
            errors += 1
    elapsed = time.time() - start
    SUMMARY["total"] += 1
    if errors:
        SUMMARY["failed"] += 1
    logger.info(
        f"[{'PASS' if errors == 0 else 'FAIL'}] POST /predict: "
        f"успешных {n - errors}/{n}, время {elapsed:.2f}s"
    )


def run_switch_drill(client):
    logger.info("=== Дрилл переключения и отката ===")

    r = client.get("/health")
    logger.info(f"Health до переключения: {r.json()}")
    old_version = r.json().get("active_model_version")

    # promote v2
    r = client.post("/promote/v2")
    check("promote v2", r, 200)

    r = client.get("/health")
    logger.info(f"Health после promote v2: {r.json()}")
    assert r.json().get("active_model_version") == "v2", "Активная версия не v2"

    # rollback
    r = client.post("/rollback")
    check("rollback", r, 200)

    r = client.get("/health")
    logger.info(f"Health после rollback: {r.json()}")
    assert (
        r.json().get("active_model_version") == old_version
    ), f"После отката ожидалась {old_version}, получена {r.json().get('active_model_version')}"

    # /models должен содержать историю статусов
    r = client.get("/models")
    models = r.json()
    versions = models.get("versions", {})
    logger.info(f"Версии в реестре: {list(versions.keys())}")
    for v, info in versions.items():
        hist = info.get("status_history", [])
        logger.info(f"  {v}: status={info.get('status')}, history_len={len(hist)}")
    assert len(versions) >= 2, "В реестре меньше двух версий"
    for v, info in versions.items():
        assert (
            len(info.get("status_history", [])) >= 1
        ), f"У версии {v} нет истории статусов"


def run_hash_mismatch_test(client):
    logger.info("=== Негативный контроль: несовпадающий хеш ===")
    try:
        from ml_labs.service_core import registry
    except Exception as e:
        logger.info(f"Не удалось импортировать registry: {e}")
        return

    try:
        registry.register_model(
            "v_bad_hash",
            "reports/LAB6/model_v1.joblib",
            status="preparing",
            expected_hash="0" * 64,
        )
        logger.info("[FAIL] Загрузка с несовпадающим хешем НЕ отклонена")
        SUMMARY["failed"] += 1
    except ValueError as e:
        logger.info(f"[PASS] Загрузка с несовпадающим хешем отклонена: {e}")
    finally:
        SUMMARY["total"] += 1


def main():
    logger.info(f"BASE_URL = {BASE_URL}")
    with httpx.Client(base_url=BASE_URL, timeout=10.0) as client:
        try:
            run_contract_tests(client)
            run_load_tests(client, n=100)
            run_switch_drill(client)
            run_hash_mismatch_test(client)
        except Exception as e:
            logger.exception(f"Тесты прерваны исключением: {e}")
            SUMMARY["failed"] += 1

    logger.info("=== ИТОГ ===")
    logger.info(f"Всего проверок: {SUMMARY['total']}, провалено: {SUMMARY['failed']}")
    if SUMMARY["failed"] == 0:
        logger.info("ВЕРДИКТ: все проверки пройдены")
    else:
        logger.info("ВЕРДИКТ: есть проваленные проверки")

    # Краткий JSON-итог рядом с логом
    summary_path = Path("reports/LAB6/service_tests_summary.json")
    summary_path.write_text(
        json.dumps(
            {
                "total": SUMMARY["total"],
                "failed": SUMMARY["failed"],
                "success_rate": (
                    (SUMMARY["total"] - SUMMARY["failed"]) / SUMMARY["total"]
                    if SUMMARY["total"]
                    else 0.0
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    logger.info(f"Сводка сохранена: {summary_path}")


if __name__ == "__main__":
    main()
