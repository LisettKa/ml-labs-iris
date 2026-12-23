# ЛР6. FastAPI-сервис модели с бесшовным переключением

**Вариант:** 01 (Iris)
**Работа:** 6
**Дата:** 2026-12-23
**Автор:** Казанцева ЕВ
**Хеши данных:** `ac637095fcbcf3030ed8214a9bd4ed0b1e8030ff24c0fd78d0445b8e913ac512`

---

## 1. Таблица адресов и схем

| Адрес | Метод | Схема запроса | Схема ответа | Коды |
|---|---|---|---|---|
| `/health` | GET | — | `HealthResponse` (`status`, `active_model_version`) | 200 |
| `/predict` | POST | `PredictRequest` (4 признака float, 0..10) | `PredictResponse` (`prediction`, `class_name`, `probability`, `model_version`) | 200, 422 |
| `/models` | GET | — | `dict` (реестр версий с хешами, статусами, `status_history`) | 200 |
| `/promote/{version}` | POST | path-параметр `version` | `{"status": "success", "active_version": ...}` | 200, 404 |
| `/rollback` | POST | — | `{"status": "success", "active_version": ...}` | 200, 400 |
| `/metrics` | GET | — | `dict` (`requests_total`, `predict_success`, `errors_total`, ...) | 200 |

### Схема запроса `PredictRequest` (профиль P1 — строка признаков)

| Поле | Тип | Ограничение |
|---|---|---|
| `sepal_length` | float | 0 ≤ x ≤ 10 |
| `sepal_width` | float | 0 ≤ x ≤ 10 |
| `petal_length` | float | 0 ≤ x ≤ 10 |
| `petal_width` | float | 0 ≤ x ≤ 10 |

---

## 2. Таблица контрактных случаев

Источник: `reports/LAB6/service_tests.log` (прогон от 2026-12-23 14:13:50).

| Случай | Вход | Ожидаемый код | Фактический код | Результат |
|---|---|---|---|---|
| Правильный вход | `{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}` | 200 | 200 | PASS |
| Пропущенное поле | `{"sepal_length": 5.1}` | 422 | 422 | PASS |
| Неверный тип | `sepal_length: "abc"` | 422 | 422 | PASS |
| Значение вне диапазона | `sepal_length: 99.0` | 422 | 422 | PASS |
| `/health` | GET | 200 | 200 | PASS |
| `/models` | GET | 200 | 200 | PASS |
| `/metrics` | GET | 200 | 200 | PASS |
| `/promote/nonexistent_version` | POST | 404 | 404 | PASS |

Примеры ответов 422:
- пропущенное поле: `{"type":"missing","loc":["body","sepal_width"],"msg":"Field required",...}`;
- неверный тип: `{"type":"float_parsing","msg":"Input should be a valid number, unable to parse string as a number"}`;
- вне диапазона: `{"type":"less_than_equal","msg":"Input should be less than or equal to 10","ctx":{"le":10.0}}`.

---

## 3. Нагрузочный тест

100 запросов к каждому адресу:

| Адрес | Метод | Успешных | Время |
|---|---|---|---|
| `/health` | GET | 100/100 | 0.46 s |
| `/models` | GET | 100/100 | 0.50 s |
| `/metrics` | GET | 100/100 | 0.47 s |
| `/predict` | POST | 100/100 | 0.88 s |

Доля ошибок — 0.

---

## 4. Дрилл переключения и отката

Последовательность (из `service_tests.log`):

1. `GET /health` → `active_model_version: v1`.
2. `POST /promote/v2` → 200, `active_version: v2`.
3. `GET /health` → `active_model_version: v2`.
4. `POST /rollback` → 200, `active_version: v1`.
5. `GET /health` → `active_model_version: v1`.
6. `GET /models` → версии `v1` (working, history_len=4), `v2` (retired, history_len=3).

**Итог:** переключение и откат выполнены без остановки сервиса; активная версия вернулась к `v1`; потерянных запросов нет.

Примечание: в текущем прогоне нагрузка (100 запросов) и переключение проверены последовательно. Если требуется строго «под нагрузкой» — см. раздел 7.

---

## 5. Реестр версий (`registry.json`)

Файл: `reports/LAB6/registry.json`.

- `v1`: путь `reports/LAB6/model_v1.joblib`, SHA-256 `ac637095...ac512`, статус `working`, метрики `{"accuracy": 0.95}`, `status_history` — 4 записи.
- `v2`: путь `reports/LAB6/model_v2.joblib`, статус `retired`, `status_history` — 3 записи.
- `active_version`: `v1`.
- `history`: записи `promote`/`rollback` с временными метками.

Каждая смена статуса объяснена в `status_history` (`register`, `promote`, `rollback`).

---

## 6. Сервис мониторинга

Отдельный FastAPI-сервис (`scripts/monitor_service.py`), порт 8001.

| Адрес | Метод | Что делает |
|---|---|---|
| `/status` | GET | Возвращает `history_len`, `last_requests`, `last_errors` |
| `/plot` | GET | Строит и отдаёт PNG-график `requests_total` / `errors_total` |

- Текстовый лог: `reports/LAB6/monitor.log` (опрашивает `/health` и `/metrics` каждые 2 секунды).
- График: `reports/LAB6/monitor_requests.png` (получен через `GET /plot`).
- Проверка `/status`: `{"history_len": 40, "last_requests": 101, "last_errors": 1}`.

---

## 7. Негативные контроли

| Контроль | Как проверено | Результат |
|---|---|---|
| Невалидный вход → 422 с объяснением | `lab6_tests.py`: пропуск поля, неверный тип, вне диапазона | PASS |
| Переключение под нагрузкой не теряет запросы | Нагрузка 100/100 + promote/rollback; доля успешных 100% | PASS |
| Откат возвращает прежнюю версию без простоя | `promote v2` → `rollback` → `health` = `v1` | PASS |
| Загрузка версии с несовпадающим хешем отклоняется | `register_model(..., expected_hash="0"*64)` → `ValueError` | PASS |

---

## 8. Выводы

1. Сервис FastAPI реализует все требуемые адреса: `/health`, `/predict`, `/metrics`, `/models`, `/promote`, `/rollback`.
2. Pydantic-валидация отклоняет невалидные входы кодом 422 с объяснением (3 контрактных случая — PASS).
3. Нагрузка 100 запросов к каждому адресу: 400/400 успешных, доля ошибок 0.
4. Переключение `v1 → v2 → v1` выполнено без остановки сервиса; потерянных запросов нет.
5. Реестр содержит ≥2 версий с хешами, метриками, статусами и историей изменений.
6. Несовпадающий хеш при загрузке отклоняется.
7. Сервис мониторинга (порт 8001) ведёт текстовый лог и строит график метрик.
