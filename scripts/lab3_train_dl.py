import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import mlflow
import mlflow.pytorch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score


from ml_labs.dl_config import Lab3Config

# 1. Настройка
config = Lab3Config()
torch.manual_seed(config.data.random_state)
np.random.seed(config.data.random_state)

# 2. Загрузка и подготовка данных
df = pd.read_csv(config.data.path)
X = df.drop(columns=[config.target_col, "species"]).values
y = df[config.target_col].values

# Делим на Train / Val / Test (60/20/20)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=config.data.random_state, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=config.data.random_state,
    stratify=y_temp,
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# В тензоры
X_train_t, y_train_t = torch.FloatTensor(X_train), torch.LongTensor(y_train)
X_val_t, y_val_t = torch.FloatTensor(X_val), torch.LongTensor(y_val)
X_test_t, y_test_t = torch.FloatTensor(X_test), torch.LongTensor(y_test)


# 3. Архитектура MLP (по варианту 01)
class IrisMLP(nn.Module):
    def __init__(self, input_size, h1, h2, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# 4. Функция для бутстрэпа
def bootstrap_ci(y_true, y_pred, n_bootstrap=1000, alpha=0.05):
    scores = []
    for _ in range(n_bootstrap):
        idx = np.random.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(accuracy_score(y_true[idx], y_pred[idx]))
    return np.percentile(scores, 100 * alpha / 2), np.percentile(
        scores, 100 * (1 - alpha / 2)
    )


# 5. Функция обучения (с Early Stopping)
def train_model(mode):
    print(f"\n--- Запуск режима: {mode} ---")
    start_time = time.time()

    model = IrisMLP(4, config.model.hidden_size_1, config.model.hidden_size_2, 3)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.model.lr)

    best_val_loss = np.inf
    patience_counter = 0

    with mlflow.start_run(run_name=f"dl_{mode}"):
        mlflow.log_params(config.model.model_dump())

        for epoch in range(config.model.epochs):
            model.train()
            train_loss = 0.0

            if mode == "full":
                # Полный датасет в памяти
                train_loader = DataLoader(
                    TensorDataset(X_train_t, y_train_t),
                    batch_size=config.data.batch_size,
                    shuffle=True,
                )
                for bx, by in train_loader:
                    optimizer.zero_grad()
                    loss = criterion(model(bx), by)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item() * len(bx)
                train_loss /= len(X_train_t)

            elif mode == "chunks":
                # Чанки (имитация потокового чтения)
                chunk_size = 50
                for i in range(0, len(X_train_t), chunk_size):
                    cx, cy = (
                        X_train_t[i : i + chunk_size],
                        y_train_t[i : i + chunk_size],
                    )
                    loader = DataLoader(
                        TensorDataset(cx, cy),
                        batch_size=config.data.batch_size,
                        shuffle=True,
                    )
                    for bx, by in loader:
                        optimizer.zero_grad()
                        loss = criterion(model(bx), by)
                        loss.backward()
                        optimizer.step()
                        train_loss += loss.item() * len(bx)
                train_loss /= len(X_train_t)

            # Валидация
            model.eval()
            with torch.no_grad():
                val_out = model(X_val_t)
                val_loss = criterion(val_out, y_val_t).item()

            # Логируем кривые в MLflow
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)

            # Early Stopping
            if val_loss < best_val_loss - config.model.min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), f"reports/LAB3/dl_model_{mode}_best.pt")
            else:
                patience_counter += 1
                if patience_counter >= config.model.patience:
                    print(f"Early stopping на эпохе {epoch}")
                    break

        # Загрузка лучшей модели для оценки
        model.load_state_dict(torch.load(f"reports/LAB3/dl_model_{mode}_best.pt"))
        model.eval()
        with torch.no_grad():
            preds = model(X_test_t).argmax(dim=1).numpy()

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        ci_low, ci_high = bootstrap_ci(y_test, preds)

        elapsed = time.time() - start_time
        print(
            f"Test Accuracy: {acc:.4f} [{ci_low:.4f} - {ci_high:.4f}], "
            f"F1: {f1:.4f}, Time: {elapsed:.2f}s"
        )

        mlflow.log_metrics(
            {
                "test_accuracy": acc,
                "test_f1": f1,
                "time_sec": elapsed,
                "acc_ci_low": ci_low,
                "acc_ci_high": ci_high,
            }
        )
        # Берем один пример из обучающей выборки для MLflow
        input_example = X_train_t[:1].numpy()
        mlflow.pytorch.log_model(model, "model", input_example=input_example)

    return {
        "mode": mode,
        "accuracy": acc,
        "f1": f1,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "time": elapsed,
    }


# 6. Запуск
mlflow.set_experiment("lab3_iris_dl")
res_full = train_model("full")
res_chunks = train_model("chunks")

pd.DataFrame([res_full, res_chunks]).to_csv("reports/LAB3/dl_metrics.csv", index=False)
print("\nСохранено в reports/LAB3/dl_metrics.csv")
