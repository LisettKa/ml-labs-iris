import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import logging

logging.basicConfig(
    filename="reports/LAB3/dl_negative.log", level=logging.INFO, filemode="w"
)
logger = logging.getLogger(__name__)

df = pd.read_csv("data/raw/iris.csv")
X = df.drop(columns=["target", "species"]).values
y = df["target"].values
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

X_tr_t, y_tr_t, X_te_t = (
    torch.FloatTensor(X_tr),
    torch.LongTensor(y_tr),
    torch.FloatTensor(X_te),
)


class IrisMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.net(x)


def train_once(seed=None):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    model = IrisMLP()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    for _ in range(20):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_tr_t), y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_te_t).argmax(dim=1).numpy()
    return accuracy_score(y_te, preds)


print("Запуск негативных контролей для DL...")

acc1 = train_once(seed=42)
acc2 = train_once(seed=42)
logger.info(f"С seed (42): acc1={acc1:.5f}, acc2={acc2:.5f}")
if abs(acc1 - acc2) < 1e-5:
    logger.info("[OK] Прогоны с фиксацией зерна совпадают (разница < 1e-5).")

acc_no1 = train_once(seed=None)
acc_no2 = train_once(seed=None)
logger.info(f"БЕЗ seed: acc1={acc_no1:.5f}, acc2={acc_no2:.5f}")
if abs(acc_no1 - acc_no2) > 0:
    logger.info(
        "[OK] Без seed результаты различаются. Это доказывает необходимость фиксации."
    )

print("Лог сохранен в reports/LAB3/dl_negative.log")
