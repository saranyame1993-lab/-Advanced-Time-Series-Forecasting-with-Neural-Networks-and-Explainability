

# ==========================
# IMPORTS
# ==========================
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Tuple, List
import matplotlib.pyplot as plt
import random
plt.style.use("seaborn-v0_8")

# ==========================================================
# 1. SYNTHETIC MULTI-SEASONAL DATASET GENERATION
# ==========================================================
def generate_synthetic_series(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    np.random.seed(seed)

    t = np.arange(n)
    trend = 0.005 * t
    seasonal1 = 2 * np.sin(2 * np.pi * t / 30)
    seasonal2 = 1 * np.sin(2 * np.pi * t / 200)
    noise = np.random.normal(0, 0.3, size=n)

    series = trend + seasonal1 + seasonal2 + noise
    return pd.DataFrame({"value": series})


# ==========================================================
# 2. DATASET CLASS
# ==========================================================
class WindowedDataset(Dataset):
    def __init__(self, series: np.ndarray, backcast: int, forecast: int):
        self.series = series
        self.backcast = backcast
        self.forecast = forecast

    def __len__(self):
        return len(self.series) - (self.backcast + self.forecast)

    def __getitem__(self, idx):
        x = self.series[idx: idx + self.backcast]
        y = self.series[idx + self.backcast: idx + self.backcast + self.forecast]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# ==========================================================
# 3–4. N-BEATS BLOCK + MODEL
# ==========================================================
class NBeatsBlock(nn.Module):
    def __init__(self, input_size: int, hidden: int, thetas_dim: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.theta_layer = nn.Linear(hidden, thetas_dim)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        theta = self.theta_layer(self.fc(x))

        backcast = theta[:, :x.size(1)]
        forecast = theta[:, x.size(1):]
        return backcast, forecast


class NBeats(nn.Module):
    def __init__(self, backcast: int, forecast: int, stacks: int = 4, hidden: int = 256):
        super().__init__()
        self.blocks = nn.ModuleList([
            NBeatsBlock(backcast, hidden, backcast + forecast)
            for _ in range(stacks)
        ])

    def forward(self, x):
        residual = x
        forecast_total = 0

        for block in self.blocks:
            b, f = block(residual)
            residual = residual - b
            forecast_total = forecast_total + f

        return forecast_total


# ==========================================================
# 5. TRAINING + EVALUATION LOOP
# ==========================================================
def train_epoch(model, loader, optim, loss_fn):
    model.train()
    total = 0
    for x, y in loader:
        optim.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        optim.step()
        total += loss.item()
    return total / len(loader)


def evaluate(model, loader, loss_fn):
    model.eval()
    total = 0
    preds, actuals = [], []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x)
            loss = loss_fn(pred, y)
            total += loss.item()
            preds.append(pred.numpy())
            actuals.append(y.numpy())
    return total / len(loader), np.concatenate(preds), np.concatenate(actuals)


# ==========================================================
# 6. EXPANDING WINDOW CROSS-VALIDATION
# ==========================================================
def expanding_cv(series, backcast, forecast, splits=3):
    params_grid = [
        {"hidden": 128, "stacks": 2},
        {"hidden": 256, "stacks": 4},
    ]

    cv_results = []
    best_rmse = float("inf")
    best_params = None

    for params in params_grid:
        rmses = []
        for i in range(splits):
            cutoff = int(len(series) * (0.6 + i * 0.1))
            train = series[:cutoff]
            val = series[cutoff - backcast - forecast: cutoff + forecast]

            train_ds = WindowedDataset(train, backcast, forecast)
            val_ds = WindowedDataset(val, backcast, forecast)

            train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
            val_dl = DataLoader(val_ds, batch_size=32, shuffle=False)

            model = NBeats(backcast, forecast, stacks=params["stacks"], hidden=params["hidden"])
            optim = torch.optim.Adam(model.parameters(), lr=1e-3)
            loss_fn = nn.MSELoss()

            for _ in range(5):
                train_epoch(model, train_dl, optim, loss_fn)

            val_loss, _, _ = evaluate(model, val_dl, loss_fn)
            rmses.append(np.sqrt(val_loss))

        avg_rmse = np.mean(rmses)
        cv_results.append((params, rmses, avg_rmse))

        if avg_rmse < best_rmse:
            best_rmse, best_params = avg_rmse, params

    # ---------- Plot CV RMSE ----------
    labels = [str(c[0]) for c in cv_results]
    rmse_values = [c[2] for c in cv_results]

    plt.figure(figsize=(8, 4))
    plt.bar(range(len(rmse_values)), rmse_values)
    plt.xticks(range(len(rmse_values)), labels)
    plt.title("Cross-Validation RMSE by Hyperparameter Setting")
    plt.ylabel("RMSE")
    plt.show()

    return best_params


# ==========================================================
# 7. MAIN EXECUTION PIPELINE WITH PLOTS
# ==========================================================
if __name__ == "__main__":
    # Generate dataset
    df = generate_synthetic_series()
    series = df["value"].values.astype(np.float32)

    # ---- Plot entire series ----
    plt.figure(figsize=(10, 4))
    plt.plot(series)
    plt.title("Synthetic Multi-Seasonal Time Series")
    plt.show()

    backcast = 60
    forecast = 30

    # Hyperparameter tuning
    best = expanding_cv(series, backcast, forecast)
    print("Best Params:", best)

    # Train/test split
    train = series[:-300]
    test = series[-(300 + backcast + forecast):]

    # ---- Plot split ----
    plt.figure(figsize=(10, 4))
    plt.plot(range(len(train)), train, label="Train")
    plt.plot(range(len(train), len(train) + len(test)), test, label="Test")
    plt.title("Train / Test Split")
    plt.legend()
    plt.show()

    train_ds = WindowedDataset(train, backcast, forecast)
    test_ds = WindowedDataset(test, backcast, forecast)

    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = NBeats(backcast, forecast, stacks=best["stacks"], hidden=best["hidden"])
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    # Training
    train_losses = []
    for epoch in range(15):
        loss = train_epoch(model, train_dl, optim, loss_fn)
        train_losses.append(loss)
        print(f"Epoch {epoch+1}, Loss={loss:.4f}")

    # ---- Plot training curve ----
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses)
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.show()

    # Evaluation
    test_loss, preds, actual = evaluate(model, test_dl, loss_fn)
    rmse = np.sqrt(test_loss)
    mae = mean_absolute_error(actual.flatten(), preds.flatten())
    print("\nFinal RMSE:", rmse)
    print("Final MAE:", mae)

    # ---- Final Forecast Plot ----
    plt.figure(figsize=(10, 4))
    plt.plot(actual[-1], label="Actual")
    plt.plot(preds[-1], label="Forecast")
    plt.title("Final Forecast vs Actual")
    plt.legend()
    plt.show()

    # ---- Plot Learned Basis Functions ----
    with torch.no_grad():
        example_x, _ = test_ds[0]
        example_x = example_x.unsqueeze(0)
        block = model.blocks[-1]
        theta = block.theta_layer(block.fc(example_x)).numpy().flatten()

    backcast_theta = theta[:backcast]
    forecast_theta = theta[backcast:]

    plt.figure(figsize=(12, 4))
    plt.plot(backcast_theta, label="Backcast Basis (Reconstruction)")
    plt.title("Learned Backcast Basis Function (N-BEATS)")
    plt.legend()
    plt.show()

    plt.figure(figsize=(12, 4))
    plt.plot(forecast_theta, label="Forecast Basis (Trend/Seasonality)")
    plt.title("Learned Forecast Basis Function (N-BEATS)")
    plt.legend()
    plt.show()
