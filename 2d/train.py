import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import baseline


DATASET_PATH = "dataset.csv"
CHECKPOINT_PATH = "focus_model.pt"

BATCH_SIZE = 512
EPOCHS = 5000
LR = 1e-3
HIDDEN_SIZE = 256

PEAK_THRESHOLD = 0.4
PEAK_MIN_DISTANCE = 3
LABEL_SIGMA = 1.2  # Gaussian soft label width in grid units


class FocusMLP(nn.Module):
    def __init__(self, n_y):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, HIDDEN_SIZE),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN_SIZE, n_y),
        )

    def forward(self, x):
        return self.net(x)


def load_dataset(path=DATASET_PATH, n_y=baseline.N_Y):
    x_rows = []
    y_rows = []

    with Path(path).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            x_rows.append([
                float(row["y_center_m"]),
                float(row["z_distance_m"]),
                float(row["theta_deg"]),
            ])

            label = np.zeros(n_y, dtype=np.float32)
            i_range = np.arange(n_y, dtype=np.float32)
            for value in row["focus_indices"].split(";"):
                if value:
                    idx = int(value)
                    if 0 <= idx < n_y:
                        bump = np.exp(-0.5 * ((i_range - idx) / LABEL_SIGMA) ** 2)
                        label = np.maximum(label, bump)
            y_rows.append(label)

    if not x_rows:
        raise ValueError(f"No data found in {path}. Run make_dataset.py first.")

    x = np.asarray(x_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.float32)
    return x, y


def normalize(x):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1.0
    return (x - mean) / std, mean, std


def pos_weight(y):
    positives = y.sum(axis=0)
    negatives = y.shape[0] - positives
    return torch.tensor(negatives / np.maximum(positives, 1.0), dtype=torch.float32)


def pick_local_peaks(prob, threshold=PEAK_THRESHOLD):
    if hasattr(prob, "detach"):
        prob = prob.detach().cpu().numpy()
    else:
        prob = np.asarray(prob, dtype=float)

    peaks = []
    for i in range(1, len(prob) - 1):
        if prob[i] >= threshold and prob[i] > prob[i - 1] and prob[i] > prob[i + 1]:
            peaks.append(i)

    return peaks


def peaks_match(pred, true, tolerance=1):
    if len(pred) != len(true):
        return False
    return all(abs(p - t) <= tolerance for p, t in zip(pred, true))


def peak_score(logits, targets):
    probs = torch.sigmoid(logits)
    correct = 0

    for prob, target in zip(probs, targets):
        pred = pick_local_peaks(prob)
        true = pick_local_peaks(target)
        if peaks_match(pred, true, tolerance=1):
            correct += 1

    return correct / max(len(targets), 1)


def train():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x, y = load_dataset()
    x, mean, std = normalize(x)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=True,
    )

    model = FocusMLP(baseline.N_Y).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_loss = float("inf")
    print(f"dataset rows: {len(x):,}")
    print(f"device: {device}")

    for epoch in tqdm(range(1, EPOCHS + 1), desc="training", unit="epoch"):
        model.train()
        loss_sum = 0.0
        peak_sum = 0.0
        count = 0

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)
            loss = loss_fn(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_size = xb.size(0)
            loss_sum += float(loss.item()) * batch_size
            peak_sum += peak_score(logits.detach(), yb) * batch_size
            count += batch_size

        scheduler.step()
        train_loss = loss_sum / count
        train_peak = peak_sum / count
        tqdm.write(f"epoch {epoch:03d} | loss={train_loss:.5f} | peak={train_peak:.4f}")

        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "feature_mean": mean,
                    "feature_std": std,
                    "n_y": baseline.N_Y,
                    "peak_threshold": PEAK_THRESHOLD,
                    "peak_min_distance": PEAK_MIN_DISTANCE,
                    "best_loss": best_loss,
                },
                CHECKPOINT_PATH,
            )

    print(f"saved: {CHECKPOINT_PATH}")
    print(f"best loss: {best_loss:.5f}")


if __name__ == "__main__":
    train()
