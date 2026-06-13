import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import baseline


BASE_DIR = Path(__file__).resolve().parent
TRAIN_CONFIG = baseline.CONFIG["train"]


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def parse_int_list(text):
    if not text:
        return []
    return [int(value) for value in text.split(";") if value]


def multihot_label(indices, grid_n):
    label = np.zeros(grid_n * grid_n, dtype=np.float32)
    for index in indices:
        if 0 <= index < grid_n * grid_n:
            label[index] = 1.0
    return label


def load_dataset(path=None):
    dataset_path = resolve_path(path or TRAIN_CONFIG["dataset_path"])
    grid_n = int(baseline.CONFIG["rx_grid_n"])

    x_rows = []
    y_rows = []

    with dataset_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            x_rows.append(
                [
                    float(row["rx_x_m"]),
                    float(row["rx_y_m"]),
                    float(row["rx_z_m"]),
                ]
            )
            indices = parse_int_list(row["focus_indices"])
            y_rows.append(multihot_label(indices, grid_n))

    if not x_rows:
        raise ValueError(f"No data found in {dataset_path}. Run make_dataset.py first.")

    return np.asarray(x_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.float32)


def normalize_features(x):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1.0e-8] = 1.0
    return (x - mean) / std, mean.astype(np.float32), std.astype(np.float32)


def pos_weight(y):
    positives = y.sum(axis=0)
    negatives = y.shape[0] - positives
    return torch.tensor(negatives / np.maximum(positives, 1.0), dtype=torch.float32)


class Focus3DMLP(nn.Module):
    def __init__(self, output_size, input_size=3, hidden_size=None, hidden_layers=None, dropout=None):
        super().__init__()
        hidden = int(hidden_size if hidden_size is not None else TRAIN_CONFIG["hidden_size"])
        n_layers = int(hidden_layers if hidden_layers is not None else TRAIN_CONFIG.get("hidden_layers", 4))
        drop = float(dropout if dropout is not None else TRAIN_CONFIG["dropout"])

        layers = []
        in_dim = int(input_size)
        for _ in range(n_layers):
            layers.extend([nn.Linear(in_dim, hidden), nn.GELU()])
            if drop > 0.0:
                layers.append(nn.Dropout(drop))
            in_dim = hidden
        layers.append(nn.Linear(hidden, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def pick_pred_indices(prob, threshold=None, grid_n=None):
    if hasattr(prob, "detach"):
        prob = prob.detach().cpu().numpy()
    else:
        prob = np.asarray(prob, dtype=float)

    if threshold is None:
        threshold = float(TRAIN_CONFIG["peak_threshold"])
    if grid_n is None:
        grid_n = int(baseline.CONFIG["rx_grid_n"])

    mode = str(TRAIN_CONFIG.get("peak_selection", "threshold")).lower()
    if mode == "threshold":
        return np.flatnonzero(prob >= threshold).astype(int).tolist()
    if mode != "local_peak":
        raise ValueError(f"Unknown peak_selection: {mode}")

    grid = prob.reshape(grid_n, grid_n)
    peaks = []

    for row in range(grid_n):
        r0 = max(0, row - 1)
        r1 = min(grid_n, row + 2)
        for col in range(grid_n):
            value = grid[row, col]
            if value < threshold:
                continue
            c0 = max(0, col - 1)
            c1 = min(grid_n, col + 2)
            neighborhood = grid[r0:r1, c0:c1]
            if value >= float(np.max(neighborhood)) and np.count_nonzero(neighborhood == value) == 1:
                peaks.append(row * grid_n + col)

    return peaks


def multihot_indices(target, threshold=0.5):
    if hasattr(target, "detach"):
        target = target.detach().cpu().numpy()
    else:
        target = np.asarray(target, dtype=float)
    return np.flatnonzero(target >= threshold).astype(int).tolist()


def indices_match(pred, true, tolerance=None, grid_n=None):
    if tolerance is None:
        tolerance = int(TRAIN_CONFIG["peak_tolerance_grid"])
    if grid_n is None:
        grid_n = int(baseline.CONFIG["rx_grid_n"])
    if len(pred) != len(true):
        return False

    pred_rc = [(idx // grid_n, idx % grid_n) for idx in pred]
    true_rc = [(idx // grid_n, idx % grid_n) for idx in true]
    used = [False] * len(pred_rc)

    def backtrack(true_index):
        if true_index == len(true_rc):
            return True
        tr, tc = true_rc[true_index]
        for pred_index, (pr, pc) in enumerate(pred_rc):
            if used[pred_index]:
                continue
            if max(abs(pr - tr), abs(pc - tc)) <= tolerance:
                used[pred_index] = True
                if backtrack(true_index + 1):
                    return True
                used[pred_index] = False
        return False

    return backtrack(0)


def peak_score(logits, targets):
    probs = torch.sigmoid(logits)
    correct = 0

    for prob, target in zip(probs, targets):
        pred = pick_pred_indices(prob)
        true = multihot_indices(target)
        if indices_match(pred, true):
            correct += 1

    return correct / max(len(targets), 1)


def train():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x, y = load_dataset()
    x, mean, std = normalize_features(x)

    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    loader = DataLoader(
        dataset,
        batch_size=int(TRAIN_CONFIG["batch_size"]),
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )

    model = Focus3DMLP(output_size=y.shape[1]).to(device)
    if bool(TRAIN_CONFIG.get("use_pos_weight", False)):
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight(y).to(device))
    else:
        loss_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(TRAIN_CONFIG["lr"]),
        weight_decay=float(TRAIN_CONFIG["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(TRAIN_CONFIG["epochs"]),
        eta_min=1.0e-5,
    )

    checkpoint_path = resolve_path(TRAIN_CONFIG["checkpoint_path"])
    best_loss = float("inf")

    print(f"dataset rows: {len(x):,}")
    print("input features: rx_x_m, rx_y_m, rx_z_m")
    print(f"output grid: {baseline.CONFIG['rx_grid_n']} x {baseline.CONFIG['rx_grid_n']}")
    print(f"peak selection: {TRAIN_CONFIG.get('peak_selection', 'threshold')}")
    print(f"device: {device}")

    for epoch in tqdm(range(1, int(TRAIN_CONFIG["epochs"]) + 1), desc="training", unit="epoch"):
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
        train_loss = loss_sum / max(count, 1)
        train_peak = peak_sum / max(count, 1)
        tqdm.write(f"epoch {epoch:03d} | loss={train_loss:.5f} | peak={train_peak:.4f}")

        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "feature_mean": mean,
                    "feature_std": std,
                    "rx_grid_n": int(baseline.CONFIG["rx_grid_n"]),
                    "output_size": int(y.shape[1]),
                    "feature_columns": ["rx_x_m", "rx_y_m", "rx_z_m"],
                    "label_encoding": "multi_hot",
                    "baseline_config": baseline.CONFIG,
                    "train_config": TRAIN_CONFIG,
                    "best_loss": best_loss,
                },
                checkpoint_path,
            )

    print(f"saved: {checkpoint_path}")
    print(f"best loss: {best_loss:.5f}")


if __name__ == "__main__":
    train()
