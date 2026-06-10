import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

import baseline
import train as train_module

CHECKPOINT_PATH = "focus_model.pt"
N_SAMPLES = 100

Y_MIN, Y_MAX = -1.5, 1.5
Z_MIN, Z_MAX = 1.0, 2.0
DEG_MIN, DEG_MAX = -20.0, 20.0

Y_BINS = 6
Z_BINS = 5


def load_model():
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    n_y = int(checkpoint["n_y"])
    net = train_module.FocusMLP(n_y)
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()
    return net, checkpoint


def get_true_indices(k, eta, d_eta, y, z, deg):
    theta_rad = np.deg2rad(deg)
    modes = baseline.null_steering_modes(
        eta, d_eta, z, theta_rad, k,
        baseline.TX_LENGTH, baseline.RX_LENGTH, y,
    )
    y_min = y - baseline.RX_LENGTH / 2.0
    y_max = y + baseline.RX_LENGTH / 2.0
    indices = np.rint((modes - y_min) / (y_max - y_min) * (baseline.N_Y - 1)).astype(int)
    return sorted(np.clip(indices, 0, baseline.N_Y - 1).tolist())


def get_pred_indices(net, checkpoint, y, z, deg):
    feature = np.array([y, z, deg], dtype=np.float32)
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    normalized = (feature - mean) / std
    with torch.no_grad():
        logits = net(torch.tensor(normalized, dtype=torch.float32).view(1, 3))
        probs = torch.sigmoid(logits[0])
    threshold = train_module.PEAK_THRESHOLD
    return train_module.pick_local_peaks(probs, threshold=threshold)


def is_match(pred, true, tol):
    if len(pred) != len(true):
        return False
    if not pred:
        return True
    return all(abs(p - t) <= tol for p, t in zip(pred, true))


def make_heatmap_grid(results, key, y_edges, z_edges):
    ny = len(y_edges) - 1
    nz = len(z_edges) - 1
    counts = np.zeros((nz, ny))
    hits = np.zeros((nz, ny))
    for r in results:
        yi = min(int(np.searchsorted(y_edges[1:], r["y"])), ny - 1)
        zi = min(int(np.searchsorted(z_edges[1:], r["z"])), nz - 1)
        counts[zi, yi] += 1
        hits[zi, yi] += r[key]
    return np.where(counts > 0, hits / counts, np.nan)


def plot_heatmaps(results, y_edges, z_edges):
    metrics = [
        ("exact", "Exact match"),
        ("tol1",  "±1 tolerance"),
        ("tol2",  "±2 tolerance"),
        ("count", "Count match"),
    ]

    y_labels = [f"{y_edges[i]:.1f}~{y_edges[i+1]:.1f}" for i in range(len(y_edges) - 1)]
    z_labels = [f"{z_edges[i]:.1f}~{z_edges[i+1]:.1f}" for i in range(len(z_edges) - 1)]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    for ax, (key, title) in zip(axes, metrics):
        grid = make_heatmap_grid(results, key, y_edges, z_edges)
        im = ax.imshow(grid, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto", origin="lower")
        ax.set_xticks(range(len(y_labels)))
        ax.set_xticklabels(y_labels, fontsize=7, rotation=30, ha="right")
        ax.set_yticks(range(len(z_labels)))
        ax.set_yticklabels(z_labels, fontsize=7)
        ax.set_xlabel("Y center [m]", fontsize=9)
        ax.set_ylabel("Z distance [m]", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for zi in range(grid.shape[0]):
            for yi in range(grid.shape[1]):
                val = grid[zi, yi]
                if not np.isnan(val):
                    color = "black" if 0.25 < val < 0.75 else "white"
                    ax.text(yi, zi, f"{val:.2f}", ha="center", va="center",
                            fontsize=7, color=color)

    n = len(results)
    fig.suptitle(
        f"Accuracy Heatmap  |  N={n}  |  Y×Z bins={Y_BINS}×{Z_BINS}",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig("evaluation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.show()


def make_samples(rng, n):
    y_edges = np.linspace(Y_MIN, Y_MAX, Y_BINS + 1)
    z_edges = np.linspace(Z_MIN, Z_MAX, Z_BINS + 1)

    # 각 셀에 1개씩 보장 (stratified)
    y_list, z_list, deg_list = [], [], []
    for zi in range(Z_BINS):
        for yi in range(Y_BINS):
            y_list.append(np.round(rng.uniform(y_edges[yi], y_edges[yi + 1]), 2))
            z_list.append(np.round(rng.uniform(z_edges[zi], z_edges[zi + 1]), 2))
            deg_list.append(np.round(rng.uniform(DEG_MIN, DEG_MAX), 2))

    # 나머지는 완전 랜덤
    extra = max(0, n - Y_BINS * Z_BINS)
    if extra:
        y_list   += np.round(rng.uniform(Y_MIN,   Y_MAX,   extra), 2).tolist()
        z_list   += np.round(rng.uniform(Z_MIN,   Z_MAX,   extra), 2).tolist()
        deg_list += np.round(rng.uniform(DEG_MIN, DEG_MAX, extra), 2).tolist()

    idx = rng.permutation(len(y_list))
    return np.array(y_list)[idx], np.array(z_list)[idx], np.array(deg_list)[idx]


def main():
    rng = np.random.default_rng(42)
    y_vals, z_vals, deg_vals = make_samples(rng, N_SAMPLES)

    net, checkpoint = load_model()
    k = 2.0 * np.pi * baseline.FREQUENCY_GHZ * 1e9 / baseline.C0
    eta, d_eta = baseline.antenna_grid(baseline.TX_LENGTH, baseline.N_ETA)

    results = []
    for y, z, deg in tqdm(zip(y_vals, z_vals, deg_vals), total=N_SAMPLES, desc="evaluating"):
        y, z, deg = float(y), float(z), float(deg)
        true_idx = get_true_indices(k, eta, d_eta, y, z, deg)
        pred_idx = get_pred_indices(net, checkpoint, y, z, deg)
        results.append({
            "y": y, "z": z, "deg": deg,
            "true": true_idx, "pred": pred_idx,
            "exact": int(is_match(pred_idx, true_idx, 0)),
            "tol1":  int(is_match(pred_idx, true_idx, 1)),
            "tol2":  int(is_match(pred_idx, true_idx, 2)),
            "count": int(len(pred_idx) == len(true_idx)),
        })

    n = len(results)
    print(f"\n{'='*40}")
    print(f"N = {n}")
    print(f"Exact match  : {sum(r['exact'] for r in results) / n:.1%}")
    print(f"±1 tolerance : {sum(r['tol1']  for r in results) / n:.1%}")
    print(f"±2 tolerance : {sum(r['tol2']  for r in results) / n:.1%}")
    print(f"Count match  : {sum(r['count'] for r in results) / n:.1%}")
    print(f"{'='*40}\n")

    y_edges = np.linspace(Y_MIN, Y_MAX, Y_BINS + 1)
    z_edges = np.linspace(Z_MIN, Z_MAX, Z_BINS + 1)
    plot_heatmaps(results, y_edges, z_edges)


if __name__ == "__main__":
    main()
