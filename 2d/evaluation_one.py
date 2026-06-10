import numpy as np
import torch
import matplotlib.pyplot as plt

import baseline
import train as focus_model


CHECKPOINT_PATH = "focus_model.pt"
PLOT_N_Y = 500


Y_ = 0
Z_ = 1.05
DEG_ = 1


def rx_grid(y_center, n_y=PLOT_N_Y):
    return np.linspace(
        y_center - baseline.RX_LENGTH / 2.0,
        y_center + baseline.RX_LENGTH / 2.0,
        n_y,
    )


def positions_to_indices(positions, y_center, n_y):
    y_min = y_center - baseline.RX_LENGTH / 2.0
    y_max = y_center + baseline.RX_LENGTH / 2.0
    indices = np.rint((positions - y_min) / (y_max - y_min) * (n_y - 1)).astype(int)
    return np.clip(indices, 0, n_y - 1)


def indices_to_positions(indices, y_center, n_y):
    y_min = y_center - baseline.RX_LENGTH / 2.0
    y_max = y_center + baseline.RX_LENGTH / 2.0
    indices = np.asarray(indices, dtype=float)
    return y_min + indices / (n_y - 1) * (y_max - y_min)


def get_baseline_modes(y_center, z_distance, theta_deg):
    k = 2.0 * np.pi * baseline.FREQUENCY_GHZ * 1e9 / baseline.C0
    eta, d_eta = baseline.antenna_grid(baseline.TX_LENGTH, baseline.N_ETA)
    theta_rad = np.deg2rad(theta_deg)

    modes = baseline.null_steering_modes(
        eta,
        d_eta,
        z_distance,
        theta_rad,
        k,
        baseline.TX_LENGTH,
        baseline.RX_LENGTH,
        y_center,
    )
    return modes


def load_ai_model():
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    n_y = int(checkpoint["n_y"])

    net = focus_model.FocusMLP(n_y)
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()

    return net, checkpoint


def get_ai_prediction(net, checkpoint, y_center, z_distance, theta_deg):
    feature = np.array([y_center, z_distance, theta_deg], dtype=np.float32)
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    normalized = (feature - mean) / std

    with torch.no_grad():
        logits = net(torch.tensor(normalized, dtype=torch.float32).view(1, 3))
        probs = torch.sigmoid(logits[0])

    threshold = focus_model.PEAK_THRESHOLD
    indices = focus_model.pick_local_peaks(probs, threshold=threshold)
    return indices, probs.cpu().numpy()


def plot_all(y_center, z_distance, theta_deg, baseline_modes, ai_indices, n_y, ai_probs):
    y = rx_grid(y_center, PLOT_N_Y)
    baseline_indices = positions_to_indices(baseline_modes, y_center, n_y)
    ai_positions = indices_to_positions(ai_indices, y_center, n_y)
    ai_modes = np.asarray(ai_positions, dtype=float)

    k = 2.0 * np.pi * baseline.FREQUENCY_GHZ * 1e9 / baseline.C0
    eta, d_eta = baseline.antenna_grid(baseline.TX_LENGTH, baseline.N_ETA)
    theta_rad = np.deg2rad(theta_deg)

    fig, axes = plt.subplots(3, 1, figsize=(10, 10))
    fig.suptitle(
        f"y={y_center:.4f} m  |  z={z_distance:.4f} m  |  deg={theta_deg:.4f}",
        fontsize=12,
        fontweight="bold",
    )

    draw_intensity_modes(axes[0], baseline_modes, y, eta, d_eta, z_distance, theta_rad, k, "Baseline null-search modes")
    draw_intensity_modes(axes[1], ai_modes, y, eta, d_eta, z_distance, theta_rad, k, "AI predicted modes")
    axes[0].set_xlabel("")
    axes[1].set_xlabel("")

    ax = axes[2]
    x_idx = np.arange(len(ai_probs))
    ax.plot(x_idx, ai_probs, color="steelblue", lw=1.5)
    for idx in ai_indices:
        ax.axvline(idx, color="orange", ls=":", lw=1.2)
        ax.plot(idx, ai_probs[idx], "o", color="red", ms=5, zorder=5)
        ax.text(idx, min(ai_probs[idx] + 0.03, 1.0), str(idx), ha="center", fontsize=8, color="orange")
    ax.set_xlim(0, len(ai_probs) - 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Grid index")
    ax.set_ylabel("Probability")
    ax.set_title("AI sigmoid output", fontsize=10)
    ax.grid(True, alpha=0.35)

    text = (
        f"Baseline N={len(baseline_modes)}, indices={baseline_indices.tolist()}\n"
        f"AI N={len(ai_indices)}, indices={ai_indices}"
    )
    fig.text(0.01, 0.01, text, fontsize=9, va="bottom")

    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    plt.show()


def draw_intensity_modes(ax, modes, y, eta, d_eta, z_distance, theta_rad, k, title):
    if len(modes) == 0:
        ax.set_title(f"{title}\ntheta={np.rad2deg(theta_rad):.0f} deg, N=0", fontsize=10)
        ax.set_xlim(y[0], y[-1])
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.35)
        return

    colors = plt.cm.tab10(np.linspace(0, 1, len(modes)))
    intensities = []

    for y_focus in modes:
        tx_current = baseline.focusing_function(eta, y_focus, z_distance, theta_rad, k, baseline.TX_LENGTH)
        field = baseline.received_field(y, eta, z_distance, theta_rad, k, tx_current, d_eta)
        intensities.append(np.abs(field) ** 2)

    global_max = max(float(np.max(intensity)) for intensity in intensities)

    for color, intensity in zip(colors, intensities):
        normalized = intensity / max(global_max, 1e-30)
        ax.plot(y, normalized, lw=1.8, color=color)
        ax.plot(y[np.argmax(normalized)], normalized.max(), "o", ms=4, color=color)

    ax.axvline(y[0], color="black", ls="--", lw=1.0, alpha=0.6)
    ax.axvline(y[-1], color="black", ls="--", lw=1.0, alpha=0.6)
    ax.set_xlim(y[0], y[-1])
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{title}\ntheta={np.rad2deg(theta_rad):.0f} deg, N={len(modes)}", fontsize=10)
    ax.grid(True, alpha=0.35)


def main():
    net, checkpoint = load_ai_model()

    baseline_modes = get_baseline_modes(Y_, Z_, DEG_)
    ai_indices, ai_probs = get_ai_prediction(net, checkpoint, Y_, Z_, DEG_)
    n_y = int(checkpoint["n_y"])
    ai_positions = indices_to_positions(ai_indices, Y_, n_y)

    print("Input")
    print(f"  y_center_m  = {Y_}")
    print(f"  z_distance_m = {Z_}")
    print(f"  theta_deg   = {DEG_}")
    print()
    print(f"Baseline modes ({len(baseline_modes)}):")
    print(np.array2string(baseline_modes, precision=6))
    print(f"Baseline indices:")
    print(positions_to_indices(baseline_modes, Y_, n_y).tolist())
    print()
    print(f"AI modes ({len(ai_indices)}):")
    print(np.array2string(ai_positions, precision=6))
    print(f"AI indices:")
    print(ai_indices)

    plot_all(Y_, Z_, DEG_, baseline_modes, ai_indices, n_y, ai_probs)


if __name__ == "__main__":
    main()
