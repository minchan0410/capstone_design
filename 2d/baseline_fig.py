import numpy as np
import matplotlib.pyplot as plt

FREQUENCY_GHZ = 28.0
TX_LENGTH = 1.0
RX_LENGTH = 0.3
Y_CENTER = 0
Z_DISTANCE = 2
THETA_DEG = 20.0
N_ETA = 1600
N_Y = 200

C0 = 3.0e8


def antenna_grid(length, n_points):
    values = np.linspace(-length / 2.0, length / 2.0, n_points)
    return values, length / (n_points - 1)


def propagation_distance(y_points, eta_points, z, theta_rad):
    y = np.asarray(y_points, dtype=float).reshape(-1, 1)
    eta = np.asarray(eta_points, dtype=float).reshape(1, -1)
    return np.sqrt((y - eta * np.cos(theta_rad))**2 + (z + eta * np.sin(theta_rad))**2)


def focusing_function(eta, y_focus, z, theta_rad, k, tx_length):
    r = propagation_distance(y_focus, eta, z, theta_rad).reshape(-1)
    return np.exp(1j * k * r) / tx_length**0.5


def received_field(y_points, eta, z, theta_rad, k, tx_current, d_eta):
    y = np.atleast_1d(np.asarray(y_points, dtype=float))
    out = np.empty(y.size, dtype=np.complex128)

    for start in range(0, y.size, 512):
        end = min(start + 512, y.size)
        r = propagation_distance(y[start:end], eta, z, theta_rad)
        green = np.exp(-1j * k * r) / (4.0 * np.pi * r)
        out[start:end] = np.sum(green * tx_current, axis=1) * d_eta

    return out[0] if np.isscalar(y_points) else out


def run_center_beam():
    theta_rad = np.deg2rad(THETA_DEG)
    k = 2.0 * np.pi * FREQUENCY_GHZ * 1e9 / C0
    eta, d_eta = antenna_grid(TX_LENGTH, N_ETA)

    y_plot = np.linspace(Y_CENTER - RX_LENGTH / 2.0, Y_CENTER + RX_LENGTH / 2.0, N_Y)

    tx_current = focusing_function(eta, Y_CENTER, Z_DISTANCE, theta_rad, k, TX_LENGTH)
    field = received_field(y_plot, eta, Z_DISTANCE, theta_rad, k, tx_current, d_eta)
    intensity = np.abs(field)**2
    normalized = intensity / np.max(intensity)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle(
        f"Center Beam [Distance = {Z_DISTANCE} m, theta = {THETA_DEG:.0f} deg]",
        fontsize=14, fontweight="bold"
    )

    ax.plot(y_plot, normalized, lw=2.0, color="steelblue", label=f"Focus: y = {Y_CENTER:.3f} m")
    ax.plot(y_plot[np.argmax(normalized)], normalized.max(), "o", ms=6, color="steelblue")
    ax.axvline(y_plot[0], color="black", ls="--", lw=1.0, alpha=0.6)
    ax.axvline(y_plot[-1], color="black", ls="--", lw=1.0, alpha=0.6)
    ax.set_xlim(y_plot[0], y_plot[-1])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Receiver coordinate y [m]")
    ax.set_ylabel("Normalized field intensity")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best", fontsize=9)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_center_beam()
