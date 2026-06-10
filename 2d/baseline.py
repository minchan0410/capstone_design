import numpy as np
import matplotlib.pyplot as plt

# Coordinate convention used in this script:
#
#                 z
#                 ^
#                 |
#                 |  +deg
#                 |  /
#                 | /
#                 |/
# ----------------+----------------> y
#                /|
#               / |
#              /  |
#          -deg   |
#             eta=0
#
# Tx point coordinates:
#   src_y =  eta * cos(theta)
#   src_z = -eta * sin(theta)
#
# Physical tilt convention:
#   +theta: counterclockwise tilt
#   -theta: clockwise tilt
#
# ==============================================================
# Fixed physical parameters
# ==============================================================
FREQUENCY_GHZ = 28.0   # carrier frequency [GHz]
TX_LENGTH = 1.0        # Tx LIS length [m]
RX_LENGTH = 0.3       # Rx aperture length [m]
Y_CENTER = 1.5        # Rx center coordinate [m]
Z_DISTANCE = 2       # Tx/Rx distance in z direction [m]
THETA_DEG = -20.0       # Tx/Rx relative angle [deg]
N_ETA = 1600           # Tx aperture integration samples
N_Y = 200              # Rx plotting grid samples

C0 = 3.0e8


def antenna_grid(length, n_points):
    """Return uniformly sampled antenna coordinates and spacing."""
    values = np.linspace(-length / 2.0, length / 2.0, n_points)
    return values, length / (n_points - 1)


def propagation_distance(y_points, eta_points, z, theta_rad):
    """Distance from Tx coordinate eta to Rx coordinate y."""
    y = np.asarray(y_points, dtype=float).reshape(-1, 1)
    eta = np.asarray(eta_points, dtype=float).reshape(1, -1)
    return np.sqrt((y - eta * np.cos(theta_rad))**2 + (z + eta * np.sin(theta_rad))**2)


def focusing_function(eta, y_focus, z, theta_rad, k, tx_length):
    """Tx current distribution that focuses on y_focus."""
    r = propagation_distance(y_focus, eta, z, theta_rad).reshape(-1)
    return np.exp(1j * k * r) / tx_length**0.5


def received_field(y_points, eta, z, theta_rad, k, tx_current, d_eta):
    """Compute the received field at Rx coordinates."""
    y = np.atleast_1d(np.asarray(y_points, dtype=float))
    out = np.empty(y.size, dtype=np.complex128)

    for start in range(0, y.size, 512):
        end = min(start + 512, y.size)
        r = propagation_distance(y[start:end], eta, z, theta_rad)
        green = np.exp(-1j * k * r) / (4.0 * np.pi * r)
        out[start:end] = np.sum(green * tx_current, axis=1) * d_eta

    return out[0] if np.isscalar(y_points) else out


def first_null_after_focus(focus, direction, eta, z, theta_rad, k, tx_length, d_eta):
    """Find the first local minimum after the focus point in the given direction."""
    tx_current = focusing_function(eta, focus, z, theta_rad, k, tx_length)
    wavelength = 2.0 * np.pi / k
    beam_width = wavelength * z / max(abs(tx_length * np.cos(theta_rad)), tx_length * 0.1)

    if direction > 0:
        y_search = np.linspace(focus + beam_width * 0.05, focus + beam_width * 8.0, 1600)
    else:
        y_search = np.linspace(focus - beam_width * 8.0, focus - beam_width * 0.05, 1600)

    intensity = np.abs(received_field(y_search, eta, z, theta_rad, k, tx_current, d_eta))**2

    minima = np.flatnonzero(
        (intensity[1:-1] <= intensity[:-2]) & (intensity[1:-1] < intensity[2:])
    ) + 1

    if minima.size == 0:
        return None

    if direction > 0:
        return float(y_search[minima[0]])

    return float(y_search[minima[-1]])


def null_steering_modes(eta, d_eta, z, theta_rad, k, tx_length, rx_length, y_center):
    """Find communication mode positions using sequential null searching."""
    y_min = y_center - rx_length / 2.0
    y_max = y_center + rx_length / 2.0
    modes = [float(y_center)]
    min_step = rx_length * 1e-6

    for direction, in_range in ((1, lambda y: y <= y_max), (-1, lambda y: y >= y_min)):
        current = float(y_center)
        while True:
            next_null = first_null_after_focus(
                current, direction, eta, z, theta_rad, k, tx_length, d_eta
            )

            if next_null is None or not in_range(next_null):
                break

            if direction * (next_null - current) <= min_step:
                break

            modes.append(next_null)
            current = next_null

    return np.sort(np.array(modes, dtype=float))


def plot_modes(ax, modes, y_plot, eta, d_eta, z, theta_rad, k, title):
    """Plot normalized received intensity for each null-search mode."""
    colors = plt.cm.tab10(np.linspace(0, 1, modes.size))
    intensities = []

    for y_focus in modes:
        tx_current = focusing_function(eta, y_focus, z, theta_rad, k, TX_LENGTH)
        field = received_field(y_plot, eta, z, theta_rad, k, tx_current, d_eta)
        intensities.append(np.abs(field)**2)

    global_max = max(float(np.max(intensity)) for intensity in intensities)

    for idx, (y_focus, intensity) in enumerate(zip(modes, intensities)):
        normalized = intensity / max(global_max, 1e-30)
        ax.plot(y_plot, normalized, lw=1.8, color=colors[idx], label=f"Mode {idx + 1}: {y_focus:.3f} m")
        ax.plot(y_plot[np.argmax(normalized)], normalized.max(), "o", ms=4, color=colors[idx])

    ax.axvline(y_plot[0], color="black", ls="--", lw=1.0, alpha=0.6)
    ax.axvline(y_plot[-1], color="black", ls="--", lw=1.0, alpha=0.6)
    ax.set_xlim(y_plot[0], y_plot[-1])
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{title}\ntheta={np.rad2deg(theta_rad):.0f} deg, N={modes.size}", fontsize=10)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best", fontsize=5)


def run_null_search_single_angle():
    """Find null-search modes and plot them for the configured angle."""
    theta_rad = np.deg2rad(THETA_DEG)

    k = 2.0 * np.pi * FREQUENCY_GHZ * 1e9 / C0
    eta, d_eta = antenna_grid(TX_LENGTH, N_ETA)
    y_plot = np.linspace(Y_CENTER - RX_LENGTH / 2.0, Y_CENTER + RX_LENGTH / 2.0, N_Y)

    print("=" * 60)
    print(f"Null-search mode simulation started. Distance = {Z_DISTANCE} m, Y_Center = {Y_CENTER}, theta = {THETA_DEG} deg")
    print("=" * 60)

    modes = null_steering_modes(
        eta,
        d_eta,
        Z_DISTANCE,
        theta_rad,
        k,
        TX_LENGTH,
        RX_LENGTH,
        Y_CENTER,
    )

    print(f"modes: {np.array2string(modes, precision=4)}")

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle(f"Null-search communication modes [Distance = {Z_DISTANCE} m]", fontsize=14, fontweight="bold")
    plot_modes(ax, modes, y_plot, eta, d_eta, Z_DISTANCE, theta_rad, k, f"Angle = {THETA_DEG:.0f} deg")
    ax.set_xlabel("Receiver coordinate y [m]")
    ax.set_ylabel("Normalized field intensity")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_null_search_single_angle()
