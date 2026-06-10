import csv
import signal
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

import baseline


# Dataset ranges requested for the AI labels.
OUTPUT_PATH = "dataset.csv"
NUM_WORKERS = 12
CHUNKSIZE = 4

Y_CENTER_MIN = -1.5
Y_CENTER_MAX = 1.5
Y_CENTER_STEP = 0.1

Z_DISTANCE_MIN = 1.0
Z_DISTANCE_MAX = 2.0
Z_DISTANCE_STEP = 0.1

THETA_DEG_MIN = -20
THETA_DEG_MAX = 20
THETA_DEG_STEP = 2

_ETA = None
_D_ETA = None
_K = None


def stepped_values(start, stop, step, decimals=1):
    """Return inclusive stepped values without accumulating floating-point drift."""
    n_steps = int(round((stop - start) / step))
    return [round(start + i * step, decimals) for i in range(n_steps + 1)]


def mode_indices_from_positions(modes, y_center, rx_length, n_y):
    """Map physical mode positions to Rx grid indices in [0, n_y - 1]."""
    y_min = y_center - rx_length / 2.0
    y_max = y_center + rx_length / 2.0

    indices = np.rint((modes - y_min) / (y_max - y_min) * (n_y - 1)).astype(int)
    return np.clip(indices, 0, n_y - 1)


def format_int_list(values):
    return ";".join(str(int(v)) for v in values)


def init_worker():
    global _ETA, _D_ETA, _K
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _K = 2.0 * np.pi * baseline.FREQUENCY_GHZ * 1e9 / baseline.C0
    _ETA, _D_ETA = baseline.antenna_grid(baseline.TX_LENGTH, baseline.N_ETA)


def build_row(task):
    y_center, z_distance, theta_deg = task
    theta_rad = np.deg2rad(theta_deg)
    modes = baseline.null_steering_modes(
        _ETA,
        _D_ETA,
        z_distance,
        theta_rad,
        _K,
        baseline.TX_LENGTH,
        baseline.RX_LENGTH,
        y_center,
    )
    indices = mode_indices_from_positions(modes, y_center, baseline.RX_LENGTH, baseline.N_Y)

    return {
        "y_center_m": y_center,
        "z_distance_m": z_distance,
        "theta_deg": theta_deg,
        "focus_indices": format_int_list(indices),
    }


def make_dataset():
    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    y_values = stepped_values(Y_CENTER_MIN, Y_CENTER_MAX, Y_CENTER_STEP)
    z_values = stepped_values(Z_DISTANCE_MIN, Z_DISTANCE_MAX, Z_DISTANCE_STEP)
    theta_values = list(range(THETA_DEG_MIN, THETA_DEG_MAX + 1, THETA_DEG_STEP))
    tasks = [
        (y_center, z_distance, theta_deg)
        for y_center in y_values
        for z_distance in z_values
        for theta_deg in theta_values
    ]

    fieldnames = [
        "y_center_m",
        "z_distance_m",
        "theta_deg",
        "focus_indices",
    ]

    total = len(tasks)
    written = 0

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        print(f"workers: {NUM_WORKERS}")
        pool = Pool(processes=NUM_WORKERS, initializer=init_worker)
        progress_bar = tqdm(total=total, unit="row", dynamic_ncols=True)
        try:
            rows = pool.imap(build_row, tasks, chunksize=CHUNKSIZE)
            for row in rows:
                writer.writerow({name: row[name] for name in fieldnames})
                written += 1
                progress_bar.set_postfix(written=written)
                progress_bar.update(1)
        except KeyboardInterrupt:
            print("\nInterrupted. Terminating dataset workers...")
            pool.terminate()
            pool.join()
            raise SystemExit(130)
        else:
            pool.close()
            pool.join()
        finally:
            progress_bar.close()

    print(f"saved: {output_path}")
    print(f"written rows: {written}")


if __name__ == "__main__":
    make_dataset()
