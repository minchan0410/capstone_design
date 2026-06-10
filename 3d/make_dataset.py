import csv
import signal
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

import baseline


BASE_DIR = Path(__file__).resolve().parent
DATASET_CONFIG = baseline.CONFIG["dataset"]


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def stepped_values(spec):
    if "values" in spec:
        return [float(value) for value in spec["values"]]

    start = float(spec["min"])
    stop = float(spec["max"])
    step = float(spec["step"])
    decimals = int(spec.get("decimals", 6))

    if step <= 0.0:
        raise ValueError("dataset range step must be positive")

    n_steps = int(round((stop - start) / step))
    return [round(start + i * step, decimals) for i in range(n_steps + 1)]


def pose_tasks():
    x_values = stepped_values(DATASET_CONFIG["x_m"])
    y_values = stepped_values(DATASET_CONFIG["y_m"])
    z_values = stepped_values(DATASET_CONFIG["z_m"])

    if bool(DATASET_CONFIG.get("rotation_enabled", True)):
        roll_values = stepped_values(DATASET_CONFIG["roll_deg"])
        pitch_values = stepped_values(DATASET_CONFIG["pitch_deg"])
        yaw_values = stepped_values(DATASET_CONFIG["yaw_deg"])
    else:
        roll_values = [0.0]
        pitch_values = [0.0]
        yaw_values = [0.0]

    return [
        (x_m, y_m, z_m, roll_deg, pitch_deg, yaw_deg)
        for x_m in x_values
        for y_m in y_values
        for z_m in z_values
        for roll_deg in roll_values
        for pitch_deg in pitch_values
        for yaw_deg in yaw_values
    ]


def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def build_row(task):
    x_m, y_m, z_m, roll_deg, pitch_deg, yaw_deg = task
    pose = baseline.Pose6D(
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
    )
    result = baseline.find_communication_modes(pose, baseline.CONFIG, verbose=False)

    return {
        "rx_x_m": x_m,
        "rx_y_m": y_m,
        "rx_z_m": z_m,
        "roll_deg": roll_deg,
        "pitch_deg": pitch_deg,
        "yaw_deg": yaw_deg,
        "mode_count": result["mode_count"],
        "focus_indices": baseline.format_indices(result["focus_indices"]),
        "worst_correlation_db": f"{result['worst_correlation_db']:.6f}",
        "elapsed_s": f"{result['elapsed_s']:.6f}",
    }


def make_dataset():
    output_path = resolve_path(DATASET_CONFIG["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tasks = pose_tasks()
    fieldnames = [
        "rx_x_m",
        "rx_y_m",
        "rx_z_m",
        "roll_deg",
        "pitch_deg",
        "yaw_deg",
        "mode_count",
        "focus_indices",
        "worst_correlation_db",
        "elapsed_s",
    ]

    workers = int(DATASET_CONFIG.get("num_workers", 1))
    chunksize = int(DATASET_CONFIG.get("chunksize", 1))
    written = 0

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        print(f"tasks: {len(tasks):,}")
        print(f"workers: {workers}")
        print(f"rotation enabled: {bool(DATASET_CONFIG.get('rotation_enabled', True))}")
        progress_bar = tqdm(total=len(tasks), unit="row", dynamic_ncols=True)

        if workers <= 1:
            try:
                for task in tasks:
                    row = build_row(task)
                    writer.writerow(row)
                    written += 1
                    progress_bar.set_postfix(written=written)
                    progress_bar.update(1)
            finally:
                progress_bar.close()
        else:
            pool = Pool(processes=workers, initializer=init_worker)
            try:
                for row in pool.imap(build_row, tasks, chunksize=chunksize):
                    writer.writerow(row)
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
