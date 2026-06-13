import csv
import random
import signal
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

import baseline


BASE_DIR = Path(__file__).resolve().parent
DATASET_CONFIG = baseline.CONFIG["dataset"]
VALIDATION_DATASET_CONFIG = baseline.CONFIG["validation_dataset"]


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def range_bounds(name):
    spec = DATASET_CONFIG[name]
    return float(spec["min"]), float(spec["max"])


def make_random_tasks():
    rng = random.Random(int(VALIDATION_DATASET_CONFIG.get("seed", 42)))
    n_samples = int(VALIDATION_DATASET_CONFIG["num_samples"])
    decimals = int(VALIDATION_DATASET_CONFIG.get("decimals", 3))

    x_min, x_max = range_bounds("x_m")
    y_min, y_max = range_bounds("y_m")
    z_min, z_max = range_bounds("z_m")

    tasks = []
    for _ in range(n_samples):
        tasks.append(
            (
                round(rng.uniform(x_min, x_max), decimals),
                round(rng.uniform(y_min, y_max), decimals),
                round(rng.uniform(z_min, z_max), decimals),
            )
        )
    return tasks


def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def build_row(task):
    x_m, y_m, z_m = task
    pose = baseline.Pose6D(
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        roll_deg=0.0,
        pitch_deg=0.0,
        yaw_deg=0.0,
    )
    result = baseline.find_communication_modes(pose, baseline.CONFIG, verbose=False)

    return {
        "rx_x_m": x_m,
        "rx_y_m": y_m,
        "rx_z_m": z_m,
        "mode_count": result["mode_count"],
        "focus_indices": baseline.format_indices(result["focus_indices"]),
        "worst_correlation_db": f"{result['worst_correlation_db']:.6f}",
        "elapsed_s": f"{result['elapsed_s']:.6f}",
    }


def make_validation_dataset():
    output_path = resolve_path(VALIDATION_DATASET_CONFIG["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tasks = make_random_tasks()
    fieldnames = [
        "rx_x_m",
        "rx_y_m",
        "rx_z_m",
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
        print(f"output: {output_path}")
        print("sampling: uniform random within train dataset ranges")
        print(f"decimals: {VALIDATION_DATASET_CONFIG.get('decimals', 3)}")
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
                print("\nInterrupted. Terminating validation dataset workers...")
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
    make_validation_dataset()
