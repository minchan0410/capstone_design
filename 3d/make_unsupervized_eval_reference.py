import csv
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

import baseline


BASE_DIR = Path(__file__).resolve().parent
FIELDNAMES = [
    "sample_id",
    "rx_x_m",
    "rx_y_m",
    "rx_z_m",
    "optimal_mode_count",
    "optimal_focus_indices",
    "optimal_sum_rate_bps_hz",
    "worst_correlation_db",
    "elapsed_s",
    "combinations_checked",
    "rx_grid_n",
    "snr_db",
    "min_sinr_linear",
]
REQUIRED_CONFIG_KEYS = (
    "output_path",
    "num_samples",
    "seed",
    "workers",
    "rebuild",
)


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def axis_bounds(name):
    spec = baseline.CONFIG["dataset"][name]
    return float(spec["min"]), float(spec.get("max", spec["min"]))


def load_generation_config():
    config = baseline.CONFIG.get("make_unsupervized_eval_reference")
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a make_unsupervized_eval_reference section.")
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(
            "Missing make_unsupervized_eval_reference config keys: "
            + ", ".join(missing)
        )
    if int(config["num_samples"]) < 1:
        raise ValueError("make_unsupervized_eval_reference.num_samples must be >= 1.")
    if int(config["workers"]) < 1:
        raise ValueError("make_unsupervized_eval_reference.workers must be >= 1.")
    return config


def make_tasks(num_samples, seed):
    rng = np.random.default_rng(int(seed))
    x_min, x_max = axis_bounds("x_m")
    y_min, y_max = axis_bounds("y_m")
    z_min, z_max = axis_bounds("z_m")
    unit_features = rng.random((int(num_samples), 3))
    mins = np.asarray([x_min, y_min, z_min], dtype=np.float64)
    spans = np.asarray([x_max - x_min, y_max - y_min, z_max - z_min], dtype=np.float64)
    features = mins + unit_features * spans
    return [
        (sample_id, float(feature[0]), float(feature[1]), float(feature[2]))
        for sample_id, feature in enumerate(features)
    ]


def solve_task(task):
    sample_id, x_m, y_m, z_m = task
    pose = baseline.Pose6D(
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        roll_deg=0.0,
        pitch_deg=0.0,
        yaw_deg=0.0,
    )
    started = time.time()
    result = baseline.find_sum_rate_modes(pose, baseline.CONFIG, verbose=False)
    return {
        "sample_id": sample_id,
        "rx_x_m": f"{x_m:.17g}",
        "rx_y_m": f"{y_m:.17g}",
        "rx_z_m": f"{z_m:.17g}",
        "optimal_mode_count": result["mode_count"],
        "optimal_focus_indices": baseline.format_indices(result["focus_indices"]),
        "optimal_sum_rate_bps_hz": f"{result['sum_rate_bps_hz']:.9f}",
        "worst_correlation_db": f"{result['worst_correlation_db']:.9f}",
        "elapsed_s": f"{time.time() - started:.6f}",
        "combinations_checked": result["total_combinations_checked"],
        "rx_grid_n": int(baseline.CONFIG["rx_grid_n"]),
        "snr_db": float(baseline.CONFIG["sum_rate_baseline"]["snr_db"]),
        "min_sinr_linear": float(baseline.CONFIG["sum_rate_baseline"]["min_sinr_linear"]),
    }


def load_completed(path):
    if not path.exists():
        return set()
    with path.open("r", newline="", encoding="utf-8") as f:
        return {int(row["sample_id"]) for row in csv.DictReader(f)}


def sort_output(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda row: int(row["sample_id"]))

    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def main():
    config = load_generation_config()
    output_path = resolve_path(config["output_path"])
    num_samples = int(config["num_samples"])
    seed = int(config["seed"])
    workers = max(1, int(config["workers"]))
    rebuild = bool(config["rebuild"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if rebuild and output_path.exists():
        output_path.unlink()

    tasks = make_tasks(num_samples, seed)
    completed = load_completed(output_path)
    pending = [task for task in tasks if task[0] not in completed]
    write_header = not output_path.exists() or output_path.stat().st_size == 0

    print(f"output: {output_path}")
    print(f"samples: {num_samples}")
    print(f"completed: {len(completed)}")
    print(f"pending: {len(pending)}")
    print(f"workers: {workers}")

    if not pending:
        sort_output(output_path)
        print("reference dataset is already complete")
        return

    context = mp.get_context("spawn")
    with output_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
            f.flush()

        with context.Pool(processes=workers) as pool:
            for row in tqdm(
                pool.imap_unordered(solve_task, pending),
                total=len(pending),
                desc="exact greedy searching evaluation",
                unit="row",
            ):
                writer.writerow(row)
                f.flush()

    sort_output(output_path)
    print(f"saved: {output_path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
