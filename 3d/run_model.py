import csv
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import baseline
import train


# ---------------------------------------------------------------------------
# User settings
# ---------------------------------------------------------------------------
REFERENCE_CSV = "eval_100.csv"
CHECKPOINT_PATH = "model.pt"

# Exact Greedy searching runtime uses only the first N CSV rows.
GREEDY_EVAL_N = 5

# True: AI prediction followed by greedy candidate searching.
# False: AI prediction and direct top-K selection only.
USE_AI_GREEDY_SEARCH = True
# ---------------------------------------------------------------------------


BASE_DIR = Path(__file__).resolve().parent
FEATURE_COLUMNS = ("rx_x_m", "rx_y_m", "rx_z_m")


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def load_reference_csv(path_value):
    path = resolve_path(path_value)
    if not path.exists():
        raise FileNotFoundError(f"Reference CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Reference CSV has no data rows: {path}")

    if "sample_id" in rows[0]:
        rows.sort(key=lambda row: int(row["sample_id"]))
    required_columns = {
        *FEATURE_COLUMNS,
        "optimal_sum_rate_bps_hz",
        "rx_grid_n",
        "snr_db",
        "min_sinr_linear",
    }
    missing = sorted(required_columns - set(rows[0]))
    if missing:
        raise ValueError(f"Reference CSV is missing columns: {', '.join(missing)}")

    expected_grid_n = int(baseline.CONFIG["rx_grid_n"])
    expected_snr_db = float(baseline.CONFIG["sum_rate_baseline"]["snr_db"])
    expected_min_sinr = float(
        baseline.CONFIG["sum_rate_baseline"]["min_sinr_linear"]
    )
    for row in rows:
        if int(row["rx_grid_n"]) != expected_grid_n:
            raise ValueError("Reference CSV rx_grid_n does not match config.yaml.")
        if not math.isclose(
            float(row["snr_db"]),
            expected_snr_db,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("Reference CSV snr_db does not match config.yaml.")
        if not math.isclose(
            float(row["min_sinr_linear"]),
            expected_min_sinr,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                "Reference CSV min_sinr_linear does not match config.yaml."
            )

    features = np.asarray(
        [[float(row[column]) for column in FEATURE_COLUMNS] for row in rows],
        dtype=np.float32,
    )
    optimal_sum_rates = np.asarray(
        [float(row["optimal_sum_rate_bps_hz"]) for row in rows],
        dtype=np.float64,
    )
    return features, optimal_sum_rates


def load_model(path_value, device):
    path = resolve_path(path_value)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    train_config = checkpoint["train_config"]
    model = train.Focus3DTopKNet(
        output_size=int(checkpoint["output_size"]),
        input_size=len(checkpoint["feature_columns"]),
        hidden_size=int(train_config["hidden_size"]),
        hidden_layers=int(train_config["hidden_layers"]),
        dropout=float(train_config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, model


def make_inference_args(checkpoint):
    train_config = checkpoint["train_config"]
    current_config = baseline.CONFIG["train_unsupervized"]
    return SimpleNamespace(
        count_min=int(train_config["count_min"]),
        count_max=int(train_config["count_max"]),
        ai_greedy_enabled=bool(USE_AI_GREEDY_SEARCH),
        ai_greedy_count_radius=int(current_config["ai_greedy_count_radius"]),
        ai_greedy_swap_width=int(current_config["ai_greedy_swap_width"]),
    )


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def predict_with_ai(model, features, mean, std, args, device):
    normalized = ((features - mean) / std).astype(np.float32)
    all_mode_logits = []
    all_counts = []
    elapsed = 0.0

    with torch.no_grad():
        warmup = torch.tensor(
            normalized[:1],
            dtype=torch.float32,
            device=device,
        )
        model(warmup)
        synchronize(device)

        for row in normalized:
            xb = torch.tensor(
                row[None, :],
                dtype=torch.float32,
                device=device,
            )
            started = time.perf_counter()
            mode_logits, count_logits = model(xb)
            synchronize(device)
            elapsed += time.perf_counter() - started

            count_slice = count_logits[
                :, int(args.count_min) - 1:int(args.count_max)
            ]
            count = int(count_slice.argmax(dim=1).item()) + int(args.count_min)
            all_mode_logits.append(mode_logits.cpu().numpy()[0])
            all_counts.append(count)

    return (
        np.asarray(all_mode_logits, dtype=np.float32),
        np.asarray(all_counts, dtype=np.int32),
        elapsed,
    )


def run_greedy_search(mode_logits, counts, correlations, args):
    selected = []
    started = time.perf_counter()
    for row_logits, count, correlation in zip(
        mode_logits,
        counts,
        correlations,
    ):
        if args.ai_greedy_enabled:
            indices, _ = train.refine_indices_with_greedy_search(
                row_logits,
                count,
                correlation,
                args,
            )
        else:
            indices = train.direct_topk_indices(row_logits, count)
        selected.append(indices)
    return selected, time.perf_counter() - started


def calculate_sum_rates(correlations, selected):
    return np.asarray(
        [
            train.link_metrics_for_indices(correlation, indices)[0]
            for correlation, indices in zip(correlations, selected)
        ],
        dtype=np.float64,
    )


def calculate_correlations_without_cache(features):
    started = time.perf_counter()
    correlations = np.asarray(
        [
            train.correlation_matrix(train.pose_from_feature(feature))
            for feature in features
        ],
        dtype=np.float32,
    )
    return correlations, time.perf_counter() - started


def measure_exact_greedy_runtime(features):
    row_count = min(int(GREEDY_EVAL_N), len(features))
    if row_count < 1:
        raise ValueError("GREEDY_EVAL_N must be >= 1.")
    elapsed = []
    for feature in features[:row_count]:
        started = time.perf_counter()
        baseline.find_sum_rate_modes(
            train.pose_from_feature(feature),
            baseline.CONFIG,
            verbose=False,
        )
        elapsed.append(time.perf_counter() - started)
    return float(np.mean(elapsed)), row_count


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features, optimal_sum_rates = load_reference_csv(REFERENCE_CSV)
    checkpoint, model = load_model(CHECKPOINT_PATH, device)
    args = make_inference_args(checkpoint)

    print("AI 평가 중...", flush=True)
    mode_logits, counts, ai_time = predict_with_ai(
        model,
        features,
        checkpoint["feature_mean"],
        checkpoint["feature_std"],
        args,
        device,
    )

    print("AI+Greedy searching 중...", flush=True)
    correlations, correlation_time = calculate_correlations_without_cache(
        features
    )

    selected, candidate_search_time = run_greedy_search(
        mode_logits,
        counts,
        correlations,
        args,
    )
    ai_greedy_sum_rates = calculate_sum_rates(correlations, selected)

    print("Greedy searching 중...", flush=True)
    exact_greedy_average_s, exact_greedy_rows = measure_exact_greedy_runtime(features)
    row_count = len(features)
    ai_average_ms = ai_time / row_count * 1000.0
    greedy_search_average_ms = (
        correlation_time + candidate_search_time
    ) / row_count * 1000.0
    ai_greedy_average_ms = ai_average_ms + greedy_search_average_ms

    print(
        f"[AI+Greedy searching] : average Sum-rate: "
        f"{ai_greedy_sum_rates.mean():.2f} b/s/Hz"
    )
    print(
        f"   [Greedy searching] : average Sum-rate: "
        f"{optimal_sum_rates.mean():.2f} b/s/Hz"
    )
    print()
    print(
        f"Greedy searching 평균 수행시간 ({exact_greedy_rows}개): "
        f"{exact_greedy_average_s:.3f} s"
    )
    print()
    print(
        f"AI+Greedy searching 평균 수행시간 ({row_count}개 평균): "
        f"{ai_greedy_average_ms:.3f} ms"
    )
    print(f"    AI model 추론: {ai_average_ms:.3f} ms")
    print(f"    Greedy searching: {greedy_search_average_ms:.3f} ms")


if __name__ == "__main__":
    main()
