import csv
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

import baseline
import train


# ---------------------------------------------------------------------------
# User settings
# ---------------------------------------------------------------------------
REFERENCE_CSV = "eval.csv"
CHECKPOINT_PATH = "model2.pt"
SUM_RATE_PLOT_PATH = "sum_rate_distribution.png"
SUM_RATE_HISTOGRAM_BINS = 45
SUM_RATE_KDE_POINTS = 500
SUM_RATE_KDE_BANDWIDTH = 0.45
MATCH_EXAMPLE_DIR = "matching_focus_examples"
MATCH_EXAMPLE_COUNT = 5
USE_AI_GREEDY_SEARCH = True
# ---------------------------------------------------------------------------


BASE_DIR = Path(__file__).resolve().parent
FEATURE_COLUMNS = ("rx_x_m", "rx_y_m", "rx_z_m")


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def parse_indices(value):
    return tuple(
        sorted(
            int(part)
            for part in str(value).split(";")
            if part.strip()
        )
    )


def load_reference_csv(path_value):
    path = resolve_path(path_value)
    if not path.exists():
        raise FileNotFoundError(f"Reference CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Reference CSV has no data rows: {path}")

    if "sample_id" in rows[0]:
        rows.sort(key=lambda row: int(row["sample_id"]))

    required_columns = {
        *FEATURE_COLUMNS,
        "optimal_focus_indices",
        "optimal_sum_rate_bps_hz",
        "rx_grid_n",
        "snr_db",
        "min_sinr_linear",
    }
    missing = sorted(required_columns - set(rows[0]))
    if missing:
        raise ValueError(
            f"Reference CSV is missing columns: {', '.join(missing)}"
        )

    expected_grid_n = int(baseline.CONFIG["rx_grid_n"])
    expected_snr_db = float(
        baseline.CONFIG["sum_rate_baseline"]["snr_db"]
    )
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
        [
            [float(row[column]) for column in FEATURE_COLUMNS]
            for row in rows
        ],
        dtype=np.float32,
    )
    greedy_indices = [
        parse_indices(row["optimal_focus_indices"])
        for row in rows
    ]
    greedy_sum_rates = np.asarray(
        [float(row["optimal_sum_rate_bps_hz"]) for row in rows],
        dtype=np.float64,
    )
    greedy_times = np.asarray(
        [
            float(row["elapsed_s"])
            if row.get("elapsed_s", "").strip()
            else np.nan
            for row in rows
        ],
        dtype=np.float64,
    )
    return features, greedy_indices, greedy_sum_rates, greedy_times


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
    current_config = baseline.CONFIG["train"]
    return SimpleNamespace(
        count_min=int(train_config["count_min"]),
        count_max=int(train_config["count_max"]),
        ai_greedy_enabled=bool(USE_AI_GREEDY_SEARCH),
        ai_greedy_count_radius=int(
            current_config["ai_greedy_count_radius"]
        ),
        ai_greedy_swap_width=int(
            current_config["ai_greedy_swap_width"]
        ),
    )


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_ai_greedy_one_by_one(
    model,
    features,
    mean,
    std,
    greedy_indices,
    args,
    device,
):
    min_sinr_floor = float(
        baseline.CONFIG["sum_rate_baseline"]["min_sinr_linear"]
    )
    selected_indices = []
    selected_sum_rates = []
    optimum_in_candidates = []
    exact_matches = []
    ai_times = []
    greedy_times = []

    normalized_warmup = ((features[:1] - mean) / std).astype(np.float32)
    with torch.no_grad():
        warmup = torch.tensor(
            normalized_warmup,
            dtype=torch.float32,
            device=device,
        )
        model(warmup)
        synchronize(device)

    rows = zip(features, greedy_indices)
    for feature, optimal_indices in tqdm(
        rows,
        total=len(features),
        desc="AI+Greedy searching",
        unit="sample",
    ):
        ai_started = time.perf_counter()
        normalized = ((feature - mean) / std).astype(np.float32)
        xb = torch.tensor(
            normalized[None, :],
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            mode_logits, count_logits = model(xb)
            synchronize(device)
        count_slice = count_logits[
            :, int(args.count_min) - 1:int(args.count_max)
        ]
        count = (
            int(count_slice.argmax(dim=1).item())
            + int(args.count_min)
        )
        row_logits = mode_logits.cpu().numpy()[0]
        ai_times.append(time.perf_counter() - ai_started)

        greedy_started = time.perf_counter()
        correlation = train.correlation_matrix(
            train.pose_from_feature(feature)
        )
        if args.ai_greedy_enabled:
            candidates = train.ai_greedy_candidate_indices(
                row_logits,
                count,
                args,
            )
        else:
            candidates = [
                train.direct_topk_indices(row_logits, count)
            ]

        candidate_set = set(candidates)
        optimum_in_candidates.append(optimal_indices in candidate_set)

        best_indices = None
        best_sum_rate = -math.inf
        for indices in candidates:
            sum_rate, min_sinr, _ = train.link_metrics_for_indices(
                correlation,
                indices,
            )
            if min_sinr >= min_sinr_floor and sum_rate > best_sum_rate:
                best_indices = indices
                best_sum_rate = sum_rate

        if best_indices is None:
            for indices in candidates:
                sum_rate, _, _ = train.link_metrics_for_indices(
                    correlation,
                    indices,
                )
                if sum_rate > best_sum_rate:
                    best_indices = indices
                    best_sum_rate = sum_rate

        selected_indices.append(best_indices)
        selected_sum_rates.append(best_sum_rate)
        exact_matches.append(best_indices == optimal_indices)
        greedy_times.append(time.perf_counter() - greedy_started)

    return {
        "indices": selected_indices,
        "sum_rates": np.asarray(selected_sum_rates, dtype=np.float64),
        "optimum_in_candidates_rate": float(np.mean(optimum_in_candidates)),
        "exact_match_rate": float(np.mean(exact_matches)),
        "ai_times": np.asarray(ai_times, dtype=np.float64),
        "greedy_times": np.asarray(greedy_times, dtype=np.float64),
    }


def fill_missing_greedy_times(features, greedy_times):
    completed = np.asarray(greedy_times, dtype=np.float64).copy()
    missing = np.flatnonzero(
        ~np.isfinite(completed) | (completed <= 0.0)
    )
    if not missing.size:
        return completed, "CSV"

    print(
        f"Greedy 수행시간 누락 {len(missing)}개 직접 측정 중...",
        flush=True,
    )
    for position, row_index in enumerate(missing, start=1):
        print(
            f"Greedy searching 중... ({position}/{len(missing)})",
            flush=True,
        )
        started = time.perf_counter()
        baseline.find_sum_rate_modes(
            train.pose_from_feature(features[row_index]),
            baseline.CONFIG,
            verbose=False,
        )
        completed[row_index] = time.perf_counter() - started
    return completed, "CSV + direct measurement"


def draw_sum_rate_distribution(ai_sum_rates, greedy_sum_rates):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    minimum = min(float(ai_sum_rates.min()), float(greedy_sum_rates.min()))
    maximum = max(float(ai_sum_rates.max()), float(greedy_sum_rates.max()))
    bins = np.linspace(
        minimum,
        maximum,
        int(SUM_RATE_HISTOGRAM_BINS) + 1,
    )
    bin_width = bins[1] - bins[0]
    curve_x = np.linspace(
        minimum - bin_width,
        maximum + bin_width,
        int(SUM_RATE_KDE_POINTS),
    )

    def smooth_count_curve(values):
        bandwidth = max(float(SUM_RATE_KDE_BANDWIDTH), 1.0e-6)
        distances = (curve_x[:, None] - values[None, :]) / bandwidth
        density = np.exp(-0.5 * distances**2).sum(axis=1)
        density /= bandwidth * np.sqrt(2.0 * np.pi)
        return density * bin_width

    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.hist(
        greedy_sum_rates,
        bins=bins,
        alpha=0.60,
        color="#4E79D9",
        edgecolor="white",
        label="Greedy searching",
    )
    axis.hist(
        ai_sum_rates,
        bins=bins,
        alpha=0.60,
        color="#EF8B45",
        edgecolor="white",
        label="AI+Greedy searching",
    )
    axis.plot(
        curve_x,
        smooth_count_curve(greedy_sum_rates),
        color="#244A9B",
        linewidth=2.5,
        label="Greedy smooth curve",
    )
    axis.plot(
        curve_x,
        smooth_count_curve(ai_sum_rates),
        color="#A84E16",
        linewidth=2.5,
        label="AI+Greedy smooth curve",
    )
    axis.axvline(
        greedy_sum_rates.mean(),
        color="#244A9B",
        linestyle="--",
        linewidth=1.5,
        label=f"Greedy mean: {greedy_sum_rates.mean():.2f}",
    )
    axis.axvline(
        ai_sum_rates.mean(),
        color="#A84E16",
        linestyle="--",
        linewidth=1.5,
        label=f"AI+Greedy mean: {ai_sum_rates.mean():.2f}",
    )
    axis.set_xlabel("Sum-rate (b/s/Hz)")
    axis.set_ylabel("Count")
    axis.set_title("Sum-rate distribution")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()

    output_path = resolve_path(SUM_RATE_PLOT_PATH)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def draw_matching_focus_examples(
    features,
    greedy_indices,
    ai_indices,
    greedy_sum_rates,
    ai_sum_rates,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    output_dir = resolve_path(MATCH_EXAMPLE_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_path in output_dir.glob("match_*.png"):
        old_path.unlink()

    matching_rows = [
        index
        for index, (greedy, ai) in enumerate(
            zip(greedy_indices, ai_indices)
        )
        if greedy == ai
    ][:int(MATCH_EXAMPLE_COUNT)]

    grid_n = int(baseline.CONFIG["rx_grid_n"])
    greedy_cmap = ListedColormap(["#EEF2F8", "#2F67C7"])
    ai_greedy_cmap = ListedColormap(["#FFF1E6", "#EF8B45"])
    saved_paths = []
    for example_number, row_index in enumerate(matching_rows, start=1):
        figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
        for axis, label, indices, sum_rate, cmap in (
            (
                axes[0],
                "Greedy searching",
                greedy_indices[row_index],
                greedy_sum_rates[row_index],
                greedy_cmap,
            ),
            (
                axes[1],
                "AI+Greedy searching",
                ai_indices[row_index],
                ai_sum_rates[row_index],
                ai_greedy_cmap,
            ),
        ):
            grid = np.zeros(grid_n * grid_n, dtype=np.int8)
            grid[list(indices)] = 1
            grid = grid.reshape(grid_n, grid_n)
            axis.imshow(
                grid,
                origin="upper",
                vmin=0,
                vmax=1,
                cmap=cmap,
                interpolation="nearest",
            )
            for row in range(grid_n):
                for column in range(grid_n):
                    mode_index = row * grid_n + column
                    axis.text(
                        column,
                        row,
                        str(mode_index),
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white" if grid[row, column] else "#5F6878",
                    )
            axis.set_title(
                f"{label}\nSum-rate={sum_rate:.2f} b/s/Hz"
            )
            axis.set_xticks(range(grid_n))
            axis.set_yticks(range(grid_n))
            axis.set_xlabel("column")
            axis.set_ylabel("row")

        feature = features[row_index]
        figure.suptitle(
            f"Exact match #{example_number} | "
            f"Rx=({feature[0]:.3f}, {feature[1]:.3f}, {feature[2]:.3f})"
        )
        figure.tight_layout()
        output_path = output_dir / f"match_{example_number:02d}.png"
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        saved_paths.append(output_path)

    return output_dir, saved_paths


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (
        features,
        greedy_indices,
        greedy_sum_rates,
        greedy_times,
    ) = load_reference_csv(REFERENCE_CSV)
    checkpoint, model = load_model(CHECKPOINT_PATH, device)
    args = make_inference_args(checkpoint)
    row_count = len(features)

    print("AI+Greedy searching 중...", flush=True)
    evaluation = evaluate_ai_greedy_one_by_one(
        model,
        features,
        checkpoint["feature_mean"],
        checkpoint["feature_std"],
        greedy_indices,
        args,
        device,
    )
    greedy_times, greedy_time_source = fill_missing_greedy_times(
        features,
        greedy_times,
    )

    ai_average_ms = evaluation["ai_times"].mean() * 1000.0
    greedy_search_average_ms = (
        evaluation["greedy_times"].mean() * 1000.0
    )
    ai_greedy_average_ms = (
        evaluation["ai_times"] + evaluation["greedy_times"]
    ).mean() * 1000.0
    performance_ratios = evaluation["sum_rates"] / np.maximum(
        greedy_sum_rates,
        baseline.EPS,
    )
    worst_count = max(1, int(math.ceil(row_count * 0.05)))
    worst_indices = np.argsort(performance_ratios)[:worst_count]
    worst_ai_sum_rates = evaluation["sum_rates"][worst_indices]
    worst_greedy_sum_rates = greedy_sum_rates[worst_indices]
    worst_ratios = performance_ratios[worst_indices]
    distribution_path = draw_sum_rate_distribution(
        evaluation["sum_rates"],
        greedy_sum_rates,
    )
    match_example_dir, match_example_paths = draw_matching_focus_examples(
        features,
        greedy_indices,
        evaluation["indices"],
        greedy_sum_rates,
        evaluation["sum_rates"],
    )

    print()
    print(
        f"[AI+Greedy searching] : average Sum-rate: "
        f"{evaluation['sum_rates'].mean():.2f} b/s/Hz"
    )
    print(
        f"   [Greedy searching] : average Sum-rate: "
        f"{greedy_sum_rates.mean():.2f} b/s/Hz"
    )
    print()
    print(
        f"Greedy searching 평균 수행시간 ({row_count}개 평균): "
        f"{greedy_times.mean():.3f} s ({greedy_time_source})"
    )
    print()
    print(
        f"AI+Greedy searching 평균 수행시간 ({row_count}개 평균): "
        f"{ai_greedy_average_ms:.3f} ms"
    )
    print(f"    AI model 추론: {ai_average_ms:.3f} ms")
    print(f"    Greedy searching: {greedy_search_average_ms:.3f} ms")
    print()
    print(
        "Greedy 최적 포커싱 조합이 AI 탐색 후보에 포함된 비율: "
        f"{evaluation['optimum_in_candidates_rate']:.2%}"
    )
    print(
        "AI+Greedy 최종 조합이 Greedy 최적 조합과 정확히 일치한 비율: "
        f"{evaluation['exact_match_rate']:.2%}"
    )
    print()
    print(f"최적 대비 성능이 낮은 하위 5% ({worst_count}개) 비교:")
    print(
        f"    AI+Greedy average Sum-rate: "
        f"{worst_ai_sum_rates.mean():.2f} b/s/Hz"
    )
    print(
        f"    Greedy average Sum-rate:    "
        f"{worst_greedy_sum_rates.mean():.2f} b/s/Hz"
    )
    print(
        f"    평균 최적 대비 성능:        "
        f"{worst_ratios.mean():.2%}"
    )
    print(
        f"    최악 샘플 최적 대비 성능:   "
        f"{worst_ratios.min():.2%}"
    )
    print()
    print(f"Sum-rate 분포 그래프: {distribution_path}")
    print(
        f"정확히 일치한 포커싱 예시: {match_example_dir} "
        f"({len(match_example_paths)}개)"
    )


if __name__ == "__main__":
    main()
