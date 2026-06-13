import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch

import baseline
import train
import validation


BASE_DIR = Path(__file__).resolve().parent
TRAIN_CONFIG = baseline.CONFIG["train"]

# Change these values, then run:
#   python .\3d\compare.py
INPUT_X_M = 0.13
INPUT_Y_M = 0.11
INPUT_Z_M = 1.5

INPUT_ROLL_DEG = 0.0
INPUT_PITCH_DEG = 0.0
INPUT_YAW_DEG = 0.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare AI model prediction with baseline result for one Rx xyz position."
    )
    parser.add_argument("--x", type=float, default=INPUT_X_M, help="Rx center x [m].")
    parser.add_argument("--y", type=float, default=INPUT_Y_M, help="Rx center y [m].")
    parser.add_argument("--z", type=float, default=INPUT_Z_M, help="Rx center z [m].")
    parser.add_argument("--roll", type=float, default=INPUT_ROLL_DEG, help="Rx roll [deg]. Used only by 6D models.")
    parser.add_argument("--pitch", type=float, default=INPUT_PITCH_DEG, help="Rx pitch [deg]. Used only by 6D models.")
    parser.add_argument("--yaw", type=float, default=INPUT_YAW_DEG, help="Rx yaw [deg]. Used only by 6D models.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="AI probability threshold. Defaults to checkpoint/config peak_threshold.",
    )
    parser.add_argument(
        "--verbose-baseline",
        action="store_true",
        help="Print every baseline mode-search step.",
    )
    parser.add_argument(
        "--print-grid",
        action="store_true",
        help="Print the full AI probability grid.",
    )
    parser.add_argument(
        "--details",
        action="store_true",
        help="Print threshold, checkpoint, match result, and baseline timing.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="How many highest-probability AI grid points to print.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Do not open the matplotlib comparison window.",
    )
    return parser.parse_args()


def pose_from_args(args):
    return baseline.Pose6D(
        x_m=float(args.x),
        y_m=float(args.y),
        z_m=float(args.z),
        roll_deg=float(args.roll),
        pitch_deg=float(args.pitch),
        yaw_deg=float(args.yaw),
    )


def feature_vector_from_pose(pose, feature_columns):
    values = {
        "rx_x_m": pose.x_m,
        "rx_y_m": pose.y_m,
        "rx_z_m": pose.z_m,
        "roll_deg": pose.roll_deg,
        "pitch_deg": pose.pitch_deg,
        "yaw_deg": pose.yaw_deg,
    }
    return np.asarray([values[name] for name in feature_columns], dtype=np.float32)


def predict_ai_indices(pose, threshold):
    model, checkpoint, feature_columns, checkpoint_path, checkpoint_train_config = validation.load_model()

    if threshold is None:
        threshold = float(
            checkpoint_train_config.get("peak_threshold", TRAIN_CONFIG["peak_threshold"])
        )

    x = feature_vector_from_pose(pose, feature_columns)
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    normalized = (x - mean) / std

    grid_n = int(checkpoint.get("rx_grid_n", baseline.CONFIG["rx_grid_n"]))

    with torch.no_grad():
        xb = torch.tensor(normalized, dtype=torch.float32).view(1, -1)
        probs = torch.sigmoid(model(xb)[0]).cpu().numpy()

    pred_indices = train.pick_pred_indices(
        probs,
        threshold=threshold,
        grid_n=grid_n,
    )

    return {
        "indices": sorted(int(v) for v in pred_indices),
        "probs": probs,
        "grid_n": grid_n,
        "threshold": threshold,
        "feature_columns": feature_columns,
        "checkpoint_path": checkpoint_path,
        "selection": checkpoint_train_config.get(
            "peak_selection", TRAIN_CONFIG.get("peak_selection", "threshold")
        ),
    }


def format_indices(indices):
    if not indices:
        return "(none)"
    return ";".join(str(int(index)) for index in indices)


def rc_string(index, grid_n):
    row = int(index) // int(grid_n)
    col = int(index) % int(grid_n)
    return f"({row}, {col})"


def print_probability_grid(probs, grid_n):
    grid = probs.reshape(grid_n, grid_n)
    print("\nAI probability grid:")
    for row in range(grid_n):
        print("  " + " ".join(f"{grid[row, col]:5.2f}" for col in range(grid_n)))


def print_top_k(probs, grid_n, top_k):
    top_k = max(0, min(int(top_k), len(probs)))
    if top_k == 0:
        return

    order = np.argsort(probs)[::-1][:top_k]
    print(f"\nAI top-{top_k} probabilities:")
    print("  index | grid rc | prob")
    print("  " + "-" * 24)
    for index in order:
        print(f"  {int(index):5d} | {rc_string(index, grid_n):7s} | {float(probs[index]):.4f}")


def compare_sets(baseline_indices, ai_indices, grid_n):
    baseline_set = set(baseline_indices)
    ai_set = set(ai_indices)
    exact = sorted(baseline_set) == sorted(ai_set)
    missed = sorted(baseline_set - ai_set)
    extra = sorted(ai_set - baseline_set)

    tolerant = train.indices_match(
        ai_indices,
        baseline_indices,
        tolerance=int(TRAIN_CONFIG["peak_tolerance_grid"]),
        grid_n=grid_n,
    )

    return exact, tolerant, missed, extra


def selection_grid(indices, grid_n):
    grid = np.zeros((grid_n, grid_n), dtype=float)
    for index in indices:
        row = int(index) // int(grid_n)
        col = int(index) % int(grid_n)
        if 0 <= row < grid_n and 0 <= col < grid_n:
            grid[row, col] = 1.0
    return grid


def draw_grid(ax, indices, grid_n, title, color):
    grid = selection_grid(indices, grid_n)
    cmap = ListedColormap(["#f4f4f4", color])
    ax.imshow(grid, origin="upper", vmin=0, vmax=1, cmap=cmap, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(range(grid_n))
    ax.set_yticks(range(grid_n))
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_xticks(np.arange(-0.5, grid_n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid_n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    selected = set(int(v) for v in indices)
    for row in range(grid_n):
        for col in range(grid_n):
            index = row * grid_n + col
            is_selected = index in selected
            ax.text(
                col,
                row,
                str(index),
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold" if is_selected else "normal",
                color="white" if is_selected else "#777777",
            )


def show_focus_plot(ai_indices, baseline_indices, grid_n, pose):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), constrained_layout=True)
    draw_grid(axes[0], ai_indices, grid_n, f"AI output ({len(ai_indices)})", "#f97316")
    draw_grid(
        axes[1],
        baseline_indices,
        grid_n,
        f"Baseline result ({len(baseline_indices)})",
        "#2563eb",
    )
    fig.suptitle(f"x={pose.x_m:.3f} m, y={pose.y_m:.3f} m, z={pose.z_m:.3f} m")
    plt.show()
    plt.close(fig)


def main():
    args = parse_args()
    pose = pose_from_args(args)

    baseline_result = baseline.find_communication_modes(
        pose,
        baseline.CONFIG,
        verbose=bool(args.verbose_baseline),
    )
    ai_result = predict_ai_indices(pose, args.threshold)

    baseline_indices = sorted(int(v) for v in baseline_result["focus_indices"])
    ai_indices = sorted(int(v) for v in ai_result["indices"])
    grid_n = int(ai_result["grid_n"])

    exact, tolerant, missed, extra = compare_sets(baseline_indices, ai_indices, grid_n)

    print(f"input xyz [m]   : x={pose.x_m:.6f}, y={pose.y_m:.6f}, z={pose.z_m:.6f}")
    print(
        "AI output       : "
        f"mode_count={len(ai_indices)}, "
        f"indices={format_indices(ai_indices)}, "
        f"rc={baseline.indices_to_grid_rc(ai_indices, baseline.CONFIG)}"
    )
    print(
        "baseline result : "
        f"mode_count={baseline_result['mode_count']}, "
        f"indices={format_indices(baseline_indices)}, "
        f"rc={baseline.indices_to_grid_rc(baseline_indices, baseline.CONFIG)}"
    )

    if not args.no_plot:
        show_focus_plot(
            ai_indices=ai_indices,
            baseline_indices=baseline_indices,
            grid_n=grid_n,
            pose=pose,
        )

    if args.details:
        print()
        print(f"exact match      : {exact}")
        print(f"tolerant match   : {tolerant}  (tolerance={TRAIN_CONFIG['peak_tolerance_grid']} grid)")
        print(f"missed baseline  : {format_indices(missed)}")
        print(f"extra AI         : {format_indices(extra)}")
        print(f"AI threshold     : {ai_result['threshold']}")
        print(f"AI checkpoint    : {ai_result['checkpoint_path']}")
        print(f"baseline corr    : {baseline_result['worst_correlation_db']:.2f} dB")
        print(f"baseline elapsed : {baseline_result['elapsed_s']:.2f} s")

    print_top_k(ai_result["probs"], grid_n, args.top_k)
    if args.print_grid:
        print_probability_grid(ai_result["probs"], grid_n)


if __name__ == "__main__":
    main()
