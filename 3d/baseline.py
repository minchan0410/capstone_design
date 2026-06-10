import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config(path=CONFIG_PATH):
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Central config shared by baseline.py, make_dataset.py, and train.py.
CONFIG = load_config()

EPS = 1.0e-12


@dataclass(frozen=True)
class Pose6D:
    x_m: float
    y_m: float
    z_m: float
    roll_deg: float
    pitch_deg: float
    yaw_deg: float


@dataclass(frozen=True)
class CombinationResult:
    mode_count: int
    indices: tuple
    worst_correlation: float
    worst_correlation_db: float
    combinations_checked: int
    exact: bool


def pose_from_mapping(values):
    return Pose6D(
        x_m=float(values["x_m"]),
        y_m=float(values["y_m"]),
        z_m=float(values["z_m"]),
        roll_deg=float(values["roll_deg"]),
        pitch_deg=float(values["pitch_deg"]),
        yaw_deg=float(values["yaw_deg"]),
    )


def pose_to_feature(pose):
    return np.array(
        [pose.x_m, pose.y_m, pose.z_m, pose.roll_deg, pose.pitch_deg, pose.yaw_deg],
        dtype=np.float32,
    )


def wavenumber(config=CONFIG):
    return 2.0 * np.pi * float(config["frequency_hz"]) / float(config["c0_mps"])


def db_to_linear(db_value):
    return 10.0 ** (float(db_value) / 20.0)


def linear_to_db(value):
    value = float(value)
    if value <= 0.0:
        return -math.inf
    return 20.0 * math.log10(max(value, EPS))


def rotation_matrix(roll_deg, pitch_deg, yaw_deg):
    roll = np.deg2rad(roll_deg)
    pitch = np.deg2rad(pitch_deg)
    yaw = np.deg2rad(yaw_deg)

    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def cell_center_axis(side_length, n_points):
    if n_points < 1:
        raise ValueError("grid count must be >= 1")
    step = float(side_length) / float(n_points)
    start = -0.5 * float(side_length) + 0.5 * step
    stop = 0.5 * float(side_length) - 0.5 * step
    return np.linspace(start, stop, n_points)


def square_antenna_grid(side_length, n_points, center=None, rotation=None):
    axis = cell_center_axis(side_length, n_points)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    local = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(n_points * n_points)])

    if center is None:
        center = np.zeros(3)
    if rotation is None:
        rotation = np.eye(3)

    points = local @ rotation.T + np.asarray(center, dtype=float).reshape(1, 3)
    cell_area = float(side_length) ** 2 / float(n_points * n_points)
    return points, cell_area, local


def tx_grid(config=CONFIG):
    return square_antenna_grid(
        side_length=float(config["tx_side_length_m"]),
        n_points=int(config["tx_grid_n"]),
    )


def rx_grid(pose, config=CONFIG):
    center = np.array([pose.x_m, pose.y_m, pose.z_m], dtype=float)
    rotation = rotation_matrix(pose.roll_deg, pose.pitch_deg, pose.yaw_deg)
    return square_antenna_grid(
        side_length=float(config["rx_side_length_m"]),
        n_points=int(config["rx_grid_n"]),
        center=center,
        rotation=rotation,
    )


def pairwise_distances(points_a, points_b):
    diff = points_a[:, None, :] - points_b[None, :, :]
    return np.linalg.norm(diff, axis=2)


def channel_matrix(tx_points, rx_points, k, tx_cell_area):
    distances = np.maximum(pairwise_distances(rx_points, tx_points), EPS)
    green = np.exp(-1j * k * distances) / (4.0 * np.pi * distances)
    return green * tx_cell_area


def focusing_currents(tx_points, focus_points, k, tx_area):
    distances = np.maximum(pairwise_distances(tx_points, focus_points), EPS)
    return np.exp(1j * k * distances) / math.sqrt(max(tx_area, EPS))


def received_fields_for_focus_points(tx_points, rx_points, focus_points, tx_cell_area, k, config=CONFIG):
    tx_area = float(config["tx_side_length_m"]) ** 2
    channel = channel_matrix(tx_points, rx_points, k, tx_cell_area)
    currents = focusing_currents(tx_points, focus_points, k, tx_area)
    return channel @ currents


def focus_correlation_matrix(pose, config=CONFIG):
    # Paper-inspired orthogonality check:
    # build one focusing current per candidate Rx point, propagate each current
    # to the Rx aperture with the scalar Green function, then measure the
    # normalized inner product between received aperture fields. The search
    # minimizes the worst-case magnitude of this cross-correlation.
    tx_points, tx_cell_area, _ = tx_grid(config)
    rx_points, rx_cell_area, rx_local_points = rx_grid(pose, config)
    k = wavenumber(config)

    fields = received_fields_for_focus_points(
        tx_points=tx_points,
        rx_points=rx_points,
        focus_points=rx_points,
        tx_cell_area=tx_cell_area,
        k=k,
        config=config,
    )

    energies = np.sum(np.abs(fields) ** 2, axis=0) * rx_cell_area
    normalized = fields / np.sqrt(np.maximum(energies, EPS)).reshape(1, -1)
    correlation = np.abs(normalized.conj().T @ normalized * rx_cell_area)
    correlation = np.clip(correlation, 0.0, 1.0)
    np.fill_diagonal(correlation, 0.0)
    return correlation, rx_points, rx_local_points


def grid_center_index(config=CONFIG):
    n = int(config["rx_grid_n"])
    return (n // 2) * n + (n // 2)


def combination_worst_correlation(correlation, indices):
    if len(indices) < 2:
        return 0.0
    sub = correlation[np.ix_(indices, indices)]
    upper = sub[np.triu_indices(len(indices), k=1)]
    return float(np.max(upper)) if upper.size else 0.0


def greedy_initial_combination(correlation, mode_count, center_index):
    if mode_count == 1:
        return (int(center_index),)

    n_candidates = correlation.shape[0]
    selected = [int(center_index)]
    while len(selected) < mode_count:
        scores = np.max(correlation[:, selected], axis=1)
        scores[selected] = np.inf
        next_index = int(np.argmin(scores))
        if not np.isfinite(scores[next_index]):
            break
        selected.append(next_index)

    if len(selected) != mode_count:
        return tuple(range(mode_count))
    return tuple(sorted(selected))


def best_pair(correlation):
    mask = np.triu(np.ones(correlation.shape, dtype=bool), k=1)
    values = np.where(mask, correlation, np.inf)
    flat_index = int(np.argmin(values))
    i, j = np.unravel_index(flat_index, correlation.shape)
    score = float(correlation[i, j])
    checked = correlation.shape[0] * (correlation.shape[0] - 1) // 2
    return (int(i), int(j)), score, checked


def best_combination_for_mode_count(correlation, mode_count, config=CONFIG):
    n_candidates = correlation.shape[0]
    if mode_count < 1:
        raise ValueError("mode_count must be >= 1")
    if mode_count > n_candidates:
        raise ValueError("mode_count exceeds candidate count")

    center_index = grid_center_index(config)
    if mode_count == 1:
        return CombinationResult(
            mode_count=1,
            indices=(center_index,),
            worst_correlation=0.0,
            worst_correlation_db=-math.inf,
            combinations_checked=1,
            exact=True,
        )

    if mode_count == 2:
        indices, score, checked = best_pair(correlation)
        return CombinationResult(
            mode_count=2,
            indices=indices,
            worst_correlation=score,
            worst_correlation_db=linear_to_db(score),
            combinations_checked=checked,
            exact=True,
        )

    initial = greedy_initial_combination(correlation, mode_count, center_index)
    best_indices = initial
    best_score = combination_worst_correlation(correlation, initial)
    combinations_checked = 0
    exact = True
    max_combinations = config.get("max_combinations_per_mode")

    class SearchLimitReached(Exception):
        pass

    def search(start, selected, current_worst):
        nonlocal best_indices, best_score, combinations_checked, exact

        remaining = mode_count - len(selected)
        if remaining == 0:
            combinations_checked += 1
            if current_worst < best_score:
                best_score = float(current_worst)
                best_indices = tuple(selected)
            if max_combinations is not None and combinations_checked >= int(max_combinations):
                exact = False
                raise SearchLimitReached
            return

        if n_candidates - start < remaining:
            return

        last_start = n_candidates - remaining
        for index in range(start, last_start + 1):
            if selected:
                pair_worst = float(np.max(correlation[index, selected]))
                next_worst = max(current_worst, pair_worst)
            else:
                next_worst = current_worst

            if next_worst >= best_score:
                continue

            selected.append(index)
            search(index + 1, selected, next_worst)
            selected.pop()

    try:
        search(0, [], 0.0)
    except SearchLimitReached:
        pass

    return CombinationResult(
        mode_count=mode_count,
        indices=tuple(int(v) for v in best_indices),
        worst_correlation=float(best_score),
        worst_correlation_db=linear_to_db(best_score),
        combinations_checked=int(combinations_checked),
        exact=exact,
    )


def index_to_grid_rc(index, config=CONFIG):
    n = int(config["rx_grid_n"])
    return int(index) // n, int(index) % n


def indices_to_grid_rc(indices, config=CONFIG):
    return [index_to_grid_rc(index, config) for index in indices]


def find_communication_modes(pose, config=CONFIG, verbose=False):
    threshold_db = float(config["orthogonality_db_threshold"])
    threshold_linear = db_to_linear(threshold_db)
    max_mode_search_enabled = bool(config.get("max_mode_search_enabled", True))
    max_mode_search = config.get("max_mode_search") if max_mode_search_enabled else None

    started = time.time()
    correlation, rx_points, rx_local_points = focus_correlation_matrix(pose, config)
    n_candidates = correlation.shape[0]
    if max_mode_search is None:
        max_mode_search = n_candidates
    max_mode_search = min(int(max_mode_search), n_candidates)

    accepted = None
    history = []

    for mode_count in range(1, max_mode_search + 1):
        result = best_combination_for_mode_count(correlation, mode_count, config)
        is_valid = result.worst_correlation <= threshold_linear + EPS
        history.append({"result": result, "valid": is_valid})

        if verbose:
            status = "OK" if is_valid else "STOP"
            exact = "exact" if result.exact else "limited"
            print(
                f"N={mode_count:02d} | worst={result.worst_correlation_db:8.2f} dB "
                f"| checked={result.combinations_checked:,} | {exact} | {status}"
            )

        if not is_valid:
            break
        accepted = result

    elapsed_s = time.time() - started
    if accepted is None:
        accepted = history[0]["result"]

    best_indices = tuple(int(v) for v in accepted.indices)
    return {
        "pose": pose,
        "mode_count": int(accepted.mode_count),
        "focus_indices": best_indices,
        "focus_grid_rc": indices_to_grid_rc(best_indices, config),
        "focus_points_m": rx_points[list(best_indices)],
        "focus_local_points_m": rx_local_points[list(best_indices)],
        "worst_correlation": float(accepted.worst_correlation),
        "worst_correlation_db": float(accepted.worst_correlation_db),
        "history": history,
        "elapsed_s": elapsed_s,
        "threshold_db": threshold_db,
        "max_mode_search_enabled": max_mode_search_enabled,
        "max_mode_search": int(max_mode_search),
    }


def format_indices(indices):
    return ";".join(str(int(index)) for index in indices)


def main():
    pose = pose_from_mapping(CONFIG["baseline_pose"])
    print("=" * 72)
    print("3D planar focusing baseline")
    print("=" * 72)
    print(f"Tx grid: {CONFIG['tx_grid_n']} x {CONFIG['tx_grid_n']}")
    print(f"Rx grid: {CONFIG['rx_grid_n']} x {CONFIG['rx_grid_n']}")
    print(f"threshold: {CONFIG['orthogonality_db_threshold']} dB")
    if CONFIG.get("max_mode_search_enabled", True):
        print(f"max mode search: {CONFIG['max_mode_search']}")
    else:
        print("max mode search: disabled")
    print(f"pose: {pose}")
    print()

    result = find_communication_modes(pose, CONFIG, verbose=True)

    print()
    print("=" * 72)
    print(f"max focusable communication modes: {result['mode_count']}")
    print(f"focus indices: {format_indices(result['focus_indices'])}")
    print(f"focus grid rc: {result['focus_grid_rc']}")
    print(f"worst cross-correlation: {result['worst_correlation_db']:.2f} dB")
    print("focus points [m]:")
    for index, point in zip(result["focus_indices"], result["focus_points_m"]):
        print(f"  {index:4d}: [{point[0]: .6f}, {point[1]: .6f}, {point[2]: .6f}]")
    print(f"elapsed: {result['elapsed_s']:.2f} s")


if __name__ == "__main__":
    main()
