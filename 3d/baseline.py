import itertools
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


def index_to_grid_rc(index, config=CONFIG):
    n = int(config["rx_grid_n"])
    return int(index) // n, int(index) % n


def indices_to_grid_rc(indices, config=CONFIG):
    return [index_to_grid_rc(index, config) for index in indices]


def format_indices(indices):
    return ";".join(str(int(index)) for index in indices)


def selection_grid(indices, config=CONFIG):
    n = int(config["rx_grid_n"])
    grid = np.zeros((n, n), dtype=float)
    for index in indices:
        row, col = index_to_grid_rc(index, config)
        if 0 <= row < n and 0 <= col < n:
            grid[row, col] = 1.0
    return grid


def draw_focus_grid(ax, indices, config=CONFIG, title="Baseline focus points"):
    from matplotlib.colors import ListedColormap

    n = int(config["rx_grid_n"])
    grid = selection_grid(indices, config)
    cmap = ListedColormap(["#f4f4f4", "#2563eb"])
    ax.imshow(grid, origin="upper", vmin=0, vmax=1, cmap=cmap, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    selected = set(int(index) for index in indices)
    for row in range(n):
        for col in range(n):
            index = row * n + col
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




@dataclass(frozen=True)
class SumRateResult:
    mode_count: int
    indices: tuple
    sum_rate_bps_hz: float
    per_mode_snr_linear: float
    per_mode_rates_bps_hz: tuple
    sinr_linear: tuple
    worst_correlation: float
    worst_correlation_db: float
    combinations_checked: int
    exact: bool


def sum_rate_config(config=CONFIG):
    cfg = config.get("sum_rate_baseline")
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must contain a sum_rate_baseline section.")

    required = (
        "snr_db",
        "min_sinr_linear",
        "exact_chunk_size",
    )
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing sum_rate_baseline config keys: {', '.join(missing)}")

    return cfg


def power_db_to_linear(db_value):
    return 10.0 ** (float(db_value) / 10.0)


def power_linear_to_db(value):
    value = float(value)
    if value <= 0.0:
        return -math.inf
    return 10.0 * math.log10(max(value, EPS))


def per_mode_snr(total_snr_linear, mode_count):
    return float(total_snr_linear) / max(int(mode_count), 1)


def combination_link_metrics(correlation, indices, total_snr_linear):
    indices = tuple(int(v) for v in indices)
    if not indices:
        return 0.0, tuple(), tuple()

    sub = correlation[np.ix_(indices, indices)]
    interference_power = np.square(sub).sum(axis=1)
    stream_snr = per_mode_snr(total_snr_linear, len(indices))
    sinr = stream_snr / (1.0 + stream_snr * interference_power)
    rates = np.log2(1.0 + sinr)
    return float(rates.sum()), tuple(float(v) for v in rates), tuple(float(v) for v in sinr)


def make_result(correlation, indices, total_snr_linear, combinations_checked, exact):
    indices = tuple(sorted(int(v) for v in indices))
    sum_rate, rates, sinr = combination_link_metrics(correlation, indices, total_snr_linear)
    worst = combination_worst_correlation(correlation, indices)
    return SumRateResult(
        mode_count=len(indices),
        indices=indices,
        sum_rate_bps_hz=float(sum_rate),
        per_mode_snr_linear=per_mode_snr(total_snr_linear, len(indices)),
        per_mode_rates_bps_hz=rates,
        sinr_linear=sinr,
        worst_correlation=float(worst),
        worst_correlation_db=linear_to_db(worst),
        combinations_checked=int(combinations_checked),
        exact=bool(exact),
    )


def combination_chunks(n_candidates, mode_count, chunk_size):
    chunk = []
    for combo in itertools.combinations(range(n_candidates), mode_count):
        chunk.append(combo)
        if len(chunk) >= chunk_size:
            yield np.asarray(chunk, dtype=np.int16)
            chunk.clear()

    if chunk:
        yield np.asarray(chunk, dtype=np.int16)


def score_combination_chunk(correlation_power, combos, total_snr_linear, min_sinr_linear):
    sub = correlation_power[combos[:, :, None], combos[:, None, :]]
    interference_power = sub.sum(axis=2)
    stream_snr = per_mode_snr(total_snr_linear, combos.shape[1])
    sinr = stream_snr / (1.0 + stream_snr * interference_power)
    scores = np.log2(1.0 + sinr).sum(axis=1)
    valid = np.all(sinr >= min_sinr_linear, axis=1)
    return np.where(valid, scores, -np.inf)


def best_sum_rate_for_mode_count(correlation, mode_count, total_snr_linear, min_sinr_linear, config=CONFIG):
    n_candidates = int(correlation.shape[0])
    if mode_count < 1:
        raise ValueError("mode_count must be >= 1")
    if mode_count > n_candidates:
        raise ValueError("mode_count exceeds candidate count")

    cfg = sum_rate_config(config)
    chunk_size = max(1, int(cfg["exact_chunk_size"]))
    correlation_power = np.square(correlation).astype(np.float32)

    best_score = -math.inf
    best_indices = None
    checked = 0

    for combos in combination_chunks(n_candidates, mode_count, chunk_size):
        scores = score_combination_chunk(
            correlation_power=correlation_power,
            combos=combos,
            total_snr_linear=total_snr_linear,
            min_sinr_linear=min_sinr_linear,
        )
        local_best = int(np.argmax(scores))
        local_score = float(scores[local_best])
        if np.isfinite(local_score) and local_score > best_score:
            best_score = local_score
            best_indices = tuple(int(v) for v in combos[local_best])
        checked += int(len(combos))

    if best_indices is None:
        return None, checked

    return make_result(
        correlation=correlation,
        indices=best_indices,
        total_snr_linear=total_snr_linear,
        combinations_checked=checked,
        exact=True,
    ), checked


def find_sum_rate_modes(pose, config=CONFIG, verbose=False):
    cfg = sum_rate_config(config)
    snr_db = float(cfg["snr_db"])
    min_sinr_linear = float(cfg["min_sinr_linear"])
    total_snr_linear = power_db_to_linear(snr_db)

    started = time.time()
    correlation, rx_points, rx_local_points = focus_correlation_matrix(pose, config)
    n_candidates = int(correlation.shape[0])

    history = []
    best = None
    invalid_mode_counts = []
    total_combinations_checked = 0

    for mode_count in range(1, n_candidates + 1):
        result, checked = best_sum_rate_for_mode_count(
            correlation=correlation,
            mode_count=mode_count,
            total_snr_linear=total_snr_linear,
            min_sinr_linear=min_sinr_linear,
            config=config,
        )
        total_combinations_checked += checked

        if result is None:
            invalid_mode_counts.append(mode_count)
            if verbose:
                print(
                    f"N={mode_count:02d} | no valid combo "
                    f"(min SINR {min_sinr_linear:.6g} linear, "
                    f"{power_linear_to_db(min_sinr_linear):.2f} dB) | checked={checked:,} | exact"
                )
            continue

        history.append(result)
        if best is None or result.sum_rate_bps_hz > best.sum_rate_bps_hz:
            best = result

        if verbose:
            print(
                f"N={mode_count:02d} | sum_rate={result.sum_rate_bps_hz:8.4f} b/s/Hz "
                f"| worst={result.worst_correlation_db:8.2f} dB "
                f"| checked={result.combinations_checked:,} | exact"
            )

    elapsed_s = time.time() - started
    if best is None:
        raise ValueError(
            "No valid sum-rate combination found. "
            "Lower sum_rate_baseline.min_sinr_linear or raise sum_rate_baseline.snr_db."
        )

    best_indices = tuple(int(v) for v in best.indices)

    return {
        "pose": pose,
        "mode_count": int(best.mode_count),
        "focus_indices": best_indices,
        "focus_grid_rc": indices_to_grid_rc(best_indices, config),
        "focus_points_m": rx_points[list(best_indices)],
        "focus_local_points_m": rx_local_points[list(best_indices)],
        "sum_rate_bps_hz": float(best.sum_rate_bps_hz),
        "per_mode_snr_linear": float(best.per_mode_snr_linear),
        "per_mode_snr_db": power_linear_to_db(best.per_mode_snr_linear),
        "per_mode_rates_bps_hz": best.per_mode_rates_bps_hz,
        "sinr_linear": best.sinr_linear,
        "snr_db": snr_db,
        "min_sinr_linear": float(min_sinr_linear),
        "min_sinr_db": power_linear_to_db(min_sinr_linear),
        "snr_model": "total_power_split_by_mode_count",
        "worst_correlation": float(best.worst_correlation),
        "worst_correlation_db": float(best.worst_correlation_db),
        "history": history,
        "invalid_mode_counts": invalid_mode_counts,
        "local_history": [],
        "elapsed_s": elapsed_s,
        "exact_global": True,
        "result_exact": True,
        "exact_search_up_to_mode_count": int(n_candidates),
        "total_combinations_checked": int(total_combinations_checked),
    }


def find_communication_modes(pose, config=CONFIG, verbose=False):
    return find_sum_rate_modes(pose, config, verbose=verbose)


def format_indices(indices):
    return ";".join(str(int(index)) for index in indices)


def show_sum_rate_plot(result, config=CONFIG):
    import matplotlib.pyplot as plt

    pose = result["pose"]
    indices = result["focus_indices"]
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 4.8), constrained_layout=True)
    draw_focus_grid(
        ax,
        indices,
        config,
        title=f"Sum-rate result ({len(indices)})",
    )
    fig.suptitle(
        f"x={pose.x_m:.3f} m, y={pose.y_m:.3f} m, z={pose.z_m:.3f} m | "
        f"sum-rate={result['sum_rate_bps_hz']:.2f} b/s/Hz"
    )
    plt.show()
    plt.close(fig)


def main():
    pose = pose_from_mapping(CONFIG["baseline_pose"])
    cfg = sum_rate_config(CONFIG)

    print("=" * 72)
    print("3D planar focusing sum-rate baseline")
    print("=" * 72)
    print(f"Tx grid: {CONFIG['tx_grid_n']} x {CONFIG['tx_grid_n']}")
    print(f"Rx grid: {CONFIG['rx_grid_n']} x {CONFIG['rx_grid_n']}")
    print(f"Total SNR: {cfg['snr_db']} dB")
    print(
        "minimum SINR per selected mode: "
        f"{float(cfg['min_sinr_linear']):.6g} linear "
        f"({power_linear_to_db(float(cfg['min_sinr_linear'])):.2f} dB)"
    )
    n_candidates = int(CONFIG["rx_grid_n"]) ** 2
    print(f"exhaustive search: all non-empty subsets of {n_candidates} candidates")
    print(f"total combinations: {2 ** n_candidates - 1:,}")
    print(f"pose: {pose}")
    print()

    result = find_sum_rate_modes(pose, CONFIG, verbose=True)

    print()
    print("=" * 72)
    print(f"best sum-rate: {result['sum_rate_bps_hz']:.6f} b/s/Hz")
    print(f"SNR model: {result['snr_model']}")
    print(f"mode count: {result['mode_count']}")
    print(f"per-mode SNR after split: {result['per_mode_snr_db']:.2f} dB")
    print(
        f"minimum SINR constraint: {result['min_sinr_linear']:.6g} linear "
        f"({result['min_sinr_db']:.2f} dB)"
    )
    print(f"focus indices: {format_indices(result['focus_indices'])}")
    print(f"focus grid rc: {result['focus_grid_rc']}")
    print(f"worst cross-correlation: {result['worst_correlation_db']:.2f} dB")
    print(f"exact global search: {result['exact_global']}")
    print(f"combinations checked: {result['total_combinations_checked']:,}")
    print(f"elapsed: {result['elapsed_s']:.2f} s")
    print("per-mode rates [b/s/Hz]:")
    for index, rate, sinr in zip(
        result["focus_indices"],
        result["per_mode_rates_bps_hz"],
        result["sinr_linear"],
    ):
        print(f"  {index:4d}: rate={rate: .6f}, SINR={sinr: .6f} ({power_linear_to_db(sinr): .2f} dB)")

    show_sum_rate_plot(result, CONFIG)


if __name__ == "__main__":
    main()
