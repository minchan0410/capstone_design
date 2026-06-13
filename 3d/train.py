import copy
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import baseline


BASE_DIR = Path(__file__).resolve().parent
GRID_N = int(baseline.CONFIG["rx_grid_n"])
OUTPUT_SIZE = GRID_N * GRID_N
FEATURE_COLUMNS = ["rx_x_m", "rx_y_m", "rx_z_m"]


REQUIRED_CONFIG_KEYS = (
    "num_samples",
    "seed",
    "train_cache_path",
    "checkpoint_path",
    "batch_size",
    "epochs",
    "lr",
    "weight_decay",
    "hidden_size",
    "hidden_layers",
    "dropout",
    "temperature",
    "count_min",
    "count_max",
    "count_temperature",
    "count_target_temperature",
    "count_loss_weight",
    "sum_rate_weight",
    "sinr_penalty_weight",
    "output_l2_weight",
    "ai_greedy_enabled",
    "ai_greedy_count_radius",
    "ai_greedy_swap_width",
    "eval_every",
    "eval_max_rows",
    "eval_reference_path",
    "eval_cache_path",
    "rebuild_train_cache",
    "rebuild_eval_cache",
)


class Focus3DTopKNet(torch.nn.Module):
    def __init__(self, output_size, input_size=3, hidden_size=512, hidden_layers=4, dropout=0.10):
        super().__init__()
        layers = []
        in_features = int(input_size)
        for _ in range(int(hidden_layers)):
            layers.append(torch.nn.Linear(in_features, int(hidden_size)))
            layers.append(torch.nn.GELU())
            layers.append(torch.nn.Dropout(float(dropout)))
            in_features = int(hidden_size)

        self.trunk = torch.nn.Sequential(*layers)
        self.mode_head = torch.nn.Linear(in_features, int(output_size))
        self.count_head = torch.nn.Linear(in_features, int(output_size))

    def forward(self, x):
        hidden = self.trunk(x)
        return self.mode_head(hidden), self.count_head(hidden)


def load_train_config():
    config = baseline.CONFIG.get("train_unsupervized")
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a train_unsupervized section.")

    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"Missing train_unsupervized config keys: {', '.join(missing)}")

    args = SimpleNamespace(**copy.deepcopy(config))
    if int(args.count_min) < 1:
        raise ValueError("train_unsupervized.count_min must be >= 1.")
    if int(args.count_max) > OUTPUT_SIZE:
        raise ValueError(f"train_unsupervized.count_max must be <= {OUTPUT_SIZE}.")
    if int(args.count_min) > int(args.count_max):
        raise ValueError("train_unsupervized.count_min must be <= count_max.")
    if int(args.ai_greedy_count_radius) < 0:
        raise ValueError("train_unsupervized.ai_greedy_count_radius must be >= 0.")
    if int(args.ai_greedy_swap_width) < 0:
        raise ValueError("train_unsupervized.ai_greedy_swap_width must be >= 0.")
    return args


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def power_db_to_linear(db_value):
    return 10.0 ** (float(db_value) / 10.0)


def power_linear_to_db(value):
    value = float(value)
    if value <= 0.0:
        return -math.inf
    return 10.0 * math.log10(max(value, baseline.EPS))


def axis_bounds(name):
    spec = baseline.CONFIG["dataset"][name]
    if "min" not in spec:
        raise ValueError(f"dataset.{name}.min is required.")
    min_value = float(spec["min"])
    max_value = float(spec.get("max", min_value))
    if max_value < min_value:
        raise ValueError(f"dataset.{name}.max must be >= min.")
    return min_value, max_value


def sample_uniform_features(num_samples, seed):
    rng = np.random.default_rng(int(seed))
    x_min, x_max = axis_bounds("x_m")
    y_min, y_max = axis_bounds("y_m")
    z_min, z_max = axis_bounds("z_m")

    features = np.column_stack(
        [
            rng.uniform(x_min, x_max, int(num_samples)),
            rng.uniform(y_min, y_max, int(num_samples)),
            rng.uniform(z_min, z_max, int(num_samples)),
        ]
    )
    return features.astype(np.float32)


def pose_from_feature(feature):
    return baseline.Pose6D(
        x_m=float(feature[0]),
        y_m=float(feature[1]),
        z_m=float(feature[2]),
        roll_deg=0.0,
        pitch_deg=0.0,
        yaw_deg=0.0,
    )


def correlation_matrix(pose):
    correlation, _, _ = baseline.focus_correlation_matrix(pose, baseline.CONFIG)
    np.fill_diagonal(correlation, 0.0)
    return correlation.astype(np.float32)


def cache_fingerprint():
    keys = (
        "rx_side_length_m",
        "tx_side_length_m",
        "rx_grid_n",
        "tx_grid_n",
        "c0_mps",
        "frequency_hz",
    )
    payload = {key: baseline.CONFIG[key] for key in keys}
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_correlation_cache(features, cache_path):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    matrices = []
    for feature in tqdm(features, desc=f"building {cache_path.name}", unit="row"):
        matrices.append(correlation_matrix(pose_from_feature(feature)))

    matrices = np.asarray(matrices, dtype=np.float32)
    np.savez_compressed(
        cache_path,
        features=np.asarray(features, dtype=np.float32),
        correlation=matrices,
        rx_grid_n=np.asarray(GRID_N, dtype=np.int32),
        config_fingerprint=np.asarray(cache_fingerprint()),
    )
    return matrices


def load_or_build_correlation_cache(features, cache_path, rebuild=False):
    cache_path = resolve_path(cache_path)
    expected_shape = (len(features), OUTPUT_SIZE, OUTPUT_SIZE)
    expected_fingerprint = cache_fingerprint()

    if cache_path.exists() and not rebuild:
        data = np.load(cache_path, allow_pickle=False)
        if "correlation" not in data:
            print(f"cache format mismatch, rebuilding: {cache_path}")
            return build_correlation_cache(features, cache_path)

        stored_features = np.asarray(data["features"], dtype=np.float32)
        stored_grid_n = int(np.asarray(data["rx_grid_n"]).item())
        matrices = np.asarray(data["correlation"], dtype=np.float32)
        stored_fingerprint = str(np.asarray(data["config_fingerprint"]).item()) if "config_fingerprint" in data.files else ""

        cache_matches = (
            stored_grid_n == GRID_N
            and stored_features.shape == features.shape
            and matrices.shape == expected_shape
            and np.allclose(stored_features, features, atol=1.0e-7)
            and stored_fingerprint == expected_fingerprint
        )
        if cache_matches:
            return matrices

        print(f"cache mismatch, rebuilding: {cache_path}")

    return build_correlation_cache(features, cache_path)


def normalize_features(features):
    mean = features.mean(axis=0).astype(np.float32)
    std = features.std(axis=0).astype(np.float32)
    std[std < 1.0e-8] = 1.0
    normalized = ((features - mean) / std).astype(np.float32)
    return normalized, mean, std


def load_evaluation_reference(args):
    reference_path = resolve_path(args.eval_reference_path)
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Evaluation reference not found: {reference_path}. "
            "Run make_unsupervized_eval_reference.py first."
        )

    rows = []
    with reference_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    rows.sort(key=lambda row: int(row["sample_id"]))
    max_rows = int(args.eval_max_rows)
    if max_rows > 0:
        if len(rows) < max_rows:
            raise ValueError(
                f"Evaluation reference is incomplete: {len(rows)}/{max_rows} rows in {reference_path}. "
                "Finish make_unsupervized_eval_reference.py first."
            )
        rows = rows[:max_rows]
    if not rows:
        raise ValueError(f"No evaluation rows found in {reference_path}")

    expected_grid_n = int(baseline.CONFIG["rx_grid_n"])
    expected_snr_db = float(baseline.CONFIG["sum_rate_baseline"]["snr_db"])
    expected_min_sinr = float(baseline.CONFIG["sum_rate_baseline"]["min_sinr_linear"])
    for row in rows:
        if int(row["rx_grid_n"]) != expected_grid_n:
            raise ValueError(
                f"Evaluation reference rx_grid_n mismatch in {reference_path}. "
                "Rebuild the reference dataset."
            )
        if not math.isclose(float(row["snr_db"]), expected_snr_db, rel_tol=0.0, abs_tol=1.0e-12):
            raise ValueError(
                f"Evaluation reference snr_db mismatch in {reference_path}. "
                "Rebuild the reference dataset."
            )
        if not math.isclose(
            float(row["min_sinr_linear"]),
            expected_min_sinr,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                f"Evaluation reference min_sinr_linear mismatch in {reference_path}. "
                "Rebuild the reference dataset."
            )

    features = np.asarray(
        [[float(row[name]) for name in FEATURE_COLUMNS] for row in rows],
        dtype=np.float32,
    )
    optimal_sum_rates = np.asarray(
        [float(row["optimal_sum_rate_bps_hz"]) for row in rows],
        dtype=np.float64,
    )
    return features, optimal_sum_rates, reference_path


def count_values_for_args(args, device=None):
    return torch.arange(int(args.count_min), int(args.count_max) + 1, dtype=torch.long, device=device)


def topk_st_mask(mode_logits, k, temperature):
    indices = torch.topk(mode_logits, k=int(k), dim=1).indices
    hard = torch.zeros_like(mode_logits)
    hard.scatter_(1, indices, 1.0)

    centered = mode_logits - mode_logits.mean(dim=1, keepdim=True)
    scale = centered.detach().square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0)
    relaxed = F.softmax(centered / (scale * temperature), dim=1) * float(k)
    return hard.detach() - relaxed.detach() + relaxed, hard


def link_metrics_from_mask(mask, correlation):
    total_snr = power_db_to_linear(baseline.CONFIG["sum_rate_baseline"]["snr_db"])
    total_snr_tensor = torch.as_tensor(total_snr, dtype=mask.dtype, device=mask.device)

    count = mask.sum(dim=1).clamp_min(1.0)
    stream_snr = total_snr_tensor / count
    interference = correlation.square().matmul(mask.unsqueeze(2)).squeeze(2)
    sinr = stream_snr[:, None] / (1.0 + stream_snr[:, None] * interference)
    rates = torch.log2(1.0 + sinr)
    sum_rate = (mask * rates).sum(dim=1)

    selected_sinr = sinr.masked_fill(mask <= 0.0, math.inf)
    min_sinr = selected_sinr.min(dim=1).values
    min_sinr = torch.where(mask.sum(dim=1) > 0.0, min_sinr, torch.zeros_like(min_sinr))
    return sum_rate, min_sinr


def topk_sum_rate_loss(mode_logits, count_logits, correlation, args):
    mode_temperature = max(float(args.temperature), 1.0e-6)
    count_temperature = max(float(args.count_temperature), 1.0e-6)
    target_temperature = max(float(args.count_target_temperature), 1.0e-6)

    count_values = count_values_for_args(args, device=mode_logits.device)
    count_slice = count_logits[:, int(args.count_min) - 1:int(args.count_max)]
    count_probs = F.softmax(count_slice / count_temperature, dim=1)

    min_sinr_floor = float(baseline.CONFIG["sum_rate_baseline"]["min_sinr_linear"])
    sum_rates = []
    sinr_penalties = []
    hard_masks = []

    for k in count_values.tolist():
        mask, hard = topk_st_mask(mode_logits, k, mode_temperature)
        sum_rate, min_sinr = link_metrics_from_mask(mask, correlation)
        sum_rates.append(sum_rate)
        hard_masks.append(hard)

        if min_sinr_floor > 0.0 and float(args.sinr_penalty_weight) != 0.0:
            violation = F.relu((min_sinr_floor - min_sinr) / max(min_sinr_floor, baseline.EPS)).square()
        else:
            violation = torch.zeros_like(sum_rate)
        sinr_penalties.append(violation)

    sum_rate_by_count = torch.stack(sum_rates, dim=1)
    sinr_penalty_by_count = torch.stack(sinr_penalties, dim=1)

    count_targets = F.softmax(sum_rate_by_count.detach() / target_temperature, dim=1)
    expected_sum_rate = (count_targets * sum_rate_by_count).sum(dim=1)
    expected_sinr_penalty = (count_targets * sinr_penalty_by_count).sum(dim=1)
    count_loss = -(count_targets * F.log_softmax(count_slice / count_temperature, dim=1)).sum(dim=1)
    count_entropy = -(count_probs * count_probs.clamp_min(1.0e-12).log()).sum(dim=1)
    count_target_entropy = -(count_targets * count_targets.clamp_min(1.0e-12).log()).sum(dim=1)

    best_count_pos = count_probs.argmax(dim=1)
    target_count_pos = count_targets.argmax(dim=1)
    selected_sum_rate = sum_rate_by_count.gather(1, best_count_pos[:, None]).squeeze(1)
    selected_count = count_values[best_count_pos].to(mode_logits.dtype)
    target_count = count_values[target_count_pos].to(mode_logits.dtype)
    selected_hard_masks = torch.stack(hard_masks, dim=1)[
        torch.arange(mode_logits.size(0), device=mode_logits.device),
        best_count_pos,
    ]
    _, selected_min_sinr = link_metrics_from_mask(selected_hard_masks, correlation)
    selected_valid = selected_min_sinr >= min_sinr_floor

    output_l2 = mode_logits.square().mean() + count_slice.square().mean()

    loss = (
        -float(args.sum_rate_weight) * expected_sum_rate.mean()
        + float(args.count_loss_weight) * count_loss.mean()
        + float(args.sinr_penalty_weight) * expected_sinr_penalty.mean()
        + float(args.output_l2_weight) * output_l2
    )

    return loss, {
        "expected_sum_rate": float(expected_sum_rate.mean().detach().cpu().item()),
        "selected_sum_rate": float(selected_sum_rate.mean().detach().cpu().item()),
        "selected_valid_rate": float(selected_valid.to(torch.float32).mean().detach().cpu().item()),
        "selected_count": float(selected_count.mean().detach().cpu().item()),
        "target_count": float(target_count.mean().detach().cpu().item()),
        "count_match": float((best_count_pos == target_count_pos).to(torch.float32).mean().detach().cpu().item()),
        "count_loss": float(count_loss.mean().detach().cpu().item()),
        "count_entropy": float(count_entropy.mean().detach().cpu().item()),
        "count_target_entropy": float(count_target_entropy.mean().detach().cpu().item()),
        "mode_logit_rms": float(mode_logits.square().mean().sqrt().detach().cpu().item()),
        "count_logit_rms": float(count_slice.square().mean().sqrt().detach().cpu().item()),
        "sinr_penalty": float(expected_sinr_penalty.mean().detach().cpu().item()),
    }


def direct_topk_indices(mode_logits, count):
    count = int(count)
    indices = np.argpartition(-mode_logits, kth=count - 1)[:count]
    return tuple(sorted(int(v) for v in indices))


def ai_greedy_candidate_indices(mode_logits, predicted_count, args):
    ranking = np.argsort(-np.asarray(mode_logits))
    count_min = int(args.count_min)
    count_max = int(args.count_max)
    count_radius = max(0, int(args.ai_greedy_count_radius))
    swap_width = max(0, int(args.ai_greedy_swap_width))
    candidates = set()

    start_count = max(count_min, int(predicted_count) - count_radius)
    stop_count = min(count_max, int(predicted_count) + count_radius)
    for count in range(start_count, stop_count + 1):
        selected = ranking[:count]
        candidates.add(tuple(sorted(int(v) for v in selected)))

        if swap_width == 0 or count >= len(ranking):
            continue

        drop_indices = selected[-min(swap_width, count):]
        add_indices = ranking[count:count + swap_width]
        selected_set = set(int(v) for v in selected)
        for drop_index in drop_indices:
            for add_index in add_indices:
                swapped = selected_set.copy()
                swapped.remove(int(drop_index))
                swapped.add(int(add_index))
                candidates.add(tuple(sorted(swapped)))

    return sorted(candidates)


def refine_indices_with_greedy_search(mode_logits, predicted_count, correlation, args):
    direct = direct_topk_indices(mode_logits, predicted_count)
    candidates = ai_greedy_candidate_indices(mode_logits, predicted_count, args)
    min_sinr_floor = float(baseline.CONFIG["sum_rate_baseline"]["min_sinr_linear"])

    best_indices = direct
    best_sum_rate = -math.inf
    found_valid = False
    for indices in candidates:
        sum_rate, min_sinr, _ = link_metrics_for_indices(correlation, indices)
        valid = min_sinr >= min_sinr_floor
        if valid and (not found_valid or sum_rate > best_sum_rate):
            best_indices = indices
            best_sum_rate = sum_rate
            found_valid = True
        elif not found_valid and sum_rate > best_sum_rate:
            best_indices = indices
            best_sum_rate = sum_rate

    return best_indices, {
        "candidate_count": len(candidates),
        "changed": best_indices != direct,
    }


def predict_selected_indices(model, features, mean, std, args, device, correlation=None):
    normalized = ((features - mean) / std).astype(np.float32)
    selected = []
    refinement_candidates = 0
    refinement_changes = 0
    use_ai_greedy = bool(args.ai_greedy_enabled) and correlation is not None
    model.eval()
    with torch.no_grad():
        count_values = count_values_for_args(args, device=device)
        for start in range(0, len(normalized), 2048):
            xb = torch.tensor(normalized[start:start + 2048], dtype=torch.float32, device=device)
            mode_logits, count_logits = model(xb)
            count_slice = count_logits[:, int(args.count_min) - 1:int(args.count_max)]
            count_pos = count_slice.argmax(dim=1)
            counts = count_values[count_pos].cpu().numpy().astype(int)
            for offset, (row_logits, k) in enumerate(zip(mode_logits.cpu().numpy(), counts)):
                if use_ai_greedy:
                    indices, details = refine_indices_with_greedy_search(
                        row_logits,
                        k,
                        correlation[start + offset],
                        args,
                    )
                    refinement_candidates += details["candidate_count"]
                    refinement_changes += int(details["changed"])
                else:
                    indices = direct_topk_indices(row_logits, k)
                selected.append(indices)
    return selected, {
        "enabled": use_ai_greedy,
        "avg_candidates": refinement_candidates / max(len(selected), 1),
        "changed_rate": refinement_changes / max(len(selected), 1),
    }


def link_metrics_for_indices(correlation, indices):
    indices = tuple(int(v) for v in indices)
    if not indices:
        return 0.0, 0.0, -math.inf

    total_snr = power_db_to_linear(baseline.CONFIG["sum_rate_baseline"]["snr_db"])
    stream_snr = total_snr / float(len(indices))
    sub = correlation[np.ix_(indices, indices)]
    interference = np.square(sub).sum(axis=1)
    sinr = stream_snr / (1.0 + stream_snr * interference)
    rates = np.log2(1.0 + sinr)
    worst = baseline.combination_worst_correlation(correlation, indices)
    return float(rates.sum()), float(np.min(sinr)), baseline.linear_to_db(worst)


def evaluate_model(model, mean, std, args, device):
    features, optimal_sum_rates, reference_path = load_evaluation_reference(args)
    eval_cache_path = args.eval_cache_path
    stem = Path(eval_cache_path).stem
    suffix = Path(eval_cache_path).suffix or ".npz"
    eval_cache_path = f"{stem}_{reference_path.stem}_{len(features)}{suffix}"

    correlation = load_or_build_correlation_cache(
        features,
        eval_cache_path,
        rebuild=bool(args.rebuild_eval_cache),
    )
    selected, refinement = predict_selected_indices(
        model,
        features,
        mean,
        std,
        args,
        device,
        correlation=correlation,
    )
    pattern_counts = Counter(selected)

    min_sinr_floor = float(baseline.CONFIG["sum_rate_baseline"]["min_sinr_linear"])
    counts = np.asarray([len(indices) for indices in selected], dtype=np.int32)
    metrics = [link_metrics_for_indices(correlation[i], indices) for i, indices in enumerate(selected)]
    sum_rates = np.asarray([item[0] for item in metrics], dtype=np.float64)
    min_sinrs = np.asarray([item[1] for item in metrics], dtype=np.float32)
    worst_corr_db = np.asarray([item[2] for item in metrics], dtype=np.float32)
    valid = (counts > 0) & (min_sinrs >= min_sinr_floor)
    comparable_sum_rates = np.minimum(sum_rates, optimal_sum_rates)
    sum_rate_ratio = comparable_sum_rates.sum() / max(optimal_sum_rates.sum(), baseline.EPS)

    finite_sinrs = min_sinrs[np.isfinite(min_sinrs) & (min_sinrs > 0.0)]
    finite_worst = worst_corr_db[np.isfinite(worst_corr_db)]

    return {
        "rows": int(len(features)),
        "avg_sum_rate": float(sum_rates.mean()),
        "rule_avg_sum_rate": float(optimal_sum_rates.mean()),
        "sum_rate_ratio": float(sum_rate_ratio),
        "avg_valid_sum_rate": float(np.where(valid, sum_rates, 0.0).mean()),
        "valid_rate": float(valid.mean()),
        "avg_count": float(counts.mean()),
        "min_count": int(counts.min()) if counts.size else 0,
        "max_count": int(counts.max()) if counts.size else 0,
        "unique_masks": int(len(pattern_counts)),
        "top_mask": pattern_counts.most_common(1)[0][0] if pattern_counts else tuple(),
        "top_mask_rows": int(pattern_counts.most_common(1)[0][1]) if pattern_counts else 0,
        "avg_min_sinr_db": float(np.mean([power_linear_to_db(v) for v in finite_sinrs])) if finite_sinrs.size else -math.inf,
        "avg_worst_corr_db": float(finite_worst.mean()) if finite_worst.size else -math.inf,
        "ai_greedy_enabled": bool(refinement["enabled"]),
        "ai_greedy_avg_candidates": float(refinement["avg_candidates"]),
        "ai_greedy_changed_rate": float(refinement["changed_rate"]),
    }


def make_checkpoint(model, mean, std, args, best_metric):
    train_config = {
        "checkpoint_path": args.checkpoint_path,
        "hidden_size": int(args.hidden_size),
        "hidden_layers": int(args.hidden_layers),
        "dropout": float(args.dropout),
        "peak_selection": "topk_count_ai_greedy" if args.ai_greedy_enabled else "topk_count",
        "count_min": int(args.count_min),
        "count_max": int(args.count_max),
        "ai_greedy_enabled": bool(args.ai_greedy_enabled),
        "ai_greedy_count_radius": int(args.ai_greedy_count_radius),
        "ai_greedy_swap_width": int(args.ai_greedy_swap_width),
        "unsupervized": True,
    }
    return {
        "model_state_dict": model.state_dict(),
        "feature_mean": mean,
        "feature_std": std,
        "rx_grid_n": GRID_N,
        "output_size": OUTPUT_SIZE,
        "feature_columns": FEATURE_COLUMNS,
        "label_encoding": "topk_sum_rate_unsupervized",
        "baseline_config": copy.deepcopy(baseline.CONFIG),
        "train_config": train_config,
        "unsupervized_config": vars(args),
        "best_metric": float(best_metric),
    }


def save_checkpoint(model, mean, std, args, best_metric):
    checkpoint_path = resolve_path(args.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = checkpoint_path.with_name(f"{checkpoint_path.name}.{os.getpid()}.tmp")
    torch.save(make_checkpoint(model, mean, std, args, best_metric), temp_path)
    temp_path.replace(checkpoint_path)
    return checkpoint_path


def main():
    if len(sys.argv) > 1:
        raise SystemExit("train_unsupervized.py is config-only. Edit config.yaml train_unsupervized instead.")

    args = load_train_config()
    checkpoint_target = resolve_path(args.checkpoint_path)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    features = sample_uniform_features(args.num_samples, args.seed)
    correlation = load_or_build_correlation_cache(
        features,
        args.train_cache_path,
        rebuild=bool(args.rebuild_train_cache),
    )
    normalized, mean, std = normalize_features(features)

    dataset = TensorDataset(torch.from_numpy(normalized), torch.from_numpy(correlation))
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )

    model = Focus3DTopKNet(
        output_size=OUTPUT_SIZE,
        input_size=len(FEATURE_COLUMNS),
        hidden_size=int(args.hidden_size),
        hidden_layers=int(args.hidden_layers),
        dropout=float(args.dropout),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(args.epochs),
        eta_min=1.0e-5,
    )

    print(f"device: {device}")
    print(f"training samples: {len(features):,}")
    print(f"total SNR: {baseline.CONFIG['sum_rate_baseline']['snr_db']} dB")
    print(f"minimum SINR: {baseline.CONFIG['sum_rate_baseline']['min_sinr_linear']} linear")
    print(f"count range: {args.count_min}..{args.count_max}")
    print(f"evaluation reference: {resolve_path(args.eval_reference_path)}")
    print(
        "AI+Greedy searching: "
        f"{'on' if args.ai_greedy_enabled else 'off'} "
        f"(count radius={args.ai_greedy_count_radius}, swap width={args.ai_greedy_swap_width})"
    )
    print(f"checkpoint: {checkpoint_target}")
    print(
        "loss: "
        f"-{args.sum_rate_weight}*target_weighted_sum_rate "
        f"+ {args.count_loss_weight}*count_distillation "
        f"+ {args.sinr_penalty_weight}*sinr_penalty "
        f"+ {args.output_l2_weight}*output_l2"
    )

    best_metric = -math.inf
    checkpoint_path = None

    for epoch in tqdm(range(1, int(args.epochs) + 1), desc="training", unit="epoch"):
        model.train()
        totals = Counter()
        rows = 0

        for xb, cb in loader:
            xb = xb.to(device)
            cb = cb.to(device)

            mode_logits, count_logits = model(xb)
            loss, parts = topk_sum_rate_loss(mode_logits, count_logits, cb, args)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            batch_size = xb.size(0)
            rows += batch_size
            totals["loss"] += float(loss.item()) * batch_size
            for key, value in parts.items():
                totals[key] += float(value) * batch_size

        scheduler.step()
        averaged = {key: value / max(rows, 1) for key, value in totals.items()}

        should_eval = int(args.eval_every) > 0 and (
            epoch == 1 or epoch % int(args.eval_every) == 0 or epoch == int(args.epochs)
        )
        if should_eval:
            metrics = evaluate_model(model, mean, std, args, device)
            metric = metrics["sum_rate_ratio"]
            tqdm.write(
                f"epoch {epoch:04d} | loss={averaged['loss']:.5f} | "
                f"expected_sum_rate={averaged['expected_sum_rate']:.3f} | "
                f"selected_sum_rate={averaged['selected_sum_rate']:.3f} | "
                f"selected_count={averaged['selected_count']:.2f} | "
                f"target_count={averaged['target_count']:.2f} | "
                f"count_match={averaged['count_match']:.1%} | "
                f"count_entropy={averaged['count_entropy']:.3f} | "
                f"logit_rms={averaged['mode_logit_rms']:.2f}/{averaged['count_logit_rms']:.2f} | "
                f"eval_sum_rate={metrics['avg_sum_rate']:.3f} | "
                f"rule_sum_rate={metrics['rule_avg_sum_rate']:.3f} | "
                f"sum_rate_ratio={metrics['sum_rate_ratio']:.2%} | "
                f"avg_count={metrics['avg_count']:.2f} | "
                f"count_range={metrics['min_count']}-{metrics['max_count']} | "
                f"unique_masks={metrics['unique_masks']} | "
                f"top_mask_rows={metrics['top_mask_rows']}/{metrics['rows']} | "
                f"ai_greedy_candidates={metrics['ai_greedy_avg_candidates']:.1f} | "
                f"ai_greedy_changed={metrics['ai_greedy_changed_rate']:.1%}"
            )
        else:
            metric = averaged["expected_sum_rate"] if int(args.eval_every) <= 0 else None
            tqdm.write(
                f"epoch {epoch:04d} | loss={averaged['loss']:.5f} | "
                f"expected_sum_rate={averaged['expected_sum_rate']:.3f} | "
                f"selected_sum_rate={averaged['selected_sum_rate']:.3f} | "
                f"selected_count={averaged['selected_count']:.2f} | "
                f"target_count={averaged['target_count']:.2f} | "
                f"count_match={averaged['count_match']:.1%} | "
                f"count_entropy={averaged['count_entropy']:.3f} | "
                f"logit_rms={averaged['mode_logit_rms']:.2f}/{averaged['count_logit_rms']:.2f}"
            )

        if metric is not None and metric > best_metric:
            best_metric = metric
            checkpoint_path = save_checkpoint(model, mean, std, args, best_metric)

    print(f"saved: {checkpoint_path}")
    print(f"best metric: {best_metric:.6f}")


if __name__ == "__main__":
    main()
