import csv
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import baseline
import train


BASE_DIR = Path(__file__).resolve().parent
TRAIN_CONFIG = baseline.CONFIG["train"]
VALIDATION_CONFIG = baseline.CONFIG.get("validation", {})


def resolve_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def infer_feature_columns(checkpoint):
    columns = checkpoint.get("feature_columns")
    if columns:
        return list(columns)

    state_dict = checkpoint["model_state_dict"]
    first_weight = state_dict["net.0.weight"]
    input_size = int(first_weight.shape[1])
    if input_size == 3:
        return ["rx_x_m", "rx_y_m", "rx_z_m"]
    if input_size == 6:
        return ["rx_x_m", "rx_y_m", "rx_z_m", "roll_deg", "pitch_deg", "yaw_deg"]
    raise ValueError(f"Cannot infer feature columns for input size {input_size}.")


def load_validation_rows(path, feature_columns):
    features = []
    true_indices = []

    with resolve_path(path).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            features.append([float(row[name]) for name in feature_columns])
            true_indices.append(train.parse_int_list(row["focus_indices"]))

    if not features:
        raise ValueError("No validation rows found.")

    max_rows = VALIDATION_CONFIG.get("max_rows")
    if max_rows is not None:
        max_rows = int(max_rows)
        features = features[:max_rows]
        true_indices = true_indices[:max_rows]

    return np.asarray(features, dtype=np.float32), true_indices


def load_model():
    checkpoint_path = resolve_path(TRAIN_CONFIG["checkpoint_path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "output_size" in checkpoint:
        output_size = int(checkpoint["output_size"])
    else:
        output_weight_keys = [key for key in checkpoint["model_state_dict"] if key.endswith(".weight")]
        output_size = int(checkpoint["model_state_dict"][output_weight_keys[-1]].shape[0])
    feature_columns = infer_feature_columns(checkpoint)
    checkpoint_train_config = checkpoint.get("train_config", TRAIN_CONFIG)

    model = train.Focus3DMLP(
        output_size=output_size,
        input_size=len(feature_columns),
        hidden_size=checkpoint_train_config.get("hidden_size", TRAIN_CONFIG["hidden_size"]),
        hidden_layers=checkpoint_train_config.get("hidden_layers", TRAIN_CONFIG.get("hidden_layers", 4)),
        dropout=checkpoint_train_config.get("dropout", TRAIN_CONFIG["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint, feature_columns, checkpoint_path, checkpoint_train_config


def validate():
    model, checkpoint, feature_columns, checkpoint_path, checkpoint_train_config = load_model()
    dataset_path = VALIDATION_CONFIG.get("dataset_path", TRAIN_CONFIG["dataset_path"])
    x, true_indices = load_validation_rows(dataset_path, feature_columns)

    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    normalized = (x - mean) / std

    grid_n = int(checkpoint.get("rx_grid_n", baseline.CONFIG["rx_grid_n"]))

    exact = 0
    examples = []

    with torch.no_grad():
        for idx in tqdm(range(len(normalized)), desc="validating", unit="row"):
            xb = torch.tensor(normalized[idx], dtype=torch.float32).view(1, -1)
            probs = torch.sigmoid(model(xb)[0]).cpu().numpy()
            pred = train.pick_pred_indices(
                probs,
                threshold=float(checkpoint_train_config.get("peak_threshold", TRAIN_CONFIG["peak_threshold"])),
                grid_n=grid_n,
            )
            true = sorted(true_indices[idx])

            exact_ok = pred == true
            exact += int(exact_ok)

            if len(examples) < 5 and not exact_ok:
                examples.append((idx, pred, true))

    n = len(true_indices)
    print()
    print("=" * 60)
    print(f"checkpoint: {checkpoint_path}")
    print(f"dataset   : {resolve_path(dataset_path)}")
    print(f"rows      : {n:,}")
    print(f"features  : {feature_columns}")
    print(f"grid      : {grid_n} x {grid_n}")
    print(f"threshold : {checkpoint_train_config.get('peak_threshold', TRAIN_CONFIG['peak_threshold'])}")
    print(f"selection : {checkpoint_train_config.get('peak_selection', TRAIN_CONFIG.get('peak_selection', 'threshold'))}")
    print("-" * 60)
    print(f"Exact match       : {exact / n:.2%}")
    print("=" * 60)

    if examples:
        print("\nFirst mismatches:")
        for row_idx, pred, true in examples:
            print(f"row {row_idx}: pred={pred} | true={true}")


if __name__ == "__main__":
    validate()
