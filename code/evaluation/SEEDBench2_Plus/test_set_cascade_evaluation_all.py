from pathlib import Path
from datetime import datetime
import hashlib
import json
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ============================================================
# USER CONFIGURATION
# ============================================================

TRAIN_FILE = Path(r"MM-LargeCascadeBench\dataset\cascade\SEEDBench2_Plus_train.csv")
TEST_FILE = Path(r"MM-LargeCascadeBench\dataset\cascade\SEEDBench2_Plus_test.csv")

METHOD_ORDER_FILES = {
    "method1": Path(r"MM-LargeCascadeBench\code\stage II ordering_optimization\SEEDBench2_Plus\method1\exact_optimal_order.csv"),
    "method2": Path(r"MM-LargeCascadeBench\code\stage II ordering_optimization\SEEDBench2_Plus\method2\exact_optimal_order.csv"),
    "method3": Path(r"MM-LargeCascadeBench\code\stage II ordering_optimization\SEEDBench2_Plus\method3\exact_optimal_order.csv"),
    "method4": Path(r"MM-LargeCascadeBench\code\stage II ordering_optimization\SEEDBench2_Plus\method4\exact_optimal_order.csv"),
}

# The timestamped Stage III output directory containing method1-method4
# and, for Version B, random_150_groups.
THRESHOLD_ROOT = Path(
    r"MM-LargeCascadeBench\code\stage III threshold_optimization\SEEDBench2_Plus\threshold_results_xxxxx"
)

PREDICTION_DIRS = {
    "lightgbm": Path(r"MM-LargeCascadeBench\dataset\confidence\SEEDBench2_Plus\lightgbm\prediction"),
    "logistic_regression": Path(r"MM-LargeCascadeBench\dataset\confidence\SEEDBench2_Plus\logistic_regression\prediction"),
    "mlp": Path(r"MM-LargeCascadeBench\dataset\confidence\SEEDBench2_Plus\mlp\prediction"),
    "catboost": Path(r"MM-LargeCascadeBench\dataset\confidence\SEEDBench2_Plus\catboost\prediction"),
    "ft_transformer": Path(r"MM-LargeCascadeBench\dataset\confidence\SEEDBench2_Plus\ft_transformer\prediction"),
    "tabiclv2": Path(r"MM-LargeCascadeBench\dataset\confidence\SEEDBench2_Plus\tabiclv2\prediction"),
}

# Version B reads this Stage II random-group order table.
RANDOM_GROUP_ORDERS_FILE = Path(
    r"MM-LargeCascadeBench\code\stage II ordering_optimization\SEEDBench2_Plus\random_150_groups\random_group_optimal_orders.csv"
)

# Optional explicit prediction file mapping:
# {(predictor_name, model_name): Path(r"...")}
PREDICTION_FILE_OVERRIDES = {}

ID_COLUMN = "dataset_idx"
CSV_ENCODING = "utf-8-sig"

OUTPUT_ROOT = Path(
    r"MM-LargeCascadeBench\code\evaluation\SEEDBench2_Plus"
)

DPI = 300
FIGURE_SIZE = (14, 10)
ANNOTATE_POINTS = True

# Version A: False. Version B: True.
INCLUDE_RANDOM_GROUPS = True

PREDICTORS = [
    "lightgbm",
    "logistic_regression",
    "mlp",
    "catboost",
    "ft_transformer",
    "tabiclv2",
]

PREDICTOR_COLORS = {
    "lightgbm": "tab:blue",
    "logistic_regression": "tab:orange",
    "mlp": "tab:green",
    "catboost": "tab:red",
    "ft_transformer": "tab:purple",
    "tabiclv2": "tab:brown",
}

PREDICTOR_SHORT = {
    "lightgbm": "LGBM",
    "logistic_regression": "LR",
    "mlp": "MLP",
    "catboost": "CatBoost",
    "ft_transformer": "FT-Trans",
    "tabiclv2": "TabICLv2",
}

METHOD_MARKERS = {
    "method1": "o",
    "method2": "s",
    "method3": "^",
    "method4": "D",
}

METHOD_LABELS = {
    "method1": "Method 1",
    "method2": "Method 2",
    "method3": "Method 3",
    "method4": "Method 4",
}


# ============================================================
# 1. GENERAL DATA HELPERS
# ============================================================

def normalize_id(value):
    if pd.isna(value):
        raise ValueError("Sample ID contains a missing value.")
    value = str(value).strip()
    if not value:
        raise ValueError("Sample ID is blank.")
    if re.fullmatch(r"-?\d+\.0+", value):
        value = value.split(".")[0]
    return value


def read_table(path):
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(
            path,
            encoding=CSV_ENCODING,
            dtype={ID_COLUMN: str},
            low_memory=False
        )
    elif suffix in {".xlsx", ".xlsm"}:
        frame = pd.read_excel(
            path,
            dtype={ID_COLUMN: str},
            engine="openpyxl"
        )
    elif suffix == ".xls":
        frame = pd.read_excel(path, dtype={ID_COLUMN: str})
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    frame.columns = [str(column).strip() for column in frame.columns]
    if ID_COLUMN not in frame.columns:
        raise ValueError(f"{path} is missing '{ID_COLUMN}'.")

    frame[ID_COLUMN] = frame[ID_COLUMN].map(normalize_id)
    if frame[ID_COLUMN].duplicated().any():
        raise ValueError(f"{path} contains duplicate sample IDs.")

    return frame.set_index(ID_COLUMN, drop=False)


def parse_binary(series, source):
    values = (
        series.astype(str).str.strip().str.lower()
        .replace({"true": "1", "false": "0"})
    )
    values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        raise ValueError(f"{source} contains missing or non-binary correctness values.")
    return values.astype(np.int8)


def parse_cost(series, source):
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{source} contains missing, infinite, or negative costs.")
    return values


def get_model_names(frame):
    models = [
        str(column)[:-len("_correct")]
        for column in frame.columns
        if str(column).endswith("_correct")
        and f"{str(column)[:-len('_correct')]}_cost" in frame.columns
    ]
    if not models:
        raise ValueError("No model_correct/model_cost column pairs were found.")
    if len(models) != len(set(models)):
        raise ValueError("Duplicate model names were detected.")
    return models


def get_labels(frame, model):
    column = f"{model}_correct"
    if column not in frame.columns:
        raise ValueError(f"Missing correctness column: {column}")
    return parse_binary(frame[column], column)


def get_costs(frame, model):
    column = f"{model}_cost"
    if column not in frame.columns:
        raise ValueError(f"Missing cost column: {column}")
    return parse_cost(frame[column], column)


# ============================================================
# 2. LOAD STAGE II MODEL ORDERS AND STAGE III POLICIES
# ============================================================

def load_method_order(path):
    if not path.is_file():
        raise FileNotFoundError(f"Optimal-order file not found: {path}")
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(path, encoding=CSV_ENCODING, low_memory=False)
    elif path.suffix.lower() in {".xlsx", ".xlsm"}:
        table = pd.read_excel(path, engine="openpyxl")
    elif path.suffix.lower() == ".xls":
        table = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported optimal-order format: {path.suffix}")

    table.columns = [str(column).strip() for column in table.columns]
    if len(table) != 1:
        raise ValueError(f"{path} must contain exactly one optimal-order row.")

    position_columns = []
    for column in table.columns:
        match = re.fullmatch(r"model_(\d+)", str(column))
        if match:
            position_columns.append((int(match.group(1)), column))
    position_columns.sort()

    if not position_columns:
        raise ValueError(f"{path} has no model_1, model_2, ... columns.")

    expected = list(range(1, len(position_columns) + 1))
    if [position for position, _ in position_columns] != expected:
        raise ValueError(f"{path} has non-contiguous model position columns.")

    models = []
    for _, column in position_columns:
        value = table.iloc[0][column]
        if pd.isna(value) or not str(value).strip():
            raise ValueError(f"{path} contains an empty model name.")
        models.append(str(value).strip())

    if len(models) != len(set(models)):
        raise ValueError(f"{path} contains duplicate model names.")

    return models


def load_policy(path, expected_models, context):
    if not path.is_file():
        raise FileNotFoundError(f"Threshold policy not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        policy = json.load(file)

    policy_models = policy.get("model_order")
    if policy_models != expected_models:
        raise ValueError(
            f"{context}: policy model order does not match Stage II order. "
            f"Expected {expected_models}; found {policy_models}."
        )

    thresholds = policy.get("thresholds")
    if not isinstance(thresholds, list) or len(thresholds) != len(expected_models):
        raise ValueError(f"{context}: invalid threshold list length.")

    if thresholds[-1] is not None:
        raise ValueError(f"{context}: final-stage threshold must be null.")

    values = np.asarray(thresholds[:-1], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{context}: thresholds contain non-finite values.")
    if (values < 0).any() or (values > np.nextafter(1.0, np.inf)).any():
        raise ValueError(f"{context}: thresholds must be in [0, 1+]")

    return values, policy


# ============================================================
# 3. FIND AND LOAD TEST-SET CONFIDENCE PREDICTIONS
# ============================================================

def safe_model_name(model):
    return re.sub(r"[^\w.-]+", "_", model)


def model_hash(model):
    return hashlib.sha256(model.encode("utf-8")).hexdigest()[:8]


def find_prediction_file(predictor, model):
    override = PREDICTION_FILE_OVERRIDES.get((predictor, model))
    if override is not None:
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(f"Prediction override not found: {path}")
        return path

    folder = PREDICTION_DIRS[predictor]
    if not folder.is_dir():
        raise FileNotFoundError(f"Prediction directory not found: {folder}")

    safe = safe_model_name(model)
    digest = model_hash(model)

    exact_names = [
        f"{safe}_{digest}_test.csv",
        f"{safe}_{digest}.csv",
        f"{safe}_test.csv",
        f"{safe}.csv",
    ]
    found = [folder / name for name in exact_names if (folder / name).is_file()]

    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise RuntimeError(
            f"Multiple possible test prediction files for {predictor}/{model}: {found}. "
            "Set PREDICTION_FILE_OVERRIDES."
        )

    prefix = safe + "_"
    similar = [
        path for path in folder.glob("*.csv")
        if path.name.startswith(prefix) or path.name == f"{safe}.csv"
    ]
    raise FileNotFoundError(
        f"No test prediction file found for {predictor}/{model} in {folder}. "
        f"Similar files: {[path.name for path in similar[:10]]}"
    )


def read_prediction(path, test_ids):
    frame = pd.read_csv(
        path,
        encoding=CSV_ENCODING,
        dtype={ID_COLUMN: str},
        low_memory=False
    )
    frame.columns = [str(column).strip() for column in frame.columns]

    required = {ID_COLUMN, "correct"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    confidence_column = next(
        (
            column for column in
            ("confidence", "confidence_raw", "predicted_confidence")
            if column in frame.columns
        ),
        None
    )
    if confidence_column is None:
        raise ValueError(f"{path} has no raw confidence column.")

    frame[ID_COLUMN] = frame[ID_COLUMN].map(normalize_id)
    if frame[ID_COLUMN].duplicated().any():
        raise ValueError(f"{path} contains duplicate sample IDs.")

    prediction = frame.set_index(ID_COLUMN, drop=False)
    missing_ids = test_ids.difference(prediction.index)
    extra_ids = prediction.index.difference(test_ids)

    if len(missing_ids) or len(extra_ids):
        raise ValueError(
            f"{path}: test IDs mismatch. Missing={len(missing_ids)}, "
            f"extra={len(extra_ids)}; missing examples={missing_ids[:5].tolist()}."
        )

    prediction = prediction.loc[test_ids].copy()
    prediction["correct"] = parse_binary(prediction["correct"], f"{path}:correct")

    confidence = pd.to_numeric(
        prediction[confidence_column], errors="coerce"
    ).to_numpy(dtype=float)

    if (
        not np.isfinite(confidence).all()
        or (confidence < 0).any()
        or (confidence > 1).any()
    ):
        raise ValueError(f"{path}: confidence must be finite and in [0, 1].")

    prediction["confidence_value"] = confidence
    return prediction


# ============================================================
# 4. CASCADE SIMULATION AND METRICS
# ============================================================

def simulate_oracle(method, models, labels, costs, test_ids):
    n, m = labels.shape
    has_correct = labels.astype(bool).any(axis=1)
    first_correct = np.argmax(labels, axis=1)
    stop = np.where(has_correct, first_correct, m - 1)

    rows = np.arange(n)
    returned_correct = labels[rows, stop]
    cumulative = np.cumsum(costs, axis=1)
    returned_cost = cumulative[rows, stop]
    calls = stop + 1

    details = pd.DataFrame({
        ID_COLUMN: test_ids,
        "system_type": "oracle",
        "method": method,
        "predictor": "oracle",
        "stop_stage": calls,
        "returned_model": [models[index] for index in stop],
        "returned_correct": returned_correct,
        "cumulative_cost": returned_cost,
        "model_call_count": calls,
    })

    metrics = {
        "system_type": "oracle",
        "method": method,
        "predictor": "oracle",
        "accuracy": float(returned_correct.mean()),
        "mean_cost": float(returned_cost.mean()),
        "mean_model_calls": float(calls.mean()),
        "oracle_coverage": float(has_correct.mean()),
        "model_count": m,
        "model_order": " -> ".join(models),
    }

    stage_rows = []
    for index, model in enumerate(models):
        stage_rows.append({
            "system_type": "oracle",
            "method": method,
            "predictor": "oracle",
            "stage": index + 1,
            "model": model,
            "called_samples": int((stop >= index).sum()),
            "stopped_samples": int((stop == index).sum()),
        })

    return metrics, details, stage_rows


def simulate_confidence(method, predictor, models, labels, costs,
                        confidence, thresholds, test_ids):
    n, m = labels.shape
    stop = np.full(n, m - 1, dtype=int)

    for stage in range(m - 2, -1, -1):
        stop = np.where(
            confidence[:, stage] >= thresholds[stage],
            stage,
            stop
        )

    rows = np.arange(n)
    returned_correct = labels[rows, stop]
    cumulative = np.cumsum(costs, axis=1)
    returned_cost = cumulative[rows, stop]
    calls = stop + 1

    details = pd.DataFrame({
        ID_COLUMN: test_ids,
        "system_type": "confidence_cascade",
        "method": method,
        "predictor": predictor,
        "stop_stage": calls,
        "returned_model": [models[index] for index in stop],
        "returned_correct": returned_correct,
        "returned_confidence": confidence[rows, stop],
        "cumulative_cost": returned_cost,
        "model_call_count": calls,
    })

    metrics = {
        "system_type": "confidence_cascade",
        "method": method,
        "predictor": predictor,
        "accuracy": float(returned_correct.mean()),
        "mean_cost": float(returned_cost.mean()),
        "mean_model_calls": float(calls.mean()),
        "oracle_coverage": float(labels.astype(bool).any(axis=1).mean()),
        "model_count": m,
        "model_order": " -> ".join(models),
    }

    stage_rows = []
    for index, model in enumerate(models):
        stage_rows.append({
            "system_type": "confidence_cascade",
            "method": method,
            "predictor": predictor,
            "stage": index + 1,
            "model": model,
            "called_samples": int((stop >= index).sum()),
            "stopped_samples": int((stop == index).sum()),
        })

    return metrics, details, stage_rows


def select_baselines(train_df):
    models = get_model_names(train_df)
    stats = []

    for model in models:
        labels = get_labels(train_df, model)
        costs = get_costs(train_df, model)
        stats.append({
            "model": model,
            "train_accuracy": float(labels.mean()),
            "train_mean_cost": float(costs.mean()),
        })

    min_cost = min(
        stats,
        key=lambda row: (row["train_mean_cost"], -row["train_accuracy"])
    )
    max_accuracy = min(
        stats,
        key=lambda row: (-row["train_accuracy"], row["train_mean_cost"])
    )

    return min_cost, max_accuracy, pd.DataFrame(stats)


def evaluate_baseline(test_df, selected, baseline_name, baseline_type, test_ids):
    model = selected["model"]
    labels = get_labels(test_df, model)
    costs = get_costs(test_df, model)

    details = pd.DataFrame({
        ID_COLUMN: test_ids,
        "system_type": "single_model_baseline",
        "method": baseline_name,
        "predictor": baseline_type,
        "stop_stage": 1,
        "returned_model": model,
        "returned_correct": labels,
        "cumulative_cost": costs,
        "model_call_count": 1,
    })

    metrics = {
        "system_type": "single_model_baseline",
        "method": baseline_name,
        "predictor": baseline_type,
        "accuracy": float(labels.mean()),
        "mean_cost": float(costs.mean()),
        "mean_model_calls": 1.0,
        "oracle_coverage": np.nan,
        "model_count": 1,
        "model_order": model,
        "train_accuracy": selected["train_accuracy"],
        "train_mean_cost": selected["train_mean_cost"],
    }
    return metrics, details


# ============================================================
# 5. RANDOM GROUP EVALUATION FOR VERSION B
# ============================================================

def load_random_order_table(path):
    table = pd.read_csv(path, encoding=CSV_ENCODING, low_memory=False)
    required = {"group_id", "group_size"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    positions = []
    for column in table.columns:
        match = re.fullmatch(r"model_(\d+)", str(column))
        if match:
            positions.append((int(match.group(1)), column))
    positions.sort()

    groups = []
    for _, row in table.iterrows():
        group_id = str(row["group_id"]).strip()
        size = int(row["group_size"])
        models = [
            str(row[column]).strip()
            for _, column in positions
            if pd.notna(row[column]) and str(row[column]).strip()
        ]
        if len(models) != size or len(models) != len(set(models)):
            raise ValueError(f"{group_id}: invalid random-group model order.")
        groups.append((group_id, models))
    if len(groups) != 150:
        raise ValueError(f"Expected 150 random groups, found {len(groups)}.")
    return groups


def load_random_policy(group_id, predictor, models):
    path = (
        THRESHOLD_ROOT
        / "random_150_groups"
        / group_id
        / predictor
        / "policy.json"
    )
    thresholds, policy = load_policy(path, models, f"{group_id}/{predictor}")
    return thresholds, policy, path


# ============================================================
# 6. PLOTTING
# ============================================================

def setup_plotting():
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["axes.unicode_minus"] = False


def save_figure(fig, path_without_suffix):
    fig.savefig(path_without_suffix.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(path_without_suffix.with_suffix(".svg"), format="svg", bbox_inches="tight")
    fig.savefig(path_without_suffix.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def configure_cost_log_axis(ax, data, zoom=False):
    valid = data[
        np.isfinite(data["accuracy"])
        & np.isfinite(data["mean_cost"])
        & (data["mean_cost"] > 0)
    ]
    if valid.empty:
        raise ValueError("No valid positive mean costs are available for log-scale plotting.")

    x = valid["accuracy"].to_numpy(float)
    y = valid["mean_cost"].to_numpy(float)

    ax.set_yscale("log")
    if zoom:
        x_min, x_max = float(x.min()), float(x.max())
        x_pad = max((x_max - x_min) * 0.25, 0.005)
        ax.set_xlim(max(0.0, x_min - x_pad), min(1.02, x_max + x_pad))
        y_min, y_max = float(y.min()), float(y.max())
        factor = max((y_max / y_min) ** 0.15, 1.15) if y_max > y_min else 1.5
        ax.set_ylim(y_min / factor, y_max * factor)
    else:
        ax.set_xlim(0, 1.02)
        ax.set_ylim(float(y.min()) / 2, float(y.max()) * 2)

    ax.set_xlabel("Test Accuracy", fontsize=12)
    ax.set_ylabel("Mean Cumulative Cost (log scale)", fontsize=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.25)


def draw_system_scatter(summary, output_dir, include_random):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    if include_random:
        random_data = summary[summary["system_type"] == "random_confidence_cascade"]
        if not random_data.empty:
            ax.scatter(
                random_data["accuracy"],
                random_data["mean_cost"],
                marker="o",
                s=22,
                color="grey",
                alpha=0.28,
                edgecolors="none",
                zorder=1,
                label="Random combinations"
            )

    confidence = summary[summary["system_type"] == "confidence_cascade"]
    for _, row in confidence.iterrows():
        ax.scatter(
            row["accuracy"],
            row["mean_cost"],
            marker=METHOD_MARKERS[row["method"]],
            s=145,
            facecolors=PREDICTOR_COLORS[row["predictor"]],
            edgecolors="black",
            linewidths=0.75,
            zorder=4,
        )
        if ANNOTATE_POINTS:
            ax.annotate(
                PREDICTOR_SHORT[row["predictor"]],
                (row["accuracy"], row["mean_cost"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7,
                alpha=0.85
            )

    oracle = summary[summary["system_type"] == "oracle"]
    for _, row in oracle.iterrows():
        ax.scatter(
            row["accuracy"], row["mean_cost"],
            marker="*",
            s=420,
            color="black",
            edgecolors="white",
            linewidths=0.8,
            zorder=8,
        )
        if ANNOTATE_POINTS:
            ax.annotate(
                f"Oracle {row['method']}",
                (row["accuracy"], row["mean_cost"]),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold"
            )

    baselines = summary[summary["system_type"] == "single_model_baseline"]
    baseline_markers = {
        "minimum_cost": "X",
        "maximum_accuracy": "P"
    }
    for _, row in baselines.iterrows():
        ax.scatter(
            row["accuracy"], row["mean_cost"],
            marker=baseline_markers[row["predictor"]],
            s=260,
            color="black",
            edgecolors="white",
            linewidths=0.8,
            zorder=9,
        )
        if ANNOTATE_POINTS:
            ax.annotate(
                row["method"],
                (row["accuracy"], row["mean_cost"]),
                xytext=(8, -15),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold"
            )

    handles = [
        Line2D([0], [0], marker=METHOD_MARKERS[method], color="black",
               markerfacecolor="white", linestyle="None", markersize=8,
               label=METHOD_LABELS[method])
        for method in METHOD_MARKERS
    ]
    handles.extend([
        Line2D([0], [0], marker="o", color=color, linestyle="None",
               markersize=8, label=predictor)
        for predictor, color in PREDICTOR_COLORS.items()
    ])
    handles.extend([
        Line2D([0], [0], marker="*", color="black", linestyle="None",
               markersize=13, label="Oracle ideal cascade"),
        Line2D([0], [0], marker="X", color="black", linestyle="None",
               markersize=9, label="Lowest-cost single model"),
        Line2D([0], [0], marker="P", color="black", linestyle="None",
               markersize=9, label="Highest-accuracy single model"),
    ])
    if include_random:
        handles.append(
            Line2D([0], [0], marker="o", color="grey", alpha=0.55,
                   linestyle="None", markersize=6, label="Random combinations")
        )

    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    configure_cost_log_axis(ax, summary, zoom=False)
    ax.set_title("Test-Set Comparison of Cascades and Baselines", fontsize=15)
    fig.subplots_adjust(right=0.76)
    figure_name = (
        "02_test_system_scatter_with_random"
        if include_random
        else "01_test_system_scatter_without_random"
    )
    save_figure(fig, output_dir / figure_name)


def draw_methods_vs_ideal(summary, output_dir):
    """Compare all 24 practical method-predictor systems with four matching Oracle points."""

    fig, ax = plt.subplots(figsize=(14, 10))
    confidence = summary[summary["system_type"] == "confidence_cascade"]
    oracle = summary[summary["system_type"] == "oracle"]

    for _, row in confidence.iterrows():
        ax.scatter(
            row["accuracy"], row["mean_cost"],
            marker=METHOD_MARKERS[row["method"]],
            s=150,
            facecolors=PREDICTOR_COLORS[row["predictor"]],
            edgecolors="black",
            linewidths=0.8,
            zorder=4
        )
        if ANNOTATE_POINTS:
            label = f"{row['method']}-{PREDICTOR_SHORT[row['predictor']]}"
            ax.annotate(
                label,
                (row["accuracy"], row["mean_cost"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7
            )

    for _, row in oracle.iterrows():
        ax.scatter(
            row["accuracy"], row["mean_cost"],
            marker="*",
            s=440,
            color="black",
            edgecolors="white",
            linewidths=0.8,
            zorder=8
        )
        if ANNOTATE_POINTS:
            ax.annotate(
                f"{row['method']} Oracle",
                (row["accuracy"], row["mean_cost"]),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=9,
                fontweight="bold"
            )

    handles = [
        Line2D([0], [0], marker=METHOD_MARKERS[method], color="black",
               markerfacecolor="white", linestyle="None", markersize=8,
               label=METHOD_LABELS[method])
        for method in METHOD_MARKERS
    ]
    handles.extend([
        Line2D([0], [0], marker="o", color=color, linestyle="None",
               markersize=8, label=predictor)
        for predictor, color in PREDICTOR_COLORS.items()
    ])
    handles.append(
        Line2D([0], [0], marker="*", color="black", linestyle="None",
               markersize=13, label="Oracle ideal cascade")
    )

    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    plot_data = pd.concat([confidence, oracle], ignore_index=True)
    configure_cost_log_axis(ax, plot_data, zoom=True)
    ax.set_title("Each Method: Confidence Cascades vs. Oracle Ideal", fontsize=15)
    fig.subplots_adjust(right=0.76)
    save_figure(fig, output_dir / "03_methods_vs_oracle_ideal")


# ============================================================
# 7. MAIN EVALUATION
# ============================================================

def main():
    print("=" * 72)
    print("Test-Set Evaluation: Six Predictors and Oracle Cascades")
    print("=" * 72)

    train_df = read_table(TRAIN_FILE)
    test_df = read_table(TEST_FILE)
    train_ids = pd.Index(train_df.index)
    test_ids = pd.Index(test_df.index)

    overlap = train_ids.intersection(test_ids)
    if len(overlap):
        raise ValueError(
            f"Train/test leakage detected: {len(overlap)} overlapping sample IDs."
        )

    train_models = set(get_model_names(train_df))
    test_models = set(get_model_names(test_df))
    if train_models != test_models:
        raise ValueError("Train and test model sets do not match.")

    orders = {
        method: load_method_order(path)
        for method, path in METHOD_ORDER_FILES.items()
    }

    all_models = list(dict.fromkeys(
        model for method_models in orders.values() for model in method_models
    ))

    for method, models in orders.items():
        missing = set(models) - test_models
        if missing:
            raise ValueError(f"{method} contains models missing from test data: {sorted(missing)}")

    min_cost_model, max_accuracy_model, baseline_stats = select_baselines(train_df)

    print(f"Train samples: {len(train_df):,}")
    print(f"Test samples: {len(test_df):,}")
    print(f"Unique models used by four methods: {len(all_models)}")
    print(f"Predictors: {len(PREDICTORS)}")
    print(f"Random groups enabled: {INCLUDE_RANDOM_GROUPS}")

    # Load test predictions for the union of method models and (Version B) random models.
    random_groups = []
    if INCLUDE_RANDOM_GROUPS:
        random_groups = load_random_order_table(RANDOM_GROUP_ORDERS_FILE)
        all_models = list(dict.fromkeys(
            all_models + [
                model for _, models in random_groups for model in models
            ]
        ))
        for group_id, models in random_groups:
            missing = set(models) - test_models
            if missing:
                raise ValueError(
                    f"{group_id} contains models missing from test data: {sorted(missing)}"
                )

    prediction_cache = {}
    for predictor in PREDICTORS:
        print(f"Loading test predictions: {predictor}", flush=True)
        for model in all_models:
            path = find_prediction_file(predictor, model)
            prediction = read_prediction(path, test_ids)

            expected = get_labels(test_df, model)
            actual = prediction["correct"].to_numpy(dtype=int)
            if not np.array_equal(expected, actual):
                raise ValueError(
                    f"{predictor}/{model}: prediction correctness labels differ "
                    f"from the raw test table. File: {path}"
                )
            prediction_cache[(predictor, model)] = prediction
        print(f"Loaded {len(all_models)} model predictions for {predictor}.", flush=True)

    results = []
    details = []
    stage_stats = []

    # Four proposed methods: one Oracle and six confidence cascades each.
    for method, models in orders.items():
        labels = np.column_stack([get_labels(test_df, model) for model in models])
        costs = np.column_stack([get_costs(test_df, model) for model in models])

        oracle_metrics, oracle_details, oracle_stages = simulate_oracle(
            method, models, labels, costs, test_ids
        )
        results.append(oracle_metrics)
        details.append(oracle_details)
        stage_stats.extend(oracle_stages)

        for predictor in PREDICTORS:
            confidence = np.column_stack([
                prediction_cache[(predictor, model)]["confidence_value"].to_numpy(float)
                for model in models
            ])

            policy_path = THRESHOLD_ROOT / method / predictor / "policy.json"
            thresholds, policy = load_policy(policy_path, models, f"{method}/{predictor}")

            metrics, per_sample, stage_rows = simulate_confidence(
                method, predictor, models, labels, costs,
                confidence, thresholds, test_ids
            )
            metrics.update({
                "validation_status": policy.get("status"),
                "validation_feasible": policy.get("feasible"),
                "validation_target_accuracy": policy.get("target_accuracy"),
                "validation_accuracy": policy.get("accuracy"),
                "validation_mean_cost": policy.get("mean_cost"),
                "threshold_policy_file": str(policy_path),
            })
            results.append(metrics)
            details.append(per_sample)
            stage_stats.extend(stage_rows)

            print(
                f"{method}/{predictor}: accuracy={metrics['accuracy']:.4%}, "
                f"mean_cost={metrics['mean_cost']:.10g}",
                flush=True
            )

    # Two single-model baselines, selected on training data only.
    for selected, name, baseline_type in [
        (min_cost_model, "Lowest-cost single model", "minimum_cost"),
        (max_accuracy_model, "Highest-accuracy single model", "maximum_accuracy"),
    ]:
        metrics, per_sample = evaluate_baseline(
            test_df, selected, name, baseline_type, test_ids
        )
        results.append(metrics)
        details.append(per_sample)

    # Version B: 150 random groups, each with six independently optimized policies.
    random_failures = []
    if INCLUDE_RANDOM_GROUPS:
        print("\nEvaluating random-group cascades...", flush=True)
        for group_index, (group_id, models) in enumerate(random_groups, start=1):
            labels = np.column_stack([get_labels(test_df, model) for model in models])
            costs = np.column_stack([get_costs(test_df, model) for model in models])

            for predictor in PREDICTORS:
                try:
                    confidence = np.column_stack([
                        prediction_cache[(predictor, model)]["confidence_value"].to_numpy(float)
                        for model in models
                    ])

                    policy_path = (
                        THRESHOLD_ROOT / "random_150_groups"
                        / group_id / predictor / "policy.json"
                    )
                    thresholds, policy = load_policy(
                        policy_path, models, f"{group_id}/{predictor}"
                    )

                    metrics, per_sample, stage_rows = simulate_confidence(
                        group_id, predictor, models, labels, costs,
                        confidence, thresholds, test_ids
                    )
                    metrics["system_type"] = "random_confidence_cascade"
                    metrics["random_group_id"] = group_id
                    metrics["validation_status"] = policy.get("status")
                    metrics["validation_feasible"] = policy.get("feasible")
                    metrics["validation_target_accuracy"] = policy.get("target_accuracy")
                    metrics["threshold_policy_file"] = str(policy_path)

                    results.append(metrics)
                    per_sample["system_type"] = "random_confidence_cascade"
                    per_sample["random_group_id"] = group_id
                    details.append(per_sample)
                    for stage_row in stage_rows:
                        stage_row["system_type"] = "random_confidence_cascade"
                        stage_row["random_group_id"] = group_id
                    stage_stats.extend(stage_rows)

                except Exception as error:
                    random_failures.append({
                        "group_id": group_id,
                        "predictor": predictor,
                        "error": str(error),
                    })

            if group_index % 10 == 0:
                print(f"Processed random groups: {group_index}/150", flush=True)

        if random_failures:
            print(
                f"Warning: {len(random_failures)} random group/predictor runs failed. "
                "See random_group_errors.csv.",
                flush=True
            )

    summary = pd.DataFrame(results)
    detail_table = pd.concat(details, ignore_index=True)
    stage_table = pd.DataFrame(stage_stats)

    expected_main = 4 * (1 + len(PREDICTORS)) + 2
    actual_main = len(summary[summary["system_type"] != "random_confidence_cascade"])
    if actual_main != expected_main:
        raise RuntimeError(
            f"Expected {expected_main} main results, found {actual_main}."
        )

    if INCLUDE_RANDOM_GROUPS:
        random_count = len(summary[summary["system_type"] == "random_confidence_cascade"])
        expected_random = 150 * len(PREDICTORS)
        if random_count != expected_random:
            raise RuntimeError(
                f"Expected {expected_random} random test results, found {random_count}. "
                "Check random_group_errors.csv and Stage III policy completeness."
            )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = OUTPUT_ROOT / datetime.now().strftime("test_evaluation_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)

    summary.to_csv(run_dir / "test_summary.csv", index=False, encoding=CSV_ENCODING)
    detail_table.to_csv(run_dir / "test_per_sample_results.csv", index=False, encoding=CSV_ENCODING)
    stage_table.to_csv(run_dir / "test_model_call_statistics.csv", index=False, encoding=CSV_ENCODING)
    baseline_stats.to_csv(run_dir / "single_model_baseline_selection.csv", index=False, encoding=CSV_ENCODING)

    if random_failures:
        pd.DataFrame(random_failures).to_csv(
            run_dir / "random_group_errors.csv",
            index=False,
            encoding=CSV_ENCODING
        )

    run_metadata = {
        "train_file": str(TRAIN_FILE),
        "test_file": str(TEST_FILE),
        "threshold_root": str(THRESHOLD_ROOT),
        "predictors": PREDICTORS,
        "include_random_groups": INCLUDE_RANDOM_GROUPS,
        "main_result_count": expected_main,
        "random_group_count": len(random_groups),
        "random_predictor_result_count": (
            len(summary[summary["system_type"] == "random_confidence_cascade"])
            if INCLUDE_RANDOM_GROUPS else 0
        ),
        "cost_axis": "logarithmic",
        "thresholds_reoptimized_on_test": False,
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2),
        encoding="utf-8"
    )

    setup_plotting()

    # Always save the main comparison without random groups.
    draw_system_scatter(summary, run_dir, include_random=False)

    # When enabled, also save the expanded comparison with 150 random groups.
    if INCLUDE_RANDOM_GROUPS:
        draw_system_scatter(summary, run_dir, include_random=True)

    # Compare each proposed method and its matching Oracle ideal result.
    draw_methods_vs_ideal(summary, run_dir)

    print("\n" + "=" * 72)
    print("Test-set evaluation completed.")
    print(f"Main systems: {expected_main}")
    if INCLUDE_RANDOM_GROUPS:
        print(f"Random group systems: {len(summary[summary['system_type'] == 'random_confidence_cascade'])}")
    print(f"Output directory: {run_dir.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
