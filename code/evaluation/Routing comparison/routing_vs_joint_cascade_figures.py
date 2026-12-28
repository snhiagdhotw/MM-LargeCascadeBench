"""
Compare three existing routing systems with six jointly optimized Method 2
MM-LargeCascade systems on eight test sets. No training or optimization is run.

Router inputs, one directory per dataset:
    routing_test_summary.csv or routing_vs_method2_cascade.csv (router rows only)

Cascade inputs from joint_stage2_stage3.py with EVALUATE_TEST = True:
    <CASCADE_EVALUATION_ROOT>/<dataset>/joint_<timestamp>/test_before_after.csv
Only the joint test columns for the six main Method 2 policies are used.
The optional test_details.csv files belong to the same run as the summary.
An initial policy, a validation row or a random group is never substituted.

Outputs:
    Table_System_Performance.csv
        Long-form table: 8 datasets x 9 systems, with Accuracy, Average Cost,
        and Average Calls.

    Table_System_Performance_Wide.csv
        One row per dataset and three metrics for each of the nine systems.

    Table_Macro_Average.csv
        Unweighted macro-average across the eight datasets for each system.

    Figure1_Accuracy_Comparison.*
        Grouped bar chart: nine systems across eight datasets.

    Figure2_Accuracy_Cost_Tradeoff.*
        Nine points: macro-average Average Cost (x-axis) vs. macro-average
        Accuracy (y-axis).

The script only aggregates existing evaluation outputs. It does not train
routers, rerun cascades, or access training features.

Dependencies:
    numpy, pandas, matplotlib, jinja2 (pandas LaTeX export)
"""

from __future__ import annotations

from pathlib import Path
import json
import re
import sys
import traceback

import numpy as np
import pandas as pd


# =============================================================================
# 1. USER CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(r"MM-LargeCascadeBench")

DATASETS = [
    "MathVision",
    "SEEDBench2_Plus",
    "BLINK_val",
    "WeMath",
    "MMStar",
    "OCRBench",
    "SimpleVQA",
    "MMMU_Pro_10c",
]

ROUTERS = ["knn", "lightgbm", "catboost"]

PREDICTORS = [
    "lightgbm",
    "mlp",
    "logistic_regression",
    "tabiclv2",
    "catboost",
    "ft_transformer",
]

# The three frozen routers may be read from either the dedicated test summary
# or the routing rows of the old comparison. No old cascade row is used.
ROUTING_RESULTS_ROOT = PROJECT_ROOT / "code" / "evaluation" / "Routing comparison"
# Alternate layout used by the router training script. Set to None to disable.
ROUTING_ALTERNATE_ROOT = PROJECT_ROOT / "code" / "evaluation" / "routing_vs_method2_cascade"

# Use the parent of the eight dataset folders. Each dataset has joint_* runs.
CASCADE_EVALUATION_ROOT = Path(r"MM-LargeCascadeBench\code\stage IV joint_optimization")

# Optional per-dataset overrides. Use the exact run folder or test summary file.
# Examples are commented out so the default layout works without changes.
JOINT_RUN_OVERRIDES = {
    # "OCRBench": Path(r"D:\results\OCRBench\joint_20261227_120000_000000"),
    # "BLINK_val": Path(r"D:\results\BLINK_val\test_before_after.csv"),
}
ROUTER_FILE_OVERRIDES = {
    # "OCRBench": Path(r"D:\routing\OCRBench\routing_test_summary.csv"),
}

# All tables and figures are written directly into this directory.
OUTPUT_DIR = (
    PROJECT_ROOT
    / "code"
    / "evaluation"
    / "Routing comparison"
    / "tables_figures"
)

# Figure export settings.
FIGURE_FORMATS = ["png", "pdf", "svg"]
FIGURE_DPI = 300

# Use "log" to make differences in inference cost easier to see.
# Change to "linear" if a linear cost axis is preferred.
COST_AXIS_SCALE = "log"

# Table and figure ordering.
SYSTEM_ORDER = [
    "knn",
    "lightgbm",
    "catboost",
    "cascade_lightgbm",
    "cascade_mlp",
    "cascade_logistic_regression",
    "cascade_tabiclv2",
    "cascade_catboost",
    "cascade_ft_transformer",
]

SYSTEM_LABELS = {
    "knn": "KNN Router",
    "lightgbm": "LightGBM Router",
    "catboost": "CatBoost Router",
    "cascade_lightgbm": "Cascade-LightGBM",
    "cascade_mlp": "Cascade-MLP",
    "cascade_logistic_regression": "Cascade-Logistic Regression",
    "cascade_tabiclv2": "Cascade-TabICLv2",
    "cascade_catboost": "Cascade-CatBoost",
    "cascade_ft_transformer": "Cascade-FT-Transformer",
}

SYSTEM_TYPES = {
    "knn": "routing",
    "lightgbm": "routing",
    "catboost": "routing",
    "cascade_lightgbm": "cascade",
    "cascade_mlp": "cascade",
    "cascade_logistic_regression": "cascade",
    "cascade_tabiclv2": "cascade",
    "cascade_catboost": "cascade",
    "cascade_ft_transformer": "cascade",
}

PREDICTOR_TO_SYSTEM = {
    predictor: f"cascade_{predictor}"
    for predictor in PREDICTORS
}

CSV_ENCODING = "utf-8-sig"

PER_SAMPLE_CALL_COLUMNS = [
    "call_count",
    "model_call_count",
    "calls",
    "n_model_calls",
]


# =============================================================================
# 2. GENERAL HELPERS
# =============================================================================

def first_existing_column(
    frame: pd.DataFrame,
    candidates: list[str],
    label: str,
) -> str:
    for column in candidates:
        if column in frame.columns:
            return column
    raise ValueError(
        f"Could not find {label}. Accepted columns: {candidates}. "
        f"Available columns: {list(frame.columns)}"
    )


def read_csv(path: Path, label: str) -> pd.DataFrame:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")

    frame = pd.read_csv(
        path,
        encoding=CSV_ENCODING,
        low_memory=False,
    )
    frame.columns = [str(column).strip() for column in frame.columns]

    if frame.empty:
        raise ValueError(f"{label} is empty: {path}")

    return frame


def normalize_token(value) -> str:
    value = str(value).strip().lower()
    value = re.sub(r"[\s-]+", "_", value)
    return value


def numeric_value(value, label: str) -> float:
    result = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(result) or not np.isfinite(float(result)):
        raise ValueError(f"{label} is missing or non-finite: {value}")
    return float(result)


def validate_metrics(
    accuracy: float,
    average_cost: float,
    average_calls: float,
    label: str,
):
    if not 0.0 <= accuracy <= 1.0:
        raise ValueError(f"{label}: accuracy must be in [0, 1], got {accuracy}.")
    if average_cost < 0:
        raise ValueError(f"{label}: average cost cannot be negative.")
    if average_calls <= 0:
        raise ValueError(f"{label}: average calls must be positive.")


def check_dataset(frame: pd.DataFrame, dataset: str, source: Path):
    if "dataset" in frame:
        names = set(frame["dataset"].dropna().astype(str).str.strip().map(normalize_token))
        if names and names != {normalize_token(dataset)}:
            raise ValueError(f"{source}: expected dataset {dataset}, found {sorted(names)}.")


def router_input(dataset: str) -> tuple[Path, pd.DataFrame]:
    if dataset in ROUTER_FILE_OVERRIDES:
        path = Path(ROUTER_FILE_OVERRIDES[dataset]).expanduser()
    else:
        candidates = [
            Path(root).expanduser() / dataset / name
            for root in (ROUTING_RESULTS_ROOT, ROUTING_ALTERNATE_ROOT) if root is not None
            for name in ("routing_test_summary.csv", "routing_vs_method2_cascade.csv")
        ]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(
                f"{dataset}: no routing test output. Set ROUTER_FILE_OVERRIDES. "
                f"Checked: {candidates}"
            )
    frame = read_csv(path, f"{dataset} router test results")
    if "system_type" in frame:
        frame = frame[frame["system_type"].map(normalize_token) == "routing"]
    if "split" in frame:
        frame = frame[frame["split"].map(normalize_token) == "test"]
    check_dataset(frame, dataset, path)
    required = {"router", "accuracy", "mean_cost"}
    if not required.issubset(frame):
        raise ValueError(f"{path}: missing router columns {sorted(required - set(frame))}.")
    if len(frame) != len(ROUTERS):
        raise ValueError(f"{path}: expected three test routers, found {len(frame)}.")
    return path, frame.copy()


def joint_input(dataset: str) -> tuple[Path, pd.DataFrame]:
    """Pick one full main run. Never combine predictors from different runs."""
    pinned = dataset in JOINT_RUN_OVERRIDES
    if pinned:
        path = Path(JOINT_RUN_OVERRIDES[dataset]).expanduser()
        if path.suffix.lower() == ".csv" and path.name.lower() != "test_before_after.csv":
            raise ValueError(f"{dataset}: specify a joint run or test_before_after.csv, got {path}.")
        paths = [path if path.suffix.lower() == ".csv" else path / "test_before_after.csv"]
    else:
        folder = Path(CASCADE_EVALUATION_ROOT).expanduser() / dataset
        # The joint script's timestamp sorts lexicographically. Plot-only
        # folders, validation-only runs and nested random groups are excluded.
        paths = sorted(folder.glob("joint_*/test_before_after.csv"), reverse=True)
        if (folder / "test_before_after.csv").is_file():
            paths.append(folder / "test_before_after.csv")

    for path in paths:
        if not path.is_file():
            continue
        frame = read_csv(path, f"{dataset} joint test results")
        if "method" not in frame or "predictor" not in frame:
            raise ValueError(f"{path}: required columns are method and predictor.")
        rows = frame[frame["method"].map(normalize_token) == "method2"].copy()
        if "case" in rows:
            rows = rows[rows["case"].map(normalize_token) == "method2"]
        if "split" in rows:
            rows = rows[rows["split"].map(normalize_token) == "test"]
        if "group_id" in rows:
            rows = rows[rows["group_id"].fillna("").astype(str).str.strip() == ""]
        if rows.empty:
            # A root may also contain separate Method 1 sweep runs.
            continue
        check_dataset(rows, dataset, path)
        rows["predictor_normalized"] = rows["predictor"].map(normalize_token)
        rows = rows[rows["predictor_normalized"].isin(PREDICTORS)].copy()
        counts = rows["predictor_normalized"].value_counts().to_dict()
        if counts != {p: 1 for p in PREDICTORS}:
            raise ValueError(
                f"{path}: expected exactly one main Method 2 test row per predictor, "
                f"found {counts}. Check JOINT_RUN_OVERRIDES."
            )
        required = {"joint_accuracy", "joint_mean_cost"}
        if not required.issubset(rows):
            raise ValueError(f"{path}: missing joint columns {sorted(required - set(rows))}.")
        return path, rows
    location = JOINT_RUN_OVERRIDES[dataset] if pinned else Path(CASCADE_EVALUATION_ROOT) / dataset
    raise FileNotFoundError(
        f"{dataset}: no main Method 2 test_before_after.csv in {location}. "
        "Set JOINT_RUN_OVERRIDES to a joint run produced with EVALUATE_TEST = True. "
        "Validation summaries and plot-only exports do not contain the required test metrics."
    )


def sample_ids(frame: pd.DataFrame, source: Path) -> frozenset:
    ids = frame["dataset_idx"].astype("string").str.strip().str.replace(
        r"^(-?\d+)\.0+$", r"\1", regex=True
    )
    if ids.isna().any() or ids.eq("").any() or not ids.is_unique:
        raise ValueError(f"{source}: missing or repeated test IDs.")
    return frozenset(ids)


def check_comparison_inputs(dataset, router_path, router_rows, joint_path, joint_rows):
    """Validate available evidence for matching pools and test populations."""
    counts = set()
    for frame, path in ((router_rows, router_path), (joint_rows, joint_path)):
        if "sample_count" in frame:
            for value in frame["sample_count"].dropna():
                n = numeric_value(value, f"{path}/sample_count")
                if n < 1 or not n.is_integer():
                    raise ValueError(f"{path}: invalid sample count {n}.")
                counts.add(int(n))

    # Verify model membership, while allowing different orders for all predictors.
    pool = None
    pool_path = router_path.parent / "method2_candidate_models.csv"
    if pool_path.is_file():
        pool_table = read_csv(pool_path, "Method 2 router candidates")
        col = first_existing_column(pool_table, ["model", "model_name"], "candidate model")
        pool = set(pool_table[col].astype(str).str.strip())
        if len(pool) != len(pool_table):
            raise ValueError(f"{pool_path}: duplicate candidate models.")
    nmodels = set()
    for frame, column in ((router_rows, "candidate_model_count"), (joint_rows, "model_count")):
        if column in frame:
            for value in frame[column].dropna():
                nmodels.add(numeric_value(value, f"{dataset}/{column}"))
    for p in PREDICTORS:
        path = joint_path.parent / "method2" / p / "policy.json"
        if path.is_file():
            policy = json.loads(path.read_text(encoding="utf-8-sig"))
            order = policy.get("model_order")
            if not isinstance(order, list) or not order or len(set(order)) != len(order):
                raise ValueError(f"{path}: invalid model_order.")
            if pool is None:
                pool = set(order)
            if set(order) != pool:
                raise ValueError(f"{dataset}/{p}: the Method 2 candidate sets differ. Check {path}.")
    if pool is not None:
        nmodels.add(len(pool))
    if len(nmodels) > 1:
        raise ValueError(f"{dataset}: different Method 2 candidate counts: {sorted(nmodels)}.")

    reference = None
    router_details = router_path.parent / "routing_test_per_sample.csv"
    if router_details.is_file():
        details = pd.read_csv(
            router_details, encoding=CSV_ENCODING, dtype={"dataset_idx": "string"},
            usecols=lambda name: name in {"dataset_idx", "router", "split", "dataset"},
        )
        if "dataset_idx" in details and "router" in details:
            check_dataset(details, dataset, router_details)
            if "split" in details:
                details = details[details["split"].map(normalize_token) == "test"]
            for router in ROUTERS:
                subset = details[details["router"].map(normalize_token) == router]
                ids = sample_ids(subset, router_details)
                if not ids or (reference is not None and ids != reference):
                    raise ValueError(f"{dataset}: inconsistent test IDs for router {router}.")
                reference = ids
                counts.add(len(ids))

    calls = {}
    for _, row in joint_rows.iterrows():
        p = row["predictor_normalized"]
        path = joint_path.parent / "method2" / p / "test_details.csv"
        value = row.get("joint_mean_model_calls")
        if pd.notna(value):
            calls[p] = (
                numeric_value(value, f"{dataset}/{p}/joint_mean_model_calls"),
                f"{joint_path}:joint_mean_model_calls",
            )
        if path.is_file():
            details = pd.read_csv(path, encoding=CSV_ENCODING, dtype={"dataset_idx": "string"})
            counts.add(len(details))
            if "dataset_idx" in details:
                ids = sample_ids(details, path)
                if reference is not None and ids != reference:
                    raise ValueError(f"{dataset}/{p}: routing and joint test IDs differ. Check {path}.")
                reference = ids
            if p not in calls:
                column = first_existing_column(details, PER_SAMPLE_CALL_COLUMNS, "joint call count")
                values = pd.to_numeric(details[column], errors="coerce").to_numpy(dtype=float)
                if len(values) == 0 or not np.isfinite(values).all() or (values < 1).any():
                    raise ValueError(f"{path}: invalid per-sample model call counts.")
                calls[p] = (float(values.mean()), f"{path}:{column}")
        if p not in calls:
            raise ValueError(
                f"{dataset}/{p}: missing joint_mean_model_calls in {joint_path} and "
                f"no same-run test_details.csv at {path}."
            )
        if calls[p][0] < 1 or (nmodels and calls[p][0] > max(nmodels) + 1e-10):
            raise ValueError(f"{dataset}/{p}: invalid joint model call count {calls[p][0]}.")
    if len(counts) > 1:
        raise ValueError(f"{dataset}: different test sample counts: {sorted(counts)}.")
    return calls


# =============================================================================
# 3. LOAD NINE SYSTEMS FOR EACH DATASET
# =============================================================================

def load_dataset_system_metrics(dataset: str) -> pd.DataFrame:
    comparison_path, router_rows = router_input(dataset)
    joint_path, cascade_rows = joint_input(dataset)
    calls_by_predictor = check_comparison_inputs(
        dataset, comparison_path, router_rows, joint_path, cascade_rows
    )

    records = []

    # Routing systems.
    if "router" not in router_rows.columns:
        raise ValueError(f"{comparison_path} has no router column.")

    router_rows["router_normalized"] = (
        router_rows["router"].astype(str).map(normalize_token)
    )

    for router in ROUTERS:
        selected = router_rows[
            router_rows["router_normalized"] == router
        ]
        if len(selected) != 1:
            raise ValueError(
                f"{dataset}: expected one {router} Router row, found {len(selected)}."
            )

        row = selected.iloc[0]
        accuracy = numeric_value(row["accuracy"], f"{dataset}/{router}/accuracy")
        average_cost = numeric_value(
            row["mean_cost"], f"{dataset}/{router}/mean_cost"
        )

        # Routing invokes exactly one candidate model for every question.
        if "mean_model_calls" in row.index and pd.notna(row["mean_model_calls"]):
            average_calls = numeric_value(
                row["mean_model_calls"],
                f"{dataset}/{router}/mean_model_calls",
            )
        else:
            average_calls = 1.0

        if not np.isclose(average_calls, 1.0):
            raise ValueError(
                f"{dataset}/{router}: expected exactly one model call per "
                f"question, found average calls={average_calls}."
            )

        validate_metrics(
            accuracy,
            average_cost,
            average_calls,
            f"{dataset}/{router}",
        )

        records.append({
            "dataset": dataset,
            "system_id": router,
            "system_name": SYSTEM_LABELS[router],
            "system_type": "routing",
            "router": router,
            "predictor": "",
            "accuracy": accuracy,
            "average_cost": average_cost,
            "average_calls": average_calls,
            "calls_source": comparison_path.name,
            "source_file": str(comparison_path),
        })

    # Only the six post-optimization test metrics from this one run.
    for predictor in PREDICTORS:
        selected = cascade_rows[
            cascade_rows["predictor_normalized"] == predictor
        ]
        if len(selected) != 1:
            raise ValueError(
                f"{dataset}: expected one Method 2 {predictor} cascade row, "
                f"found {len(selected)}."
            )

        row = selected.iloc[0]
        accuracy = numeric_value(
            row["joint_accuracy"], f"{dataset}/{predictor}/joint_accuracy"
        )
        average_cost = numeric_value(
            row["joint_mean_cost"], f"{dataset}/{predictor}/joint_mean_cost"
        )
        average_calls, calls_source = calls_by_predictor[predictor]

        system_id = PREDICTOR_TO_SYSTEM[predictor]
        validate_metrics(
            accuracy,
            average_cost,
            average_calls,
            f"{dataset}/{system_id}",
        )

        records.append({
            "dataset": dataset,
            "system_id": system_id,
            "system_name": SYSTEM_LABELS[system_id],
            "system_type": "cascade",
            "router": "",
            "predictor": predictor,
            "accuracy": accuracy,
            "average_cost": average_cost,
            "average_calls": average_calls,
            "calls_source": calls_source,
            "source_file": str(joint_path),
        })

    result = pd.DataFrame(records)
    result["system_order"] = result["system_id"].map(
        {system_id: index for index, system_id in enumerate(SYSTEM_ORDER)}
    )
    result = result.sort_values("system_order").drop(columns="system_order")

    if len(result) != 9 or result["system_id"].nunique() != 9:
        raise RuntimeError(
            f"{dataset}: expected nine unique systems after normalization."
        )

    return result


# =============================================================================
# 4. BUILD PAPER TABLES
# =============================================================================

def build_long_table(all_metrics: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "dataset",
        "system_id",
        "system_name",
        "system_type",
        "accuracy",
        "average_cost",
        "average_calls",
        "router",
        "predictor",
        "calls_source",
    ]
    result = all_metrics[columns].copy()
    result["dataset_order"] = result["dataset"].map(
        {dataset: index for index, dataset in enumerate(DATASETS)}
    )
    result["system_order"] = result["system_id"].map(
        {system_id: index for index, system_id in enumerate(SYSTEM_ORDER)}
    )
    return (
        result.sort_values(["dataset_order", "system_order"])
        .drop(columns=["dataset_order", "system_order"])
        .reset_index(drop=True)
    )


def build_wide_table(long_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        dataset_rows = long_table[long_table["dataset"] == dataset]
        row = {"dataset": dataset}

        for system_id in SYSTEM_ORDER:
            selected = dataset_rows[
                dataset_rows["system_id"] == system_id
            ]
            if len(selected) != 1:
                raise ValueError(
                    f"{dataset}/{system_id}: expected one row for wide table."
                )

            item = selected.iloc[0]
            label = SYSTEM_LABELS[system_id]
            row[f"{label} | Accuracy"] = float(item["accuracy"])
            row[f"{label} | Average Cost"] = float(item["average_cost"])
            row[f"{label} | Average Calls"] = float(item["average_calls"])

        rows.append(row)

    return pd.DataFrame(rows)


def build_macro_average_table(long_table: pd.DataFrame) -> pd.DataFrame:
    records = []

    for system_id in SYSTEM_ORDER:
        selected = long_table[
            long_table["system_id"] == system_id
        ].copy()

        if selected["dataset"].nunique() != len(DATASETS):
            raise ValueError(
                f"{system_id}: macro average requires all {len(DATASETS)} datasets."
            )

        records.append({
            "system_id": system_id,
            "system_name": SYSTEM_LABELS[system_id],
            "system_type": SYSTEM_TYPES[system_id],
            "accuracy_macro_average": float(selected["accuracy"].mean()),
            "average_cost_macro_average": float(selected["average_cost"].mean()),
            "average_calls_macro_average": float(selected["average_calls"].mean()),
            "accuracy_std_across_datasets": float(selected["accuracy"].std(ddof=1)),
            "average_cost_std_across_datasets": float(selected["average_cost"].std(ddof=1)),
            "average_calls_std_across_datasets": float(selected["average_calls"].std(ddof=1)),
            "datasets_included": int(selected["dataset"].nunique()),
        })

    return pd.DataFrame(records)


def write_latex_table(long_table: pd.DataFrame, output_path: Path):
    display = long_table[
        ["dataset", "system_name", "accuracy", "average_cost", "average_calls"]
    ].copy()
    display.columns = [
        "Dataset",
        "System",
        "Accuracy",
        "Average Cost",
        "Average Calls",
    ]

    latex = display.to_latex(
        index=False,
        escape=True,
        float_format=lambda value: f"{value:.4f}",
        caption=(
            "Test performance of three routing systems and six Method 2 "
            "confidence-cascade systems across eight datasets."
        ),
        label="tab:routing_vs_cascade_performance",
        column_format="llrrr",
        longtable=True,
    )
    output_path.write_text(latex, encoding="utf-8")


# =============================================================================
# 5. FIGURE 1: GROUPED ACCURACY BAR CHART
# =============================================================================

def save_figure(fig, output_base: Path):
    import matplotlib.pyplot as plt

    output_base.parent.mkdir(parents=True, exist_ok=True)
    for extension in FIGURE_FORMATS:
        fig.savefig(
            output_base.with_suffix(f".{extension}"),
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_accuracy_grouped_bars(
    long_table: pd.DataFrame,
    output_base: Path,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(21, 8.5))

    x = np.arange(len(DATASETS))
    group_width = 0.84
    bar_width = group_width / len(SYSTEM_ORDER)

    colors = plt.get_cmap("tab10")(
        np.linspace(0, 1, len(SYSTEM_ORDER))
    )

    for system_index, system_id in enumerate(SYSTEM_ORDER):
        selected = (
            long_table[long_table["system_id"] == system_id]
            .set_index("dataset")
            .reindex(DATASETS)
        )

        offsets = (
            x
            - group_width / 2
            + (system_index + 0.5) * bar_width
        )

        ax.bar(
            offsets,
            selected["accuracy"].to_numpy(dtype=float),
            width=bar_width * 0.94,
            label=SYSTEM_LABELS[system_id],
            color=colors[system_index],
            edgecolor="white",
            linewidth=0.35,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS, rotation=25, ha="right")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Accuracy Comparison Across Eight Datasets")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    ax.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.19),
        frameon=False,
        fontsize=9,
    )

    fig.tight_layout()
    save_figure(fig, output_base)


# =============================================================================
# 6. FIGURE 2: MACRO-AVERAGE ACCURACY-COST TRADE-OFF
# =============================================================================

def plot_macro_accuracy_cost(
    macro_table: pd.DataFrame,
    output_base: Path,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if COST_AXIS_SCALE not in {"linear", "log"}:
        raise ValueError("COST_AXIS_SCALE must be either 'linear' or 'log'.")

    costs = macro_table["average_cost_macro_average"].to_numpy(dtype=float)
    accuracies = macro_table["accuracy_macro_average"].to_numpy(dtype=float)

    if COST_AXIS_SCALE == "log" and (costs <= 0).any():
        raise ValueError(
            "A logarithmic Average Cost axis requires all macro-average "
            "costs to be strictly positive. Set COST_AXIS_SCALE='linear' "
            "if any system has zero cost."
        )

    fig, ax = plt.subplots(figsize=(12, 8))

    markers = {
        "routing": "D",
        "cascade": "o",
    }
    colors = plt.get_cmap("tab10")(
        np.linspace(0, 1, len(SYSTEM_ORDER))
    )

    for index, row in macro_table.iterrows():
        system_id = row["system_id"]
        system_type = row["system_type"]

        ax.scatter(
            row["average_cost_macro_average"],
            row["accuracy_macro_average"],
            marker=markers[system_type],
            s=155,
            color=colors[index],
            edgecolors="black",
            linewidths=0.75,
            zorder=3,
        )

        ax.annotate(
            row["system_name"],
            (
                row["average_cost_macro_average"],
                row["accuracy_macro_average"],
            ),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=9,
        )

    if COST_AXIS_SCALE == "log":
        ax.set_xscale("log")

    ax.set_xlabel(
        "Macro-Average Cost per Question"
        + (" (log scale)" if COST_AXIS_SCALE == "log" else "")
    )
    ax.set_ylabel("Macro-Average Accuracy")
    ax.set_title("Accuracy-Cost Trade-off Across Eight Datasets")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    save_figure(fig, output_base)


# =============================================================================
# 7. MAIN
# =============================================================================

def validate_configuration():
    if len(DATASETS) != 8:
        raise ValueError(
            f"Expected exactly eight datasets, configured {len(DATASETS)}."
        )
    if len(DATASETS) != len(set(DATASETS)):
        raise ValueError("DATASETS contains duplicate entries.")
    if len(ROUTERS) != 3 or len(ROUTERS) != len(set(ROUTERS)):
        raise ValueError("Exactly three unique routers must be configured.")
    if len(PREDICTORS) != 6 or len(PREDICTORS) != len(set(PREDICTORS)):
        raise ValueError("Exactly six unique cascade predictors must be configured.")
    for overrides in (JOINT_RUN_OVERRIDES, ROUTER_FILE_OVERRIDES):
        unknown = set(overrides) - set(DATASETS)
        if unknown:
            raise ValueError(f"Unknown dataset names in input overrides: {sorted(unknown)}")


def main():
    validate_configuration()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Paper Tables and Figures: Routing vs. Method 2 Cascade")
    print(f"Datasets: {DATASETS}")
    print(f"Input root: {ROUTING_RESULTS_ROOT.resolve()}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")
    print("=" * 88)

    dataset_frames = []
    failures = []

    for dataset in DATASETS:
        print(f"\nLoading {dataset}...", flush=True)
        try:
            result = load_dataset_system_metrics(dataset)
            dataset_frames.append(result)
            print(
                f"  Loaded {len(result)} systems: "
                f"{result['system_type'].value_counts().to_dict()}",
                flush=True,
            )
        except Exception as error:
            failures.append({
                "dataset": dataset,
                "error_type": type(error).__name__,
                "message": str(error),
            })
            print(f"  Failed: {error}", flush=True)
            traceback.print_exc()

    if failures:
        failure_path = OUTPUT_DIR / "input_errors.csv"
        pd.DataFrame(failures).to_csv(
            failure_path,
            index=False,
            encoding=CSV_ENCODING,
        )
        raise RuntimeError(
            f"Could not load all eight datasets. See {failure_path}. "
            "No final paper figures were generated from incomplete data."
        )

    all_metrics = pd.concat(dataset_frames, ignore_index=True)
    long_table = build_long_table(all_metrics)
    wide_table = build_wide_table(long_table)
    macro_table = build_macro_average_table(long_table)

    # Main paper table and machine-readable supporting tables.
    long_table.to_csv(
        OUTPUT_DIR / "Table_System_Performance.csv",
        index=False,
        encoding=CSV_ENCODING,
    )
    wide_table.to_csv(
        OUTPUT_DIR / "Table_System_Performance_Wide.csv",
        index=False,
        encoding=CSV_ENCODING,
    )
    macro_table.to_csv(
        OUTPUT_DIR / "Table_Macro_Average.csv",
        index=False,
        encoding=CSV_ENCODING,
    )

    # Separate pivot tables are convenient when laying out a wide paper table.
    for metric, filename in [
        ("accuracy", "Table_Accuracy_By_Dataset.csv"),
        ("average_cost", "Table_Average_Cost_By_Dataset.csv"),
        ("average_calls", "Table_Average_Calls_By_Dataset.csv"),
    ]:
        pivot = long_table.pivot(
            index="dataset",
            columns="system_name",
            values=metric,
        ).reindex(index=DATASETS, columns=[
            SYSTEM_LABELS[system_id] for system_id in SYSTEM_ORDER
        ])
        pivot.to_csv(
            OUTPUT_DIR / filename,
            encoding=CSV_ENCODING,
        )

    write_latex_table(
        long_table,
        OUTPUT_DIR / "Table_System_Performance.tex",
    )

    # Figure data files make the exact plotted values reproducible.
    long_table.to_csv(
        OUTPUT_DIR / "Figure1_Accuracy_Comparison_Data.csv",
        index=False,
        encoding=CSV_ENCODING,
    )
    macro_table.to_csv(
        OUTPUT_DIR / "Figure2_Accuracy_Cost_Tradeoff_Data.csv",
        index=False,
        encoding=CSV_ENCODING,
    )

    plot_accuracy_grouped_bars(
        long_table,
        OUTPUT_DIR / "Figure1_Accuracy_Comparison",
    )
    plot_macro_accuracy_cost(
        macro_table,
        OUTPUT_DIR / "Figure2_Accuracy_Cost_Tradeoff",
    )

    metadata = {
        "datasets": DATASETS,
        "routers": ROUTERS,
        "cascade_predictors": PREDICTORS,
        "systems_per_dataset": 9,
        "total_dataset_system_rows": int(len(long_table)),
        "macro_average": (
            "Unweighted arithmetic mean across the eight datasets; "
            "each dataset contributes equally."
        ),
        "average_calls": (
            "Router calls are fixed at one per question. Cascade calls are "
            "read from joint_mean_model_calls or averaged from the same joint test run."
        ),
        "figure1": "Grouped bar chart of test accuracy for nine systems across eight datasets.",
        "figure2": {
            "x_axis": "Macro-average average cost per question",
            "y_axis": "Macro-average test accuracy",
            "cost_axis_scale": COST_AXIS_SCALE,
            "points": 9,
        },
        "input_root": str(ROUTING_RESULTS_ROOT),
        "cascade_evaluation_root": str(CASCADE_EVALUATION_ROOT),
        "output_directory": str(OUTPUT_DIR),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    (OUTPUT_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("Paper tables and figures generated successfully.")
    print(f"Table rows: {len(long_table)}")
    print(f"Systems per dataset: {len(SYSTEM_ORDER)}")
    print(f"Macro-average systems: {len(macro_table)}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")
    print("=" * 88)


if __name__ == "__main__":
    main()
