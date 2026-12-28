"""
Run the complete MM-LargeCascadeBench pipeline on the Mixed_8Datasets dataset.

Stages:
    Stage I:
        - Method 2 only: strict accuracy-cost Pareto screening followed by a
          MILP minimum-cost subset that preserves the Pareto set's exact
          sample-level coverage.
        - Generate 150 random model groups: 30 groups each with 8, 9, 10, 11,
          and 12 models sampled from the same 44-model candidate pool.

    Stage II:
        - Find the exact minimum-mean-cumulative-cost model order by subset DP.
        - Run this for the Method 2 set and all 150 random groups.
        - Export only the exact optimal order and its per-question results.
          No permutation enumeration, permutation sampling, or full-order CSV
          matrices are generated.

    Stage III:
        - Warm-start each predictor with its original fixed-order thresholds.
        - Search model order and thresholds jointly on validation only.
        - Keep Stage II training orders for the oracle and as reference files.
        - Store the final order and gates together in each predictor's policy.json.
        - Optimize on validation accuracy; mean cumulative cost is only a
          tie-breaker among equal-accuracy threshold vectors.
        - The final model is always returned.
        - Run for the Method 2 cascade and all 150 random groups.

    Evaluation:
        - Evaluate the six Method 2 confidence cascades, the oracle cascade,
          highest-training-accuracy and lowest-training-cost single-model
          baselines, and 150 x 6 random confidence cascades on the test split.
        - Use the selected model's actual per-question test cost.
        - Export test_summary.csv, test_per_sample_results.csv,
          test_model_call_statistics.csv, single_model_baseline_selection.csv,
          and three paper-ready figures.

Input:
    CASCADE_ROOT/split/Mixed_8Datasets_{train,val,test}.csv
    CONFIDENCE_ROOT/<predictor>/prediction/
        <safe_model_name>_validation.csv
        <safe_model_name>_test.csv

Expected mixed split:
    Train: 3,840 samples (480 from each of 8 source datasets)
    Validation: 1,280 samples (160 from each source dataset)
    Test: 1,280 samples (160 from each source dataset)

Dependencies:
    numpy, pandas, scipy, matplotlib

Run:
    python mixed_8_datasets_joint_evaluation.py
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
import hashlib
import json
import math
import re
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack


# =============================================================================
# 1. USER CONFIGURATION
# =============================================================================

# Edit the input and output roots here. Keep the original directory layout by
# default or replace any derived path with an absolute Path on your machine.
PROJECT_ROOT = Path(r"MM-LargeCascadeBench")

# Joint Stage II / III search settings. The first start is the old policy.
MAX_ROUNDS = 6          # Maximum joint rounds per start
EXTRA_STARTS = 4        # Perturbed starts after the warm start
GATE_PASSES = 5         # Coordinate passes per proposed order
DP_LIMIT = 14           # Exact conditional order and tail-gate subproblem
LOCAL_MOVES = 12        # Swap/insertion trials above DP_LIMIT
JOINT_SEED = 20261108

DATASET_NAME = "Mixed_8Datasets"
ID_COLUMN = "dataset_idx"
SOURCE_DATASET_COLUMN = "source_dataset"
CSV_ENCODING = "utf-8-sig"

SOURCE_DATASETS = [
    "MathVision",
    "SEEDBench2_Plus",
    "BLINK_val",
    "WeMath",
    "MMStar",
    "OCRBench",
    "SimpleVQA",
    "MMMU_Pro_10c",
]

CASCADE_ROOT = PROJECT_ROOT / "code" / "evaluation" / "Multi-Dataset Evaluation"
OUTPUT_ROOT = CASCADE_ROOT  # Example: Path(r"D:\results\Mixed_8Datasets")
TRAIN_FILE = CASCADE_ROOT / "split" / "Mixed_8Datasets_train.csv"
VALIDATION_FILE = CASCADE_ROOT / "split" / "Mixed_8Datasets_val.csv"
TEST_FILE = CASCADE_ROOT / "split" / "Mixed_8Datasets_test.csv"

EXPECTED_SPLIT_COUNTS = {
    "train": 3840,
    "validation": 1280,
    "test": 1280,
}
EXPECTED_PER_SOURCE_COUNTS = {
    "train": 480,
    "validation": 160,
    "test": 160,
}
CHECK_EXPECTED_SPLIT_COUNTS = True
EXPECTED_CANDIDATE_MODEL_COUNT = 44
CHECK_EXPECTED_CANDIDATE_MODEL_COUNT = True

# Six raw, uncalibrated confidence predictors trained on Mixed_8Datasets.
PREDICTORS = [
    "lightgbm",
    "logistic_regression",
    "mlp",
    "catboost",
    "ft_transformer",
    "tabiclv2",
]

CONFIDENCE_ROOT = CASCADE_ROOT  # Or Path(r"D:\data\mixed_predictions")

# Optional explicit prediction file overrides:
# {(predictor, split, model_name): Path(...)}
# split is "validation" or "test".
PREDICTION_FILE_OVERRIDES = {}

# Stage I: Method 2 MILP.
MIP_TIME_LIMIT_SECONDS = 600.0
MIP_RELATIVE_GAP = 0.0
SHOW_MILP_LOG = False

# Stage I: 150 random model groups, 30 groups at each size.
RANDOM_GROUP_SIZES = {
    8: 30,
    9: 30,
    10: 30,
    11: 30,
    12: 30,
}
RANDOM_GROUP_SEED = 20261214

# Stage II: exact subset dynamic programming.
MAX_EXACT_DP_MODELS = 20

# Fixed-order Stage III warm start. Keep the original seed and search limits.
N_RESTARTS = 8
MAX_PASSES = 8
RANDOM_SEED = 20261214

# Evaluation and figure export.
INCLUDE_RANDOM_GROUPS_IN_TEST_EVALUATION = True
FIGURE_FORMATS = ["png", "pdf", "svg"]
FIGURE_DPI = 300
ANNOTATE_MAIN_POINTS = True
# True preserves the supplied mixed-data plots. Set False for the title-free
# Method 2 style used by the individual benchmark comparisons.
KEEP_ORIGINAL_FIGURE_STYLE = True
COST_AXIS_SCALE = "log"

PREDICTOR_COLORS = {
    "lightgbm": "#1f77b4",
    "logistic_regression": "#ff7f0e",
    "mlp": "#2ca02c",
    "catboost": "#d62728",
    "ft_transformer": "#9467bd",
    "tabiclv2": "#8c564b",
}
PREDICTOR_SHORT = {
    "lightgbm": "LGBM",
    "logistic_regression": "LR",
    "mlp": "MLP",
    "catboost": "CatBoost",
    "ft_transformer": "FTT" if KEEP_ORIGINAL_FIGURE_STYLE else "FT-Trans",
    "tabiclv2": "TabICLv2",
}

# Output roots follow the existing Stage I / Stage II / Stage III / evaluation
# folder conventions. One shared timestamp identifies this complete run.
STAGE1_ROOT = OUTPUT_ROOT / "stage I model_selection" / DATASET_NAME
STAGE2_ROOT = OUTPUT_ROOT / "stage II ordering_optimization" / DATASET_NAME
STAGE3_ROOT = OUTPUT_ROOT / "stage III threshold_optimization" / DATASET_NAME
EVALUATION_ROOT = OUTPUT_ROOT / DATASET_NAME
PIPELINE_METADATA_ROOT = OUTPUT_ROOT / DATASET_NAME

# If True, existing output files are not overwritten because every run gets
# its own timestamped folder.
CREATE_TIMESTAMPED_RUN_DIR = True


# =============================================================================
# 2. GENERAL HELPERS AND INPUT VALIDATION
# =============================================================================

def normalize_id(value) -> str:
    if pd.isna(value):
        raise ValueError("Sample ID contains a missing value.")
    result = str(value).strip()
    if not result:
        raise ValueError("Sample ID is blank.")
    if re.fullmatch(r"-?\d+\.0+", result):
        result = result.split(".")[0]
    return result


def safe_model_name(model_name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", str(model_name))


def model_hash(model_name: str) -> str:
    return hashlib.sha256(str(model_name).encode("utf-8")).hexdigest()[:8]


def deterministic_seed(*parts) -> int:
    payload = "|".join([str(RANDOM_SEED), *map(str, parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def save_csv(frame: pd.DataFrame, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        encoding=CSV_ENCODING,
        float_format="%.17g",
    )


def read_dataset(path: Path, split_name: str) -> pd.DataFrame:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{split_name} CSV not found: {path}")

    frame = pd.read_csv(
        path,
        encoding=CSV_ENCODING,
        dtype={ID_COLUMN: "string"},
        low_memory=False,
    )
    frame.columns = [str(column).strip() for column in frame.columns]

    if frame.empty:
        raise ValueError(f"{split_name} CSV is empty: {path}")

    required = {ID_COLUMN, SOURCE_DATASET_COLUMN}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    frame[ID_COLUMN] = frame[ID_COLUMN].map(normalize_id)
    frame[SOURCE_DATASET_COLUMN] = (
        frame[SOURCE_DATASET_COLUMN].astype(str).str.strip()
    )

    if frame[ID_COLUMN].duplicated().any():
        raise ValueError(f"{path} contains duplicate sample IDs.")
    if frame[SOURCE_DATASET_COLUMN].eq("").any():
        raise ValueError(f"{path} contains blank source_dataset values.")

    unknown_sources = sorted(
        set(frame[SOURCE_DATASET_COLUMN]) - set(SOURCE_DATASETS)
    )
    if unknown_sources:
        raise ValueError(
            f"{path} contains unknown source datasets: {unknown_sources}"
        )

    if CHECK_EXPECTED_SPLIT_COUNTS:
        expected_total = EXPECTED_SPLIT_COUNTS[split_name]
        if len(frame) != expected_total:
            raise ValueError(
                f"{split_name}: found {len(frame)} samples; "
                f"expected {expected_total}."
            )

        counts = frame[SOURCE_DATASET_COLUMN].value_counts().to_dict()
        for source_dataset in SOURCE_DATASETS:
            actual = int(counts.get(source_dataset, 0))
            expected = EXPECTED_PER_SOURCE_COUNTS[split_name]
            if actual != expected:
                raise ValueError(
                    f"{split_name}/{source_dataset}: found {actual} samples; "
                    f"expected {expected}."
                )

    return frame


def parse_score_column(series: pd.Series, column_name: str) -> np.ndarray:
    values = series.astype("string").str.strip().str.lower()
    values = values.replace({"true": "1", "false": "0"})
    result = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)

    if not np.isfinite(result).all():
        raise ValueError(f"{column_name} contains missing or invalid scores.")
    if ((result < 0) | (result > 1)).any():
        raise ValueError(f"{column_name} must contain scores in [0, 1].")
    return result


def parse_binary_column(series: pd.Series, column_name: str) -> np.ndarray:
    values = parse_score_column(series, column_name)
    if not np.isin(values, [0.0, 1.0]).all():
        raise ValueError(
            f"{column_name} must contain binary 0/1 values for cascade simulation."
        )
    return values.astype(np.int8)


def parse_cost_column(series: pd.Series, column_name: str) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(
            f"{column_name} contains missing, non-finite, or negative costs."
        )
    return values


def get_candidate_models(frame: pd.DataFrame) -> list[str]:
    models = sorted(
        str(column)[:-len("_correct")]
        for column in frame.columns
        if str(column).endswith("_correct")
        and f"{str(column)[:-len('_correct')]}_cost" in frame.columns
    )
    if not models:
        raise ValueError("No matching *_correct and *_cost column pairs found.")
    if len(models) != len(set(models)):
        raise ValueError("Duplicate candidate model names detected.")
    return models


def load_score_and_cost_matrices(
    frame: pd.DataFrame,
    models: list[str],
    split_name: str,
):
    score_columns = []
    cost_columns = []

    for model in models:
        correct_column = f"{model}_correct"
        cost_column = f"{model}_cost"

        if correct_column not in frame.columns:
            raise ValueError(f"{split_name} is missing {correct_column}.")
        if cost_column not in frame.columns:
            raise ValueError(f"{split_name} is missing {cost_column}.")

        score_columns.append(
            parse_score_column(frame[correct_column], correct_column)
        )
        cost_columns.append(
            parse_cost_column(frame[cost_column], cost_column)
        )

    score_matrix = np.column_stack(score_columns)
    cost_matrix = np.column_stack(cost_columns)
    binary_labels = (score_matrix == 1.0).astype(np.int8)

    return score_matrix, binary_labels, cost_matrix


def validate_splits(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    train_models: list[str],
):
    split_frames = {
        "train": train,
        "validation": validation,
        "test": test,
    }
    id_sets = {
        name: set(frame[ID_COLUMN].astype(str))
        for name, frame in split_frames.items()
    }

    split_names = list(id_sets)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            left, right = split_names[i], split_names[j]
            overlap = id_sets[left] & id_sets[right]
            if overlap:
                raise ValueError(
                    f"ID leakage between {left} and {right}: {list(overlap)[:10]}"
                )

    reference_models = set(train_models)
    for split_name in ("validation", "test"):
        frame = split_frames[split_name]
        models = set(get_candidate_models(frame))
        if models != reference_models:
            raise ValueError(
                f"{split_name} candidate model columns differ from train. "
                f"Missing={sorted(reference_models - models)[:10]}, "
                f"extra={sorted(models - reference_models)[:10]}."
            )

    if CHECK_EXPECTED_CANDIDATE_MODEL_COUNT:
        if len(train_models) != EXPECTED_CANDIDATE_MODEL_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_CANDIDATE_MODEL_COUNT} candidate models; "
                f"found {len(train_models)}."
            )


# =============================================================================
# 3. STAGE I: METHOD 2 PARETO SELECTION AND RANDOM GROUP GENERATION
# =============================================================================

def optimize_min_cost_subset(
    score_matrix: np.ndarray,
    pareto_indices: np.ndarray,
    average_costs: np.ndarray,
):
    """
    Preserve the exact sample-level coverage of the Pareto candidate set while
    minimizing the sum of selected models' mean training costs.
    """

    pareto_scores = score_matrix[:, pareto_indices]
    pareto_costs = average_costs[pareto_indices]
    sample_count, pareto_count = pareto_scores.shape

    if pareto_count == 0:
        raise ValueError("No Pareto candidate models remain.")

    baseline_covered = (pareto_scores == 1.0).any(axis=1)
    covered_rows = np.flatnonzero(baseline_covered)

    if len(covered_rows):
        cover_matrix = csr_matrix(
            (pareto_scores[covered_rows] == 1.0).astype(np.float64)
        )
        lower_cover = np.ones(len(covered_rows), dtype=np.float64)
        upper_cover = np.full(len(covered_rows), np.inf, dtype=np.float64)
    else:
        cover_matrix = csr_matrix((0, pareto_count), dtype=np.float64)
        lower_cover = np.empty(0, dtype=np.float64)
        upper_cover = np.empty(0, dtype=np.float64)

    count_matrix = csr_matrix(np.ones((1, pareto_count), dtype=np.float64))
    constraint_matrix = vstack([cover_matrix, count_matrix], format="csr")

    lower_bounds = np.r_[lower_cover, 1.0]
    upper_bounds = np.r_[upper_cover, float(pareto_count)]

    max_cost = float(np.max(pareto_costs))
    objective = (
        pareto_costs / max_cost
        if max_cost > 0
        else pareto_costs.copy()
    )

    options = {
        "mip_rel_gap": float(MIP_RELATIVE_GAP),
        "presolve": True,
        "disp": bool(SHOW_MILP_LOG),
    }
    if MIP_TIME_LIMIT_SECONDS is not None:
        options["time_limit"] = float(MIP_TIME_LIMIT_SECONDS)

    result = milp(
        c=objective,
        integrality=np.ones(pareto_count, dtype=np.int8),
        bounds=Bounds(
            np.zeros(pareto_count, dtype=np.float64),
            np.ones(pareto_count, dtype=np.float64),
        ),
        constraints=LinearConstraint(
            constraint_matrix,
            lower_bounds,
            upper_bounds,
        ),
        options=options,
    )

    if result.x is None or result.status != 0:
        raise RuntimeError(
            "Method 2 minimum-cost redundancy-removal MILP did not prove "
            f"optimality. Status={result.status}; message={result.message}"
        )

    local_selected = np.flatnonzero(result.x > 0.5)
    final_indices = pareto_indices[local_selected]
    final_covered = (score_matrix[:, final_indices] == 1.0).any(axis=1)

    if not np.array_equal(final_covered, baseline_covered):
        raise RuntimeError(
            "Method 2 failed to preserve the Pareto candidate set's "
            "sample-level coverage."
        )

    return final_indices, {
        "pareto_covered": baseline_covered,
        "final_covered": final_covered,
        "solver_message": str(result.message),
        "mip_gap": getattr(result, "mip_gap", None),
        "optimality_proven": bool(result.success),
    }


def run_stage1_method2(
    train_scores: np.ndarray,
    train_models: list[str],
    train_costs: np.ndarray,
):
    sample_count = len(train_scores)
    mean_accuracy = train_scores.mean(axis=0)
    mean_cost = train_costs.mean(axis=0)

    dominance = (
        (mean_accuracy[:, None] > mean_accuracy[None, :])
        & (mean_cost[:, None] < mean_cost[None, :])
    )
    retained_mask = ~dominance.any(axis=0)
    pareto_indices = np.flatnonzero(retained_mask)

    if len(pareto_indices) == 0:
        raise RuntimeError("Pareto screening retained no candidate models.")

    final_indices, optimization = optimize_min_cost_subset(
        score_matrix=train_scores,
        pareto_indices=pareto_indices,
        average_costs=mean_cost,
    )

    selected_models = [train_models[index] for index in final_indices]
    final_index_set = set(final_indices.tolist())

    statistics = pd.DataFrame({
        "model": train_models,
        "mean_accuracy": mean_accuracy,
        "mean_cost": mean_cost,
        "sample_count": sample_count,
        "fully_correct_count": (train_scores == 1.0).sum(axis=0),
        "pareto_status": np.where(retained_mask, "retained", "removed"),
        "dominating_models": [
            "; ".join(
                train_models[index]
                for index in np.flatnonzero(dominance[:, column])
            )
            for column in range(len(train_models))
        ],
        "second_stage_status": [
            (
                "not_in_pareto_set" if not retained_mask[index]
                else (
                    "final_selected"
                    if index in final_index_set
                    else "removed_as_redundant"
                )
            )
            for index in range(len(train_models))
        ],
    })

    summary = {
        "candidate_model_count": len(train_models),
        "pareto_model_count": len(pareto_indices),
        "selected_model_count": len(selected_models),
        "training_sample_count": sample_count,
        "pareto_coverage_count": int(optimization["pareto_covered"].sum()),
        "final_coverage_count": int(optimization["final_covered"].sum()),
        "pareto_coverage": float(optimization["pareto_covered"].mean()),
        "final_coverage": float(optimization["final_covered"].mean()),
        "selected_models_mean_cost_sum": float(mean_cost[final_indices].sum()),
        "milp_solver_message": optimization["solver_message"],
        "milp_gap": (
            float(optimization["mip_gap"])
            if optimization["mip_gap"] is not None
            else np.nan
        ),
        "optimality_proven": optimization["optimality_proven"],
    }

    return final_indices, selected_models, statistics, summary


def generate_random_groups(candidate_models: list[str]) -> list[dict]:
    required_max_size = max(RANDOM_GROUP_SIZES)
    if len(candidate_models) < required_max_size:
        raise ValueError(
            f"At least {required_max_size} candidate models are required "
            f"to generate the configured random groups."
        )

    rng = np.random.default_rng(RANDOM_GROUP_SEED)
    groups = []
    seen = set()
    group_number = 0

    for group_size, group_count in RANDOM_GROUP_SIZES.items():
        generated = 0
        attempts = 0
        while generated < group_count:
            attempts += 1
            if attempts > group_count * 1000:
                raise RuntimeError(
                    f"Could not generate unique random groups of size {group_size}."
                )

            chosen = rng.choice(
                candidate_models,
                size=int(group_size),
                replace=False,
            ).tolist()

            signature = tuple(sorted(chosen))
            if signature in seen:
                continue
            seen.add(signature)

            group_number += 1
            generated += 1
            groups.append({
                "group_id": f"random_{group_number:03d}",
                "group_size": int(group_size),
                "models": chosen,
            })

    expected_count = sum(RANDOM_GROUP_SIZES.values())
    if len(groups) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} random groups, generated {len(groups)}."
        )

    return groups


def save_stage1_outputs(
    stage1_dir: Path,
    train_frame: pd.DataFrame,
    selected_models: list[str],
    statistics: pd.DataFrame,
    summary: dict,
    random_groups: list[dict],
):
    stage1_dir.mkdir(parents=True, exist_ok=True)

    save_csv(
        pd.DataFrame({
            "selection_position": np.arange(1, len(selected_models) + 1),
            "model_name": selected_models,
        }),
        stage1_dir / "stage1_selected_models.csv",
    )
    save_csv(statistics, stage1_dir / "stage1_model_statistics.csv")
    save_csv(pd.DataFrame([summary]), stage1_dir / "stage1_summary.csv")

    member_rows = []
    summary_rows = []
    for group in random_groups:
        summary_rows.append({
            "group_id": group["group_id"],
            "group_size": group["group_size"],
            "model_count": len(group["models"]),
        })
        for position, model in enumerate(group["models"], start=1):
            member_rows.append({
                "group_id": group["group_id"],
                "group_size": group["group_size"],
                "model_position": position,
                "model_name": model,
            })

    save_csv(
        pd.DataFrame(member_rows),
        stage1_dir / "random_group_members.csv",
    )
    save_csv(
        pd.DataFrame(summary_rows),
        stage1_dir / "random_group_summary.csv",
    )

    (stage1_dir / "run_metadata.json").write_text(
        json.dumps({
            "dataset": DATASET_NAME,
            "method": "method2",
            "training_file": str(TRAIN_FILE),
            "random_group_count": len(random_groups),
            "random_group_size_distribution": RANDOM_GROUP_SIZES,
            "random_group_seed": RANDOM_GROUP_SEED,
            "optimization": (
                "Strict accuracy-cost Pareto screening followed by a MILP "
                "minimum-cost subset preserving the Pareto set's exact "
                "sample-level full-correctness coverage."
            ),
            "test_data_used": False,
        }, indent=2),
        encoding="utf-8",
    )


# =============================================================================
# 4. STAGE II: EXACT OPTIMAL ORDERING, WITHOUT PERMUTATION EXPORTS
# =============================================================================

def oracle_stop_indices(labels_in_order: np.ndarray) -> np.ndarray:
    sample_count, model_count = labels_in_order.shape
    any_correct = labels_in_order.astype(bool).any(axis=1)
    first_correct = np.argmax(labels_in_order, axis=1)
    return np.where(any_correct, first_correct, model_count - 1).astype(np.int32)


def permutation_rank(order: tuple[int, ...] | list[int]) -> int:
    remaining = list(range(len(order)))
    rank = 0
    for model_index in order:
        position = remaining.index(int(model_index))
        rank += position * math.factorial(len(remaining) - 1)
        remaining.pop(position)
    return rank + 1


def exact_optimal_order(
    binary_labels: np.ndarray,
    costs: np.ndarray,
):
    """
    Exact subset dynamic programming.

    Each sample stops at its first correct model. If all selected models are
    incorrect, all models are called and all costs are incurred.
    """

    sample_count, model_count = binary_labels.shape

    if model_count < 1:
        raise ValueError("Stage II requires at least one selected model.")
    if model_count > MAX_EXACT_DP_MODELS:
        raise ValueError(
            f"Exact DP supports at most {MAX_EXACT_DP_MODELS} models; "
            f"received {model_count}."
        )

    state_count = 1 << model_count
    full_mask = state_count - 1

    correctness_masks = np.zeros(sample_count, dtype=np.int64)
    for model_index in range(model_count):
        correctness_masks |= (
            binary_labels[:, model_index].astype(np.int64) << model_index
        )

    subset_cost = np.zeros((state_count, model_count), dtype=np.float64)
    for model_index in range(model_count):
        subset_cost[:, model_index] = np.bincount(
            correctness_masks,
            weights=costs[:, model_index],
            minlength=state_count,
        )

    for bit in range(model_count):
        stride = 1 << bit
        for start in range(0, state_count, stride * 2):
            subset_cost[
                start + stride:start + 2 * stride
            ] += subset_cost[start:start + stride]

    dp = np.full(state_count, np.inf, dtype=np.float64)
    parent = np.full(state_count, -1, dtype=np.int16)
    dp[0] = 0.0

    for state in range(state_count):
        remaining = full_mask ^ state
        for model_index in range(model_count):
            bit = 1 << model_index
            if remaining & bit:
                next_state = state | bit
                candidate = dp[state] + subset_cost[remaining, model_index]
                if candidate < dp[next_state]:
                    dp[next_state] = candidate
                    parent[next_state] = model_index

    order = []
    state = full_mask
    while state:
        model_index = int(parent[state])
        if model_index < 0:
            raise RuntimeError("Failed to reconstruct the exact optimal order.")
        order.append(model_index)
        state ^= 1 << model_index
    order.reverse()

    ordered_labels = binary_labels[:, order]
    ordered_costs = costs[:, order]
    stop = oracle_stop_indices(ordered_labels)
    cumulative_cost = np.cumsum(ordered_costs, axis=1)
    rows = np.arange(sample_count)
    realized_cost = cumulative_cost[rows, stop]
    calls = stop + 1

    direct_mean_cost = float(realized_cost.mean())
    dp_mean_cost = float(dp[full_mask] / sample_count)

    if not np.isclose(
        direct_mean_cost,
        dp_mean_cost,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise AssertionError("Stage II DP objective failed direct verification.")

    return order, {
        "training_oracle_accuracy": float(ordered_labels[rows, stop].mean()),
        "training_oracle_mean_cost": direct_mean_cost,
        "training_mean_model_calls": float(calls.mean()),
        "training_total_cost": float(realized_cost.sum()),
        "training_answer_coverage": float(ordered_labels.astype(bool).any(axis=1).mean()),
    }


def evaluate_fixed_order(
    frame: pd.DataFrame,
    models: list[str],
    labels: np.ndarray,
    costs: np.ndarray,
):
    stop = oracle_stop_indices(labels)
    rows = np.arange(len(frame))
    cumulative = np.cumsum(costs, axis=1)
    per_question_cost = cumulative[rows, stop]
    calls = stop + 1

    details = pd.DataFrame({
        ID_COLUMN: frame[ID_COLUMN].astype(str).to_numpy(),
        SOURCE_DATASET_COLUMN: frame[SOURCE_DATASET_COLUMN].astype(str).to_numpy(),
        "stop_stage": calls,
        "returned_model": [models[index] for index in stop],
        "returned_correct": labels[rows, stop],
        "cumulative_cost": per_question_cost,
        "model_call_count": calls,
    })
    return details


def run_stage2(
    stage2_dir: Path,
    train_frame: pd.DataFrame,
    train_labels_all: np.ndarray,
    train_costs_all: np.ndarray,
    candidate_models: list[str],
    selected_indices: np.ndarray,
    selected_models: list[str],
    random_groups: list[dict],
):
    stage2_dir.mkdir(parents=True, exist_ok=True)

    selected_train_labels = train_labels_all[:, selected_indices]
    selected_train_costs = train_costs_all[:, selected_indices]

    order_indices, main_metrics = exact_optimal_order(
        selected_train_labels,
        selected_train_costs,
    )
    ordered_models = [selected_models[index] for index in order_indices]
    ordered_labels = selected_train_labels[:, order_indices]
    ordered_costs = selected_train_costs[:, order_indices]

    order_id = f"order_{permutation_rank(order_indices):012d}"
    main_order_row = {
        "order_id": order_id,
        "model_count": len(ordered_models),
        **main_metrics,
    }
    main_order_row.update({
        f"model_{position}": model
        for position, model in enumerate(ordered_models, start=1)
    })
    save_csv(
        pd.DataFrame([main_order_row]),
        stage2_dir / "stage2_model_order.csv",
    )

    main_details = evaluate_fixed_order(
        train_frame,
        ordered_models,
        ordered_labels,
        ordered_costs,
    )
    main_details.insert(0, "order_id", order_id)
    save_csv(
        main_details,
        stage2_dir / "stage2_optimal_question_results.csv",
    )

    model_to_index = {
        model: index for index, model in enumerate(candidate_models)
    }
    random_summary_rows = []
    random_order_rows = []
    random_question_rows = []

    random_root = stage2_dir / "random_150_groups"
    random_root.mkdir(parents=True, exist_ok=True)

    for group_number, group in enumerate(random_groups, start=1):
        group_id = group["group_id"]
        group_models = group["models"]
        indices = [model_to_index[model] for model in group_models]

        group_labels = train_labels_all[:, indices]
        group_costs = train_costs_all[:, indices]

        group_order_indices, group_metrics = exact_optimal_order(
            group_labels,
            group_costs,
        )
        ordered_group_models = [
            group_models[index] for index in group_order_indices
        ]
        ordered_group_labels = group_labels[:, group_order_indices]
        ordered_group_costs = group_costs[:, group_order_indices]
        group_order_id = (
            f"order_{permutation_rank(group_order_indices):012d}"
        )

        details = evaluate_fixed_order(
            train_frame,
            ordered_group_models,
            ordered_group_labels,
            ordered_group_costs,
        )
        details.insert(0, "group_id", group_id)
        details.insert(1, "group_size", len(ordered_group_models))
        random_question_rows.append(details)

        random_summary_rows.append({
            "group_id": group_id,
            "group_size": len(ordered_group_models),
            "sample_count": len(train_frame),
            "exact_optimal_order_id": group_order_id,
            "exact_minimum_mean_cost": group_metrics["training_oracle_mean_cost"],
            "mean_model_calls": group_metrics["training_mean_model_calls"],
            "training_oracle_accuracy": group_metrics["training_oracle_accuracy"],
            "training_answer_coverage": group_metrics["training_answer_coverage"],
        })

        order_row = {
            "group_id": group_id,
            "group_size": len(ordered_group_models),
            "exact_optimal_order_id": group_order_id,
            "exact_minimum_mean_cost": group_metrics["training_oracle_mean_cost"],
        }
        order_row.update({
            f"model_{position}": model
            for position, model in enumerate(ordered_group_models, start=1)
        })
        random_order_rows.append(order_row)

        if group_number % 10 == 0:
            print(
                f"Stage II random groups: {group_number}/{len(random_groups)}",
                flush=True,
            )

    save_csv(
        pd.DataFrame(random_summary_rows),
        random_root / "random_group_optimal_summary.csv",
    )
    save_csv(
        pd.DataFrame(random_order_rows),
        random_root / "random_group_optimal_orders.csv",
    )
    save_csv(
        pd.concat(random_question_rows, ignore_index=True),
        random_root / "random_group_optimal_question_results.csv",
    )

    save_csv(
        pd.DataFrame([{
            "main_model_count": len(ordered_models),
            "main_exact_minimum_mean_cost": main_metrics["training_oracle_mean_cost"],
            "main_training_oracle_accuracy": main_metrics["training_oracle_accuracy"],
            "random_group_count": len(random_groups),
            "random_group_orders_exactly_optimized": len(random_order_rows),
            "permutation_exported": False,
        }]),
        stage2_dir / "stage2_run_summary.csv",
    )

    return {
        "ordered_models": ordered_models,
        "order_indices": order_indices,
        "main_metrics": main_metrics,
        "random_order_records": random_order_rows,
    }


# =============================================================================
# 5. CONFIDENCE PREDICTION LOADING
# =============================================================================

def find_prediction_file(
    predictor: str,
    split: str,
    model: str,
) -> Path:
    key = (predictor, split, model)
    if key in PREDICTION_FILE_OVERRIDES:
        path = Path(PREDICTION_FILE_OVERRIDES[key]).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Prediction override not found: {path}")
        return path

    if split not in {"validation", "test"}:
        raise ValueError(f"Unsupported prediction split: {split}")

    folder = CONFIDENCE_ROOT / predictor / "prediction"
    path = folder / f"{safe_model_name(model)}_{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Confidence prediction file not found: {path}"
        )
    return path


def load_one_prediction(
    path: Path,
    expected_frame: pd.DataFrame,
    model: str,
    split: str,
) -> np.ndarray:
    prediction = pd.read_csv(
        path,
        encoding=CSV_ENCODING,
        dtype={ID_COLUMN: "string"},
        low_memory=False,
    )
    prediction.columns = [str(column).strip() for column in prediction.columns]

    required = {ID_COLUMN, "confidence", "correct"}
    missing = required - set(prediction.columns)
    if missing:
        raise ValueError(f"{path} is missing prediction columns: {sorted(missing)}")

    prediction[ID_COLUMN] = prediction[ID_COLUMN].map(normalize_id)
    if prediction[ID_COLUMN].duplicated().any():
        raise ValueError(f"{path} contains duplicate sample IDs.")

    expected_ids = expected_frame[ID_COLUMN].astype(str).tolist()
    prediction = prediction.set_index(ID_COLUMN, drop=False)

    missing_ids = sorted(set(expected_ids) - set(prediction.index))
    extra_ids = sorted(set(prediction.index) - set(expected_ids))
    if missing_ids or extra_ids or len(prediction) != len(expected_ids):
        raise ValueError(
            f"{path}: prediction IDs do not match the {split} split. "
            f"Missing={len(missing_ids)}, extra={len(extra_ids)}."
        )

    prediction = prediction.loc[expected_ids]

    predicted_correct = parse_binary_column(
        prediction["correct"],
        f"{path}:correct",
    )
    raw_correct = parse_binary_column(
        expected_frame[f"{model}_correct"],
        f"{split}/{model}_correct",
    )
    if not np.array_equal(predicted_correct, raw_correct):
        mismatch = int(np.count_nonzero(predicted_correct != raw_correct))
        raise ValueError(
            f"{path}: {mismatch} prediction correctness labels do not match "
            f"the mixed {split} CSV for model {model}."
        )

    if SOURCE_DATASET_COLUMN in prediction.columns:
        expected_sources = expected_frame[SOURCE_DATASET_COLUMN].astype(str).to_numpy()
        actual_sources = prediction[SOURCE_DATASET_COLUMN].astype(str).to_numpy()
        if not np.array_equal(actual_sources, expected_sources):
            raise ValueError(
                f"{path}: source_dataset values do not align with the mixed split."
            )

    confidence = pd.to_numeric(
        prediction["confidence"],
        errors="coerce",
    ).to_numpy(dtype=np.float64)

    if (
        not np.isfinite(confidence).all()
        or (confidence < 0).any()
        or (confidence > 1).any()
    ):
        raise ValueError(f"{path}: confidence values must be finite and in [0, 1].")

    return confidence


def load_all_confidence_predictions(
    validation_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    candidate_models: list[str],
):
    confidence_cache = {
        predictor: {"validation": {}, "test": {}}
        for predictor in PREDICTORS
    }

    for predictor in PREDICTORS:
        print(f"Loading confidence predictions: {predictor}", flush=True)

        for model_number, model in enumerate(candidate_models, start=1):
            for split, frame in (
                ("validation", validation_frame),
                ("test", test_frame),
            ):
                path = find_prediction_file(predictor, split, model)
                confidence_cache[predictor][split][model] = load_one_prediction(
                    path,
                    frame,
                    model,
                    split,
                )

            if model_number % 10 == 0 or model_number == len(candidate_models):
                print(
                    f"  {predictor}: verified {model_number}/"
                    f"{len(candidate_models)} models.",
                    flush=True,
                )

    return confidence_cache


def confidence_matrix(
    confidence_cache: dict,
    predictor: str,
    split: str,
    ordered_models: list[str],
) -> np.ndarray:
    return np.column_stack([
        confidence_cache[predictor][split][model]
        for model in ordered_models
    ]).astype(np.float64)


# =============================================================================
# 6. STAGE III: MAXIMUM-ACCURACY THRESHOLD OPTIMIZATION
# =============================================================================

def simulate_thresholds_many(
    thresholds: np.ndarray,
    confidence: np.ndarray,
    labels: np.ndarray,
    cumulative_cost: np.ndarray,
):
    thresholds = np.atleast_2d(np.asarray(thresholds, dtype=np.float64))
    sample_count, model_count = labels.shape

    if thresholds.shape[1] != model_count - 1:
        raise ValueError(
            f"Expected {model_count - 1} thresholds per vector; "
            f"received {thresholds.shape[1]}."
        )

    stop = np.full(
        (len(thresholds), sample_count),
        model_count - 1,
        dtype=np.int32,
    )

    for stage in range(model_count - 2, -1, -1):
        passed = confidence[None, :, stage] >= thresholds[:, stage, None]
        stop = np.where(passed, stage, stop)

    rows = np.arange(sample_count)[None, :]
    correct_counts = labels[rows, stop].sum(axis=1)
    mean_costs = cumulative_cost[rows, stop].mean(axis=1)

    return correct_counts, mean_costs, stop


def threshold_rank_key(correct_count: int, mean_cost: float):
    return -int(correct_count), float(mean_cost)


def optimize_thresholds_max_accuracy(
    confidence: np.ndarray,
    labels: np.ndarray,
    costs: np.ndarray,
    restarts: int,
    max_passes: int,
    seed: int,
):
    """
    Maximize validation accuracy. For equal accuracy, minimize mean cumulative
    cost. Multi-start coordinate search over observed confidence breakpoints.
    This heuristic does not guarantee a global optimum.
    """

    sample_count, model_count = labels.shape
    if model_count < 1:
        raise ValueError("At least one cascade model is required.")

    cumulative_cost = np.cumsum(costs, axis=1)
    rng = np.random.default_rng(seed)

    if model_count == 1:
        stop = np.zeros(sample_count, dtype=np.int32)
        return np.empty(0, dtype=np.float64), {
            "validation_accuracy": float(labels[:, 0].mean()),
            "validation_correct_count": int(labels[:, 0].sum()),
            "validation_mean_cost": float(costs[:, 0].mean()),
            "validation_total_cost": float(costs[:, 0].sum()),
            "validation_mean_model_calls": 1.0,
            "exact_global_optimum_guaranteed": True,
        }, stop, []

    reject_all = float(np.nextafter(1.0, np.inf))
    grids = [
        np.unique(np.r_[0.0, confidence[:, stage], reject_all])
        for stage in range(model_count - 1)
    ]

    rows = np.arange(sample_count)
    ranks = [np.searchsorted(g, confidence[:, j]) for j, g in enumerate(grids)]
    starts = []
    for fixed_stage in range(model_count):
        initial = np.full(model_count - 1, reject_all, dtype=np.float64)
        if fixed_stage < model_count - 1:
            initial[fixed_stage] = 0.0
        starts.append(initial)

    for _ in range(restarts):
        starts.append(np.asarray(
            [rng.choice(grid) for grid in grids],
            dtype=np.float64,
        ))

    best_thresholds = None
    best_key = None
    history = []

    for start_id, initial in enumerate(starts):
        thresholds = initial.copy()
        correct_counts, mean_costs, _ = simulate_thresholds_many(
            thresholds,
            confidence,
            labels,
            cumulative_cost,
        )
        current_key = threshold_rank_key(correct_counts[0], mean_costs[0])
        completed_passes = 0

        for pass_index in range(max_passes):
            changed = False

            for stage in rng.permutation(model_count - 1):
                # The original dense proposal matrix costs O(samples * grid).
                # Disable this gate and group its hit gains by score. Suffix sums
                # evaluate every breakpoint. With nonnegative costs, the lowest
                # maximizing threshold has the smallest cumulative cost.
                proposal = thresholds.copy()
                proposal[stage] = reject_all
                _, _, bypass = simulate_thresholds_many(
                    proposal, confidence, labels, cumulative_cost,
                )
                fallback = bypass[0]
                gain = (labels[:, stage].astype(np.int32) -
                        labels[rows, fallback].astype(np.int32)) * (fallback > stage)
                bins = np.bincount(
                    ranks[stage], weights=gain, minlength=len(grids[stage])
                )
                best_index = int(np.argmax(bins[::-1].cumsum()[::-1]))
                proposal[stage] = grids[stage][best_index]
                if proposal[stage] == thresholds[stage]:
                    continue
                proposal_correct, proposal_cost, _ = simulate_thresholds_many(
                    proposal, confidence, labels, cumulative_cost,
                )
                proposal_key = threshold_rank_key(proposal_correct[0], proposal_cost[0])
                if proposal_key < current_key:
                    thresholds = proposal
                    current_key = proposal_key
                    changed = True

            completed_passes = pass_index + 1
            if not changed:
                break

        final_correct, final_cost, _ = simulate_thresholds_many(
            thresholds,
            confidence,
            labels,
            cumulative_cost,
        )
        history.append({
            "start_id": start_id,
            "completed_passes": completed_passes,
            "correct_count": int(final_correct[0]),
            "accuracy": float(final_correct[0] / sample_count),
            "mean_cost": float(final_cost[0]),
        })

        if best_key is None or current_key < best_key:
            best_key = current_key
            best_thresholds = thresholds.copy()

    final_correct, final_cost, final_stop = simulate_thresholds_many(
        best_thresholds,
        confidence,
        labels,
        cumulative_cost,
    )
    stop = final_stop[0]

    return best_thresholds, {
        "validation_accuracy": float(final_correct[0] / sample_count),
        "validation_correct_count": int(final_correct[0]),
        "validation_mean_cost": float(final_cost[0]),
        "validation_total_cost": float(final_cost[0] * sample_count),
        "validation_mean_model_calls": float((stop + 1).mean()),
        "exact_global_optimum_guaranteed": False,
    }, stop, history


# Joint search works in the original Stage II column coordinates. The final
# permutation is applied to every matrix before the legacy exporters run.
REJECT = float(np.nextafter(1.0, np.inf))


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class JointData:
    names: tuple[str, ...]
    ids: np.ndarray
    scores: np.ndarray
    y: np.ndarray
    costs: np.ndarray


@dataclass(frozen=True)
class Plan:
    # Both tuples refer to the fixed validation column indices.
    # gates[j] belongs to model j, irrespective of its current position.
    # The current last gate is dormant and is always exported as null.
    order: tuple[int, ...]
    gates: tuple[float, ...]
    hits: int
    cost: float

    @property
    def key(self):
        return -self.hits, self.cost

    def thresholds(self):
        return [self.gates[j] for j in self.order[:-1]] + [None]


def simulate(d, order, gates):
    count = len(d.ids)
    active = np.ones(count, dtype=bool)
    stop = np.full(count, -1, dtype=np.int32)
    paid = np.zeros(count)
    for j in order:
        paid[active] += d.costs[active, j]
        if j == order[-1]:
            stop[active] = j
            break
        take = active & (d.scores[:, j] >= gates[j])
        stop[take] = j
        active[take] = False
        if not active.any():
            break
    return stop, paid, d.y[np.arange(count), stop]


def evaluate(d, order, gates):
    _, costs, labels = simulate(d, order, gates)
    return Plan(tuple(order), tuple(gates), int(labels.sum()), float(costs.mean()))


def submask_totals(masks, weights):
    """Return totals over all samples whose acceptance masks are subsets of R."""
    k = weights.shape[1]
    sums = np.empty((1 << k, k), dtype=np.float64)
    for j in range(k):
        sums[:, j] = np.bincount(masks, weights=weights[:, j], minlength=1 << k)
    # Subset zeta transform. Row R now includes every mask contained in R.
    for b in range(k):
        parts = sums.reshape(-1, 2, 1 << b, k)
        parts[:, 1] += parts[:, 0]
    return sums


class JointSearch:
    def __init__(self, d, seed):
        self.d = d
        self.k = len(d.names)
        self.rng = np.random.default_rng(seed)
        self.rows = np.arange(len(d.ids))
        self.grids, self.ranks = [], []
        self.history = []
        for j in range(self.k):
            scores = d.scores[:, j]
            grid = np.unique(np.r_[0.0, scores, REJECT])
            self.grids.append(grid)
            self.ranks.append(np.searchsorted(grid, scores))

    def best_gate(self, j, gain):
        # gain[i] is the change in hits if model j replaces the suffix for i.
        # All tied scores switch together. The first maximum is cheapest because
        # accepting more samples can only remove nonnegative downstream costs.
        bins = np.bincount(self.ranks[j], weights=gain, minlength=len(self.grids[j]))
        hits = bins[::-1].cumsum()[::-1]
        return float(self.grids[j][np.argmax(hits)])

    def refine(self, plan):
        """Maximize over one threshold at a time, including every breakpoint."""
        d = self.d
        position = np.argsort(plan.order)
        for _ in range(GATE_PASSES):
            changed = False
            for i in self.rng.permutation(self.k - 1):
                j = plan.order[i]
                gates = list(plan.gates)
                gates[j] = REJECT
                # With gate j disabled, an exit after position i indicates reach.
                fallback, _, _ = simulate(d, plan.order, gates)
                reached = position[fallback] > i
                delta = (d.y[:, j] - d.y[self.rows, fallback]) * reached
                gates[j] = self.best_gate(j, delta)
                if gates[j] == plan.gates[j]:
                    continue
                trial = evaluate(d, plan.order, gates)
                if trial.key < plan.key:
                    plan, changed = trial, True
            if not changed:
                break
        return plan

    def reorder_dp(self, plan):
        """Optimize the entire order AND the penultimate gate in one DP step.

        For remaining set R, a sample reaches R iff no model outside R would
        accept it at its current gate. For |R| >= 3, try every possible next
        model and add the best value for R without that model. For |R| = 2,
        jointly choose the penultimate model, its gate and the forced fallback.
        Gates before the last two positions stay attached to their models.
        This subproblem is exact, while the overall alternating search is not.
        """
        d, k = self.d, self.k
        if k == 1:
            return plan
        full = (1 << k) - 1
        accept = d.scores >= np.asarray(plan.gates)
        masks = accept.astype(np.int64) @ (1 << np.arange(k, dtype=np.int64))
        gains = submask_totals(masks, accept * d.y).astype(np.int64)
        charges = submask_totals(masks, d.costs)
        hits = [0] * (full + 1)
        costs = [0.0] * (full + 1)
        choice = [-1] * (full + 1)
        tail_gate = {}
        for r in range(1, full + 1):
            size = r.bit_count()
            if size < 2:
                continue
            if size == 2:
                reached = (masks & (full ^ r)) == 0
            best = None
            for j in plan.order:
                bit = 1 << j
                if not r & bit:
                    continue
                rest = r ^ bit
                if size == 2:
                    last = rest.bit_length() - 1
                    gain = (d.y[:, j] - d.y[:, last]) * reached
                    gate = self.best_gate(j, gain)
                    take = reached & (d.scores[:, j] >= gate)
                    go = reached & ~take
                    h = int(d.y[take, j].sum() + d.y[go, last].sum())
                    c = float(charges[r, j] + d.costs[go, last].sum())
                else:
                    h = int(gains[r, j]) + hits[rest]
                    c = float(charges[r, j]) + costs[rest]
                if best is None or (-h, c) < best:
                    best = (-h, c)
                    hits[r], costs[r], choice[r] = h, c, j
                    if size == 2:
                        tail_gate[r] = gate
        r = full
        order, gates = [], list(plan.gates)
        while r.bit_count() > 1:
            j = choice[r]
            order.append(j)
            if r.bit_count() == 2:
                gates[j] = tail_gate[r]
            r ^= 1 << j
        order.append(r.bit_length() - 1)
        trial = evaluate(d, order, gates)
        require(trial.hits == hits[full] and math.isclose(
            trial.cost, costs[full] / len(d.ids), rel_tol=1e-9, abs_tol=1e-14),
            "DP result does not match sample-level replay.")
        return trial


    def move(self, plan, change_gates):
        order = list(plan.order)
        a, b = map(int, self.rng.choice(self.k, 2, replace=False))
        if self.rng.integers(2):
            order[a], order[b] = order[b], order[a]
        else:
            order.insert(b, order.pop(a))
        gates = list(plan.gates)
        if change_gates:
            n = int(self.rng.integers(1, min(3, self.k - 1) + 1))
            for j in self.rng.choice(order[:-1], n, replace=False):
                gates[j] = float(self.rng.choice(self.grids[j]))
        return evaluate(self.d, order, gates)

    def improve(self, plan):
        # Retain the input even if the best reordering has an equal score.
        # Refine each proposed order before deciding whether to accept it.
        candidates = [plan, self.refine(plan)]
        if self.k <= DP_LIMIT:
            ranked = self.reorder_dp(plan)
            candidates.append(self.refine(ranked))
        else:
            for move_id in range(LOCAL_MOVES):
                candidates.append(self.refine(self.move(plan, move_id % 2 == 1)))
        return min(candidates, key=lambda p: p.key)

    def log(self, start, step, state, best):
        # Preserve the original one-row-per-start search_history.csv format.
        row = {
            "start_id": start,
            "completed_passes": step,
            "correct_count": state.hits,
            "accuracy": state.hits / len(self.d.ids),
            "mean_cost": state.cost,
        }
        if step == 0:
            self.history.append(row)
        else:
            self.history[-1] = row

    def run(self, initial):
        # The first evaluation is exactly the original Stage III policy.
        best = initial
        self.log(0, 0, initial, initial)
        if self.k == 1:
            return best
        for start in range(EXTRA_STARTS + 1):
            state = initial if start == 0 else self.move(best, True)
            if start:
                best = min(best, state, key=lambda p: p.key)
                self.log(start, 0, state, best)
            for step in range(1, MAX_ROUNDS + 1):
                trial = self.improve(state)
                best = min(best, trial, key=lambda p: p.key)
                self.log(start, step, trial, best)
                if trial.key >= state.key:
                    break
                state = trial
        require(best.key <= initial.key, "Warm-start protection failed.")
        return best


def fit_joint_policy(
    output_dir, group_id, predictor, frame, stage2_models, confidence, labels, costs
):
    """Compute the old Stage III solution, then optimize its order and gates."""
    seed = deterministic_seed(group_id, predictor)
    warm_gates, warm_metrics, warm_stop, history = optimize_thresholds_max_accuracy(
        confidence, labels, costs, N_RESTARTS, MAX_PASSES, seed
    )
    count = len(stage2_models)
    require(len(set(stage2_models)) == count and count > 0, "Invalid Stage II model set.")
    require(confidence.shape == labels.shape == costs.shape == (len(frame), count),
            "Stage II model columns and validation matrices do not match.")
    data = JointData(
        tuple(stage2_models), frame[ID_COLUMN].to_numpy(), confidence, labels, costs
    )
    initial = evaluate(data, range(count), [*warm_gates, REJECT])
    require(initial.key == threshold_rank_key(
        warm_metrics["validation_correct_count"], warm_metrics["validation_mean_cost"]
    ), "Stage III warm-start replay failed.")
    joint_key = f"{JOINT_SEED}/{DATASET_NAME}/{group_id}/{predictor}"
    joint_seed = int.from_bytes(hashlib.sha256(joint_key.encode()).digest()[:4], "little")
    search = JointSearch(data, joint_seed)
    best = search.run(initial)
    require(sorted(best.order) == list(range(count)), "Invalid joint permutation.")

    # In the old schema stop is a position, not an original model index.
    order = list(best.order)
    models = [stage2_models[j] for j in order]
    gates = np.asarray(best.thresholds()[:-1], dtype=np.float64)
    scores = confidence[:, order]
    y = labels[:, order]
    c = costs[:, order]
    hits, means, positions = simulate_thresholds_many(gates, scores, y, np.cumsum(c, axis=1))
    stop = positions[0]
    require(threshold_rank_key(hits[0], means[0]) == best.key <= initial.key,
            "The exported policy failed validation replay or warm-start protection.")
    if best == initial:
        require(np.array_equal(stop, warm_stop), "Initial policy exit positions changed.")

    # First retain the fixed-order starts, then append one row per joint start.
    offset = len(history)
    for row in search.history:
        history.append({**row, "start_id": offset + row["start_id"]})
    validation_metrics = {
        "validation_accuracy": float(hits[0] / len(frame)),
        "validation_correct_count": int(hits[0]),
        "validation_mean_cost": float(means[0]),
        "validation_total_cost": float(means[0] * len(frame)),
        "validation_mean_model_calls": float((stop + 1).mean()),
        "exact_global_optimum_guaranteed": count <= 2,
        "joint_seed": joint_seed,
    }
    metrics, policy = save_threshold_policy(
        output_dir=output_dir, group_id=group_id, predictor=predictor,
        frame=frame, models=models, confidence=scores, labels=y, costs=c,
        thresholds=gates, validation_metrics=validation_metrics, stop=stop,
        history=history, validation_file=VALIDATION_FILE,
    )
    return metrics, policy, validation_metrics


def save_threshold_policy(
    output_dir: Path,
    group_id: str,
    predictor: str,
    frame: pd.DataFrame,
    models: list[str],
    confidence: np.ndarray,
    labels: np.ndarray,
    costs: np.ndarray,
    thresholds: np.ndarray,
    validation_metrics: dict,
    stop: np.ndarray,
    history: list[dict],
    validation_file: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_count, model_count = labels.shape
    rows = np.arange(sample_count)
    cumulative_cost = np.cumsum(costs, axis=1)
    returned_correct = labels[rows, stop]
    returned_cost = cumulative_cost[rows, stop]
    returned_confidence = confidence[rows, stop]
    oracle_accuracy = float(labels.astype(bool).any(axis=1).mean())

    threshold_values = list(thresholds) + [np.nan]
    threshold_table = pd.DataFrame({
        "stage": np.arange(1, model_count + 1),
        "model": models,
        "threshold": threshold_values,
        "stopping_rule": (
            ["confidence >= threshold"] * (model_count - 1)
            + ["forced_return"]
        ),
        "reached_sample_count": [
            int((stop >= stage).sum())
            for stage in range(model_count)
        ],
        "stopped_sample_count": [
            int((stop == stage).sum())
            for stage in range(model_count)
        ],
    })

    validation_details = pd.DataFrame({
        ID_COLUMN: frame[ID_COLUMN].astype(str).to_numpy(),
        SOURCE_DATASET_COLUMN: frame[SOURCE_DATASET_COLUMN].astype(str).to_numpy(),
        "stop_stage": stop + 1,
        "returned_model": [models[index] for index in stop],
        "returned_confidence": returned_confidence,
        "correct": returned_correct,
        "cumulative_cost": returned_cost,
        "model_call_count": stop + 1,
    })

    metrics = {
        "group_id": group_id,
        "group_size": model_count,
        "predictor": predictor,
        "status": "MAX_ACCURACY_SEARCH_RESULT",
        "sample_count": sample_count,
        "accuracy": float(returned_correct.mean()),
        "correct_count": int(returned_correct.sum()),
        "mean_cost": float(returned_cost.mean()),
        "total_cost": float(returned_cost.sum()),
        "mean_model_calls": float((stop + 1).mean()),
        "oracle_coverage_upper_bound": oracle_accuracy,
        "accuracy_gap_to_oracle": float(oracle_accuracy - returned_correct.mean()),
        "exact_global_optimum_guaranteed": bool(
            validation_metrics["exact_global_optimum_guaranteed"]
        ),
    }

    policy = {
        **metrics,
        "validation_input_file": str(validation_file),
        "model_order": models,
        "thresholds": [float(value) for value in thresholds] + [None],
        "stopping_rule": (
            "Return the current model answer when confidence >= threshold; "
            "otherwise continue. The final model is always returned."
        ),
        "objective": (
            "Maximize validation cascade accuracy. Among joint policies with "
            "equal validation accuracy, minimize mean cumulative model cost."
        ),
        "search_algorithm": (
            "Warm-started joint order and threshold optimization. "
            "Training oracle DP and fixed-order validation search initialize each policy. "
            f"Conditional subset DP up to {DP_LIMIT} models with a free penultimate gate. "
            f"Above that limit use {LOCAL_MOVES} local order moves. "
            f"Joint seed {validation_metrics['joint_seed']}, extra starts {EXTRA_STARTS}, "
            f"rounds per start {MAX_ROUNDS}, gate passes {GATE_PASSES}. "
            "History lists fixed-order starts followed by joint starts."
        ),
        "confidence_type": "raw uncalibrated confidence",
        "confidence_predictor_cost_included": False,
        "random_seed": RANDOM_SEED,
        "random_restarts": N_RESTARTS,
        "maximum_coordinate_search_passes": MAX_PASSES,
    }

    save_csv(threshold_table, output_dir / "thresholds.csv")
    save_csv(validation_details, output_dir / "validation_details.csv")
    save_csv(pd.DataFrame(history), output_dir / "search_history.csv")
    save_csv(pd.DataFrame([metrics]), output_dir / "summary.csv")

    (output_dir / "policy.json").write_text(
        json.dumps(policy, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    return metrics, policy


def run_stage3(
    stage3_dir: Path,
    validation_frame: pd.DataFrame,
    validation_labels_all: np.ndarray,
    validation_costs_all: np.ndarray,
    candidate_models: list[str],
    selected_indices: np.ndarray,
    ordered_models: list[str],
    order_indices: list[int],
    random_groups: list[dict],
    random_order_records: list[dict],
    confidence_cache: dict,
):
    stage3_dir.mkdir(parents=True, exist_ok=True)

    model_to_index = {
        model: index for index, model in enumerate(candidate_models)
    }
    main_policies = {}
    main_validation_metrics = {}
    main_threshold_records = []

    ordered_validation_labels = (
        validation_labels_all[:, selected_indices][:, order_indices]
    )
    ordered_validation_costs = (
        validation_costs_all[:, selected_indices][:, order_indices]
    )

    main_root = stage3_dir / "method2"
    main_root.mkdir(parents=True, exist_ok=True)

    for predictor in PREDICTORS:
        validation_conf = confidence_matrix(
            confidence_cache,
            predictor,
            "validation",
            ordered_models,
        )

        seed = deterministic_seed("method2", predictor)
        _, policy, validation_metrics = fit_joint_policy(
            main_root / predictor, "method2", predictor, validation_frame,
            ordered_models, validation_conf, ordered_validation_labels, ordered_validation_costs,
        )
        main_policies[predictor] = policy
        main_validation_metrics[predictor] = validation_metrics
        main_threshold_records.append({
            "dataset": DATASET_NAME,
            "method": "method2",
            "predictor": predictor,
            "model_count": len(ordered_models),
            "model_order": " -> ".join(policy["model_order"]),
            "threshold_vector": json.dumps(policy["thresholds"]),
            "validation_accuracy": validation_metrics["validation_accuracy"],
            "validation_mean_cost": validation_metrics["validation_mean_cost"],
            "validation_mean_model_calls": validation_metrics["validation_mean_model_calls"],
            "random_seed": seed,
            "restarts": N_RESTARTS,
            "max_passes": MAX_PASSES,
            "exact_global_optimum_guaranteed": validation_metrics[
                "exact_global_optimum_guaranteed"
            ],
        })

        print(
            f"Stage III method2/{predictor}: "
            f"validation_accuracy={validation_metrics['validation_accuracy']:.4%}, "
            f"mean_cost={validation_metrics['validation_mean_cost']:.10g}",
            flush=True,
        )

    save_csv(
        pd.DataFrame(main_threshold_records),
        stage3_dir / "stage3_threshold_vectors.csv",
    )
    save_csv(
        pd.DataFrame(main_threshold_records),
        stage3_dir / "summary_all_methods.csv",
    )

    random_root = stage3_dir / "random_150_groups"
    random_root.mkdir(parents=True, exist_ok=True)
    random_metrics = []
    random_failures = []
    random_policies = {}
    random_order_by_id = {
        row["group_id"]: row for row in random_order_records
    }

    for group_number, group in enumerate(random_groups, start=1):
        group_id = group["group_id"]
        order_record = random_order_by_id[group_id]
        ordered_group_models = [
            order_record[column]
            for column in sorted(
                [key for key in order_record if re.fullmatch(r"model_\d+", key)],
                key=lambda key: int(key.split("_")[1]),
            )
        ]
        indices = [model_to_index[model] for model in ordered_group_models]
        group_labels = validation_labels_all[:, indices]
        group_costs = validation_costs_all[:, indices]
        group_output = random_root / group_id
        group_output.mkdir(parents=True, exist_ok=True)

        group_rows = []
        for predictor in PREDICTORS:
            try:
                group_confidence = confidence_matrix(
                    confidence_cache,
                    predictor,
                    "validation",
                    ordered_group_models,
                )
                seed = deterministic_seed(group_id, predictor)
                metrics, policy, _ = fit_joint_policy(
                    group_output / predictor, group_id, predictor, validation_frame,
                    ordered_group_models, group_confidence, group_labels, group_costs,
                )
                random_policies[(group_id, predictor)] = policy
                metrics["stage2_optimal_order_id"] = order_record[
                    "exact_optimal_order_id"
                ]
                group_rows.append(metrics)
                random_metrics.append(metrics)

            except Exception as error:
                random_failures.append({
                    "group_id": group_id,
                    "predictor": predictor,
                    "error": str(error),
                })
                print(
                    f"Stage III failed for {group_id}/{predictor}: {error}",
                    flush=True,
                )
                traceback.print_exc()

        # Preserve the group-level Stage II reference. Each predictor has its
        # own final order in its policy.json and thresholds.csv.
        order_row = {
            "group_id": group_id,
            "group_size": len(ordered_group_models),
            "stage2_optimal_order_id": order_record["exact_optimal_order_id"],
        }
        order_row.update({
            f"model_{position}": model
            for position, model in enumerate(ordered_group_models, start=1)
        })
        save_csv(pd.DataFrame([order_row]), group_output / "model_order.csv")
        if group_rows:
            save_csv(pd.DataFrame(group_rows), group_output / "summary.csv")

        if group_number % 10 == 0:
            print(
                f"Stage III random groups: {group_number}/{len(random_groups)}",
                flush=True,
            )

    if random_metrics:
        random_summary = pd.DataFrame(random_metrics)
        save_csv(
            random_summary,
            random_root / "summary_all_random_groups.csv",
        )
        combined = pd.concat(
            [
                pd.DataFrame(main_threshold_records),
                random_summary,
            ],
            ignore_index=True,
            sort=False,
        )
        save_csv(
            combined,
            stage3_dir / "summary_all_methods_and_random_groups.csv",
        )

    if random_failures:
        save_csv(
            pd.DataFrame(random_failures),
            random_root / "errors.csv",
        )

    expected_random_runs = len(random_groups) * len(PREDICTORS)
    if len(random_metrics) != expected_random_runs:
        raise RuntimeError(
            f"Stage III completed {len(random_metrics)}/{expected_random_runs} "
            "random group/predictor optimizations. See errors.csv."
        )

    (stage3_dir / "run_metadata.json").write_text(
        json.dumps({
            "dataset": DATASET_NAME,
            "optimization_objective": (
                "Maximize validation accuracy; minimize mean cumulative cost "
                "only as a tie-breaker among equal-accuracy joint policies."
            ),
            "predictors": PREDICTORS,
            "method": "method2",
            "random_groups_enabled": True,
            "random_group_count": len(random_groups),
            "random_group_threshold_runs_expected": expected_random_runs,
            "random_group_threshold_runs_completed": len(random_metrics),
            "random_seed": RANDOM_SEED,
            "random_restarts": N_RESTARTS,
            "maximum_search_passes": MAX_PASSES,
            "confidence_type": "raw uncalibrated",
            "test_data_used": False,
            "global_optimum_guaranteed": False,
        }, indent=2),
        encoding="utf-8",
    )

    return {
        "main_policies": main_policies,
        "main_validation_metrics": main_validation_metrics,
        "random_metrics": random_metrics,
        "random_order_by_id": random_order_by_id,
        "random_policies": random_policies,
    }


# =============================================================================
# 7. TEST EVALUATION
# =============================================================================

def simulate_cascade(
    system_type: str,
    method: str,
    predictor: str,
    group_id: str | None,
    models: list[str],
    labels: np.ndarray,
    costs: np.ndarray,
    confidence: np.ndarray | None,
    thresholds: np.ndarray | None,
    frame: pd.DataFrame,
):
    sample_count, model_count = labels.shape

    if system_type == "oracle":
        stop = oracle_stop_indices(labels)
    else:
        if confidence is None or thresholds is None:
            raise ValueError("Confidence and thresholds are required for cascades.")
        stop = np.full(sample_count, model_count - 1, dtype=np.int32)
        for stage in range(model_count - 2, -1, -1):
            stop = np.where(
                confidence[:, stage] >= thresholds[stage],
                stage,
                stop,
            )

    rows = np.arange(sample_count)
    cumulative = np.cumsum(costs, axis=1)
    returned_correct = labels[rows, stop]
    returned_cost = cumulative[rows, stop]
    calls = stop + 1
    returned_models = [models[index] for index in stop]

    metrics = {
        "system_type": system_type,
        "dataset": DATASET_NAME,
        "method": method,
        "predictor": predictor,
        "random_group_id": group_id,
        "accuracy": float(returned_correct.mean()),
        "correct_count": int(returned_correct.sum()),
        "sample_count": int(sample_count),
        "mean_cost": float(returned_cost.mean()),
        "total_cost": float(returned_cost.sum()),
        "mean_model_calls": float(calls.mean()),
        "oracle_coverage": float(labels.astype(bool).any(axis=1).mean()),
        "model_count": int(model_count),
        "model_order": " -> ".join(models),
    }

    details = pd.DataFrame({
        ID_COLUMN: frame[ID_COLUMN].astype(str).to_numpy(),
        SOURCE_DATASET_COLUMN: frame[SOURCE_DATASET_COLUMN].astype(str).to_numpy(),
        "system_type": system_type,
        "method": method,
        "predictor": predictor,
        "random_group_id": group_id,
        "stop_stage": calls,
        "returned_model": returned_models,
        "returned_correct": returned_correct,
        "returned_confidence": (
            confidence[rows, stop] if confidence is not None else np.nan
        ),
        "cumulative_cost": returned_cost,
        "model_call_count": calls,
    })

    stage_rows = []
    for stage, model in enumerate(models):
        stage_rows.append({
            "system_type": system_type,
            "method": method,
            "predictor": predictor,
            "random_group_id": group_id,
            "stage": stage + 1,
            "model": model,
            "called_samples": int((stop >= stage).sum()),
            "stopped_samples": int((stop == stage).sum()),
        })

    return metrics, details, stage_rows


def select_single_model_baselines(
    train_labels: np.ndarray,
    train_costs: np.ndarray,
    candidate_models: list[str],
):
    train_accuracy = train_labels.mean(axis=0)
    train_mean_cost = train_costs.mean(axis=0)

    highest_accuracy_index = min(
        range(len(candidate_models)),
        key=lambda index: (
            -float(train_accuracy[index]),
            float(train_mean_cost[index]),
            candidate_models[index],
        ),
    )
    lowest_cost_index = min(
        range(len(candidate_models)),
        key=lambda index: (
            float(train_mean_cost[index]),
            -float(train_accuracy[index]),
            candidate_models[index],
        ),
    )

    records = []
    for index, model in enumerate(candidate_models):
        records.append({
            "model": model,
            "train_accuracy": float(train_accuracy[index]),
            "train_mean_cost": float(train_mean_cost[index]),
            "selected_as_highest_accuracy": int(index == highest_accuracy_index),
            "selected_as_lowest_cost": int(index == lowest_cost_index),
        })

    return (
        highest_accuracy_index,
        lowest_cost_index,
        pd.DataFrame(records),
    )


def evaluate_single_model_baseline(
    frame: pd.DataFrame,
    model: str,
    baseline_type: str,
    labels: np.ndarray,
    costs: np.ndarray,
):
    baseline_name = (
        "Highest-accuracy single model"
        if baseline_type == "highest_accuracy"
        else "Lowest-cost single model"
    )
    returned_correct = labels
    returned_cost = costs
    sample_count = len(labels)

    metrics = {
        "system_type": "single_model_baseline",
        "dataset": DATASET_NAME,
        "method": baseline_name,
        "predictor": baseline_type,
        "random_group_id": None,
        "accuracy": float(returned_correct.mean()),
        "correct_count": int(returned_correct.sum()),
        "sample_count": int(sample_count),
        "mean_cost": float(returned_cost.mean()),
        "total_cost": float(returned_cost.sum()),
        "mean_model_calls": 1.0,
        "oracle_coverage": float(returned_correct.mean()),
        "model_count": 1,
        "model_order": model,
    }

    details = pd.DataFrame({
        ID_COLUMN: frame[ID_COLUMN].astype(str).to_numpy(),
        SOURCE_DATASET_COLUMN: frame[SOURCE_DATASET_COLUMN].astype(str).to_numpy(),
        "system_type": "single_model_baseline",
        "method": baseline_name,
        "predictor": baseline_type,
        "random_group_id": None,
        "stop_stage": 1,
        "returned_model": model,
        "returned_correct": returned_correct,
        "returned_confidence": np.nan,
        "cumulative_cost": returned_cost,
        "model_call_count": 1,
    })

    return metrics, details


def setup_plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["axes.unicode_minus"] = False


def save_figure(fig, path_without_suffix: Path):
    import matplotlib.pyplot as plt

    for extension in FIGURE_FORMATS:
        fig.savefig(
            path_without_suffix.with_suffix(f".{extension}"),
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )
    plt.close(fig)


def draw_system_scatter(
    summary: pd.DataFrame,
    evaluation_dir: Path,
    include_random: bool,
):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(12, 8))

    if include_random:
        random_data = summary[
            summary["system_type"] == "random_confidence_cascade"
        ]
        positive_random = random_data[random_data["mean_cost"] > 0]
        if not positive_random.empty:
            ax.scatter(
                positive_random["accuracy"],
                positive_random["mean_cost"],
                marker="o",
                s=18 if KEEP_ORIGINAL_FIGURE_STYLE else 22,
                color="grey",
                alpha=0.25 if KEEP_ORIGINAL_FIGURE_STYLE else 0.28,
                edgecolors="none",
                zorder=1,
                label="Random combinations",
            )

    confidence = summary[
        summary["system_type"] == "confidence_cascade"
    ]
    for _, row in confidence.iterrows():
        ax.scatter(
            row["accuracy"],
            row["mean_cost"],
            marker="o" if KEEP_ORIGINAL_FIGURE_STYLE else "s",
            s=145,
            facecolors=PREDICTOR_COLORS[row["predictor"]],
            edgecolors="black",
            linewidths=0.75,
            zorder=4,
        )
        if ANNOTATE_MAIN_POINTS:
            ax.annotate(
                PREDICTOR_SHORT[row["predictor"]],
                (row["accuracy"], row["mean_cost"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

    oracle = summary[summary["system_type"] == "oracle"]
    for _, row in oracle.iterrows():
        ax.scatter(
            row["accuracy"],
            row["mean_cost"],
            marker="*",
            s=420,
            color="black",
            edgecolors="white",
            linewidths=0.8,
            zorder=8,
        )
        ax.annotate(
            "Oracle ideal" if KEEP_ORIGINAL_FIGURE_STYLE else "Oracle method2",
            (row["accuracy"], row["mean_cost"]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )

    baselines = summary[
        summary["system_type"] == "single_model_baseline"
    ]
    baseline_markers = {
        "lowest_cost": "X",
        "highest_accuracy": "P",
    }
    for _, row in baselines.iterrows():
        ax.scatter(
            row["accuracy"],
            row["mean_cost"],
            marker=baseline_markers[row["predictor"]],
            s=250 if KEEP_ORIGINAL_FIGURE_STYLE else 260,
            color="black",
            edgecolors="white",
            linewidths=0.8,
            zorder=9,
        )
        ax.annotate(
            row["method"],
            (row["accuracy"], row["mean_cost"]),
            xytext=(8, -15),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
        )

    positive = summary[
        np.isfinite(summary["mean_cost"])
        & (summary["mean_cost"] > 0)
    ]
    if positive.empty:
        raise ValueError("No positive costs are available for log-scale plotting.")

    if COST_AXIS_SCALE == "log":
        ax.set_yscale("log")
    else:
        ax.set_yscale("linear")

    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Test Accuracy")
    ax.set_ylabel(
        "Mean Cumulative Cost per Question"
        + (" (log scale)" if COST_AXIS_SCALE == "log" else "")
    )
    if KEEP_ORIGINAL_FIGURE_STYLE:
        ax.set_title(
            "Mixed 8-Dataset: Method 2 Cascade and Baseline Comparison"
            + (" with Random Groups" if include_random else "")
        )
    ax.grid(True, which="both", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    handles = [
        Line2D(
            [0], [0], marker="o", color=color, linestyle="None",
            markersize=8, label=predictor,
        )
        for predictor, color in PREDICTOR_COLORS.items()
    ]
    handles.extend([
        Line2D(
            [0], [0], marker="*", color="black", linestyle="None",
            markersize=13, label="Oracle ideal cascade",
        ),
        Line2D(
            [0], [0], marker="X", color="black", linestyle="None",
            markersize=9, label="Lowest-cost single model",
        ),
        Line2D(
            [0], [0], marker="P", color="black", linestyle="None",
            markersize=9, label="Highest-accuracy single model",
        ),
    ])
    if include_random:
        handles.append(
            Line2D(
                [0], [0], marker="o", color="grey", alpha=0.55,
                linestyle="None", markersize=6, label="Random combinations",
            )
        )

    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=8,
    )
    fig.subplots_adjust(right=0.76)

    filename = (
        "02_test_system_scatter_with_random"
        if include_random
        else "01_test_system_scatter_without_random"
    )
    save_figure(fig, evaluation_dir / filename)


def draw_method_vs_oracle(
    summary: pd.DataFrame,
    evaluation_dir: Path,
):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(10, 8))
    confidence = summary[
        summary["system_type"] == "confidence_cascade"
    ]
    oracle = summary[summary["system_type"] == "oracle"]

    for _, row in confidence.iterrows():
        ax.scatter(
            row["accuracy"],
            row["mean_cost"],
            marker="o" if KEEP_ORIGINAL_FIGURE_STYLE else "s",
            s=150 if KEEP_ORIGINAL_FIGURE_STYLE else 145,
            facecolors=PREDICTOR_COLORS[row["predictor"]],
            edgecolors="black",
            linewidths=0.8,
            zorder=4,
        )
        ax.annotate(
            PREDICTOR_SHORT[row["predictor"]],
            (row["accuracy"], row["mean_cost"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
        )

    for _, row in oracle.iterrows():
        ax.scatter(
            row["accuracy"],
            row["mean_cost"],
            marker="*",
            s=450,
            color="black",
            edgecolors="white",
            linewidths=0.8,
            zorder=8,
        )
        ax.annotate(
            "Oracle ideal" if KEEP_ORIGINAL_FIGURE_STYLE else "Oracle method2",
            (row["accuracy"], row["mean_cost"]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )

    if COST_AXIS_SCALE == "log":
        ax.set_yscale("log")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Test Accuracy")
    ax.set_ylabel("Mean Cumulative Cost per Question (log scale)")
    if KEEP_ORIGINAL_FIGURE_STYLE:
        ax.set_title("Method 2: Confidence Cascades vs. Oracle Ideal")
    ax.grid(True, which="both", linestyle="--", alpha=0.25)

    handles = [
        Line2D(
            [0], [0], marker="o", color=color, linestyle="None",
            markersize=8, label=predictor,
        )
        for predictor, color in PREDICTOR_COLORS.items()
    ]
    handles.append(
        Line2D(
            [0], [0], marker="*", color="black", linestyle="None",
            markersize=13, label="Oracle ideal cascade",
        )
    )
    ax.legend(handles=handles, loc="best", fontsize=8)

    fig.tight_layout()
    save_figure(fig, evaluation_dir / "03_methods_vs_oracle_ideal")


def replay_joint_policy(
    policy, predictor, group_id, stage2_models, model_to_index,
    test_labels, test_costs, confidence_cache, test_frame,
):
    """Replay the exact validation policy, including its own forced last model."""
    models = policy["model_order"]
    levels = policy["thresholds"]
    expected_group = "method2" if group_id is None else group_id
    require(policy["group_id"] == expected_group and policy["predictor"] == predictor,
            f"Wrong policy for {expected_group}/{predictor}.")
    require(len(models) == len(stage2_models) and set(models) == set(stage2_models),
            f"Stage I model set changed in {expected_group}/{predictor}.")
    require(len(levels) == len(models) and levels[-1] is None,
            f"Missing forced last model for {expected_group}/{predictor}.")
    thresholds = np.asarray(levels[:-1], dtype=np.float64)
    require(np.isfinite(thresholds).all() and
            ((thresholds >= 0) & (thresholds <= REJECT)).all(),
            f"Invalid thresholds for {expected_group}/{predictor}.")
    indices = [model_to_index[m] for m in models]
    return simulate_cascade(
        system_type="confidence_cascade" if group_id is None else "random_confidence_cascade",
        method=expected_group,
        predictor=predictor,
        group_id=group_id,
        models=models,
        labels=test_labels[:, indices],
        costs=test_costs[:, indices],
        confidence=confidence_matrix(confidence_cache, predictor, "test", models),
        thresholds=thresholds,
        frame=test_frame,
    )


def run_test_evaluation(
    evaluation_dir: Path,
    test_frame: pd.DataFrame,
    test_labels_all: np.ndarray,
    test_costs_all: np.ndarray,
    train_labels_all: np.ndarray,
    train_costs_all: np.ndarray,
    candidate_models: list[str],
    ordered_models: list[str],
    selected_indices: np.ndarray,
    order_indices: list[int],
    random_groups: list[dict],
    random_order_records: list[dict],
    main_policies: dict,
    random_policies: dict,
    confidence_cache: dict,
):
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    model_to_index = {
        model: index for index, model in enumerate(candidate_models)
    }
    test_ids = test_frame[ID_COLUMN].astype(str).to_numpy()

    # The oracle alone uses the original training DP order.
    main_indices = [model_to_index[model] for model in ordered_models]
    main_labels = test_labels_all[:, main_indices]
    main_costs = test_costs_all[:, main_indices]

    result_rows = []
    detail_frames = []
    stage_rows = []

    oracle_metrics, oracle_details, oracle_stages = simulate_cascade(
        system_type="oracle",
        method="method2",
        predictor="oracle",
        group_id=None,
        models=ordered_models,
        labels=main_labels,
        costs=main_costs,
        confidence=None,
        thresholds=None,
        frame=test_frame,
    )
    result_rows.append(oracle_metrics)
    detail_frames.append(oracle_details)
    stage_rows.extend(oracle_stages)

    for predictor in PREDICTORS:
        metrics, details, stages = replay_joint_policy(
            main_policies[predictor], predictor, None, ordered_models,
            model_to_index, test_labels_all, test_costs_all, confidence_cache, test_frame,
        )
        result_rows.append(metrics)
        detail_frames.append(details)
        stage_rows.extend(stages)

    # Select single-model baselines on Train only.
    highest_index, lowest_index, baseline_stats = select_single_model_baselines(
        train_labels_all,
        train_costs_all,
        candidate_models,
    )
    baseline_specs = [
        ("highest_accuracy", highest_index),
        ("lowest_cost", lowest_index),
    ]

    for baseline_type, model_index in baseline_specs:
        model = candidate_models[model_index]
        metrics, details = evaluate_single_model_baseline(
            frame=test_frame,
            model=model,
            baseline_type=baseline_type,
            labels=test_labels_all[:, model_index],
            costs=test_costs_all[:, model_index],
        )
        result_rows.append(metrics)
        detail_frames.append(details)

    baseline_stats["selected_for_baseline"] = (
        baseline_stats["selected_as_highest_accuracy"].astype(bool)
        | baseline_stats["selected_as_lowest_cost"].astype(bool)
    )
    save_csv(
        baseline_stats,
        evaluation_dir / "single_model_baseline_selection.csv",
    )

    # Random group test evaluation.
    random_order_by_id = {
        row["group_id"]: row for row in random_order_records
    }
    random_failures = []
    random_result_count = 0

    if INCLUDE_RANDOM_GROUPS_IN_TEST_EVALUATION:
        for group_number, group in enumerate(random_groups, start=1):
            group_id = group["group_id"]
            order_record = random_order_by_id[group_id]
            ordered_group_models = [
                order_record[column]
                for column in sorted(
                    [
                        key for key in order_record
                        if re.fullmatch(r"model_\d+", key)
                    ],
                    key=lambda key: int(key.split("_")[1]),
                )
            ]
            for predictor in PREDICTORS:
                try:
                    metrics, details, stages = replay_joint_policy(
                        random_policies[(group_id, predictor)], predictor, group_id,
                        ordered_group_models, model_to_index, test_labels_all,
                        test_costs_all, confidence_cache, test_frame,
                    )
                    metrics["stage2_optimal_order_id"] = order_record[
                        "exact_optimal_order_id"
                    ]
                    result_rows.append(metrics)
                    detail_frames.append(details)
                    stage_rows.extend(stages)
                    random_result_count += 1

                except Exception as error:
                    random_failures.append({
                        "group_id": group_id,
                        "predictor": predictor,
                        "error": str(error),
                    })
                    print(
                        f"Test evaluation failed for {group_id}/{predictor}: {error}",
                        flush=True,
                    )
                    traceback.print_exc()

            if group_number % 10 == 0:
                print(
                    f"Test-evaluated random groups: "
                    f"{group_number}/{len(random_groups)}",
                    flush=True,
                )

    if random_failures:
        save_csv(
            pd.DataFrame(random_failures),
            evaluation_dir / "random_group_errors.csv",
        )

    expected_random_results = (
        len(random_groups) * len(PREDICTORS)
        if INCLUDE_RANDOM_GROUPS_IN_TEST_EVALUATION
        else 0
    )
    if random_result_count != expected_random_results:
        raise RuntimeError(
            f"Expected {expected_random_results} random test results, "
            f"completed {random_result_count}. See random_group_errors.csv."
        )

    summary = pd.DataFrame(result_rows)
    details = pd.concat(detail_frames, ignore_index=True)
    stage_table = pd.DataFrame(stage_rows)

    expected_main = 1 + len(PREDICTORS) + 2
    actual_main = int(
        summary["system_type"].isin(
            ["oracle", "confidence_cascade", "single_model_baseline"]
        ).sum()
    )
    if actual_main != expected_main:
        raise RuntimeError(
            f"Expected {expected_main} main evaluation rows, found {actual_main}."
        )

    if INCLUDE_RANDOM_GROUPS_IN_TEST_EVALUATION:
        actual_random = int(
            (summary["system_type"] == "random_confidence_cascade").sum()
        )
        if actual_random != expected_random_results:
            raise RuntimeError(
                f"Expected {expected_random_results} random rows, found {actual_random}."
            )

    save_csv(summary, evaluation_dir / "test_summary.csv")
    save_csv(details, evaluation_dir / "test_per_sample_results.csv")
    save_csv(stage_table, evaluation_dir / "test_model_call_statistics.csv")

    run_metadata = {
        "dataset": DATASET_NAME,
        "train_file": str(TRAIN_FILE),
        "validation_file": str(VALIDATION_FILE),
        "test_file": str(TEST_FILE),
        "stage1_method": "method2",
        "stage1_selected_model_count": len(ordered_models),
        "stage2_method2_order": ordered_models,
        "stage2_random_group_count": len(random_groups),
        "stage2_permutation_exports": False,
        "stage3_predictors": PREDICTORS,
        "stage3_objective": (
            "Maximize validation accuracy; minimize mean cumulative cost "
            "only as a tie-breaker."
        ),
        "test_thresholds_reoptimized": False,
        "main_result_count": expected_main,
        "random_group_count": len(random_groups),
        "random_test_result_count": random_result_count,
        "cost_axis": COST_AXIS_SCALE,
        "thresholds_reoptimized_on_test": False,
    }
    (evaluation_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2),
        encoding="utf-8",
    )

    setup_plotting()
    draw_system_scatter(summary, evaluation_dir, include_random=False)
    if INCLUDE_RANDOM_GROUPS_IN_TEST_EVALUATION:
        draw_system_scatter(summary, evaluation_dir, include_random=True)
    draw_method_vs_oracle(summary, evaluation_dir)

    return summary, details, stage_table


# =============================================================================
# 8. MAIN PIPELINE
# =============================================================================

def main():
    limits = (MAX_ROUNDS, EXTRA_STARTS, GATE_PASSES, DP_LIMIT, LOCAL_MOVES)
    require(all(type(n) is int for n in limits) and EXTRA_STARTS >= 0
            and min(MAX_ROUNDS, GATE_PASSES, LOCAL_MOVES) >= 1 and 2 <= DP_LIMIT <= 16,
            "Invalid joint search limits. Use positive integers and 2 <= DP_LIMIT <= 16.")
    started = time.perf_counter()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    if CREATE_TIMESTAMPED_RUN_DIR:
        stage1_dir = STAGE1_ROOT / run_id
        stage2_dir = STAGE2_ROOT / run_id
        stage3_dir = STAGE3_ROOT / run_id
        evaluation_dir = EVALUATION_ROOT / f"test_evaluation_{run_id}"
        pipeline_metadata_dir = PIPELINE_METADATA_ROOT / f"run_{run_id}"
    else:
        stage1_dir = STAGE1_ROOT
        stage2_dir = STAGE2_ROOT
        stage3_dir = STAGE3_ROOT
        evaluation_dir = EVALUATION_ROOT / "test_evaluation_latest"
        pipeline_metadata_dir = PIPELINE_METADATA_ROOT

    print("=" * 96)
    print("Mixed_8Datasets: Stage I Method 2 + 150 Random Groups, Stage II, Stage III, Evaluation")
    print("=" * 96)
    print(f"Train: {TRAIN_FILE}")
    print(f"Validation: {VALIDATION_FILE}")
    print(f"Test: {TEST_FILE}")
    print(f"Confidence root: {CONFIDENCE_ROOT}")
    print(f"Run ID: {run_id}")

    # ---------------------------------------------------------------------
    # Load and validate mixed splits.
    # ---------------------------------------------------------------------
    train = read_dataset(TRAIN_FILE, "train")
    validation = read_dataset(VALIDATION_FILE, "validation")
    test = read_dataset(TEST_FILE, "test")

    candidate_models = get_candidate_models(train)
    validate_splits(train, validation, test, candidate_models)

    train_scores, train_labels, train_costs = load_score_and_cost_matrices(
        train, candidate_models, "train"
    )
    validation_scores, validation_labels, validation_costs = (
        load_score_and_cost_matrices(validation, candidate_models, "validation")
    )
    test_scores, test_labels, test_costs = load_score_and_cost_matrices(
        test, candidate_models, "test"
    )

    print(
        f"Split sizes: train={len(train):,}, validation={len(validation):,}, "
        f"test={len(test):,}",
        flush=True,
    )
    print(f"Candidate models: {len(candidate_models)}", flush=True)

    # ---------------------------------------------------------------------
    # Stage I: Method 2 and 150 random groups.
    # ---------------------------------------------------------------------
    selected_indices, selected_models, stage1_statistics, stage1_summary = (
        run_stage1_method2(
            train_scores,
            candidate_models,
            train_costs,
        )
    )
    random_groups = generate_random_groups(candidate_models)
    save_stage1_outputs(
        stage1_dir,
        train,
        selected_models,
        stage1_statistics,
        stage1_summary,
        random_groups,
    )

    print(
        f"Stage I Method 2 selected {len(selected_models)} models; "
        f"generated {len(random_groups)} random groups.",
        flush=True,
    )

    # ---------------------------------------------------------------------
    # Stage II: exact DP order for Method 2 and all random groups.
    # ---------------------------------------------------------------------
    stage2 = run_stage2(
        stage2_dir=stage2_dir,
        train_frame=train,
        train_labels_all=train_labels,
        train_costs_all=train_costs,
        candidate_models=candidate_models,
        selected_indices=selected_indices,
        selected_models=selected_models,
        random_groups=random_groups,
    )

    ordered_models = stage2["ordered_models"]
    order_indices = stage2["order_indices"]
    random_order_records = stage2["random_order_records"]

    print(
        f"Stage II Method 2 optimal order has {len(ordered_models)} models; "
        f"random optimal orders: {len(random_order_records)}.",
        flush=True,
    )

    # ---------------------------------------------------------------------
    # Preflight all six confidence predictors for all candidate models.
    # Both validation and test files are checked before threshold optimization.
    # ---------------------------------------------------------------------
    confidence_cache = load_all_confidence_predictions(
        validation_frame=validation,
        test_frame=test,
        candidate_models=candidate_models,
    )

    # ---------------------------------------------------------------------
    # Stage III: warm start, then jointly optimize every order and threshold on validation.
    # ---------------------------------------------------------------------
    stage3 = run_stage3(
        stage3_dir=stage3_dir,
        validation_frame=validation,
        validation_labels_all=validation_labels,
        validation_costs_all=validation_costs,
        candidate_models=candidate_models,
        selected_indices=selected_indices,
        ordered_models=ordered_models,
        order_indices=order_indices,
        random_groups=random_groups,
        random_order_records=random_order_records,
        confidence_cache=confidence_cache,
    )

    # ---------------------------------------------------------------------
    # Evaluation uses the frozen, predictor-specific orders and thresholds.
    # ---------------------------------------------------------------------
    test_summary, test_details, stage_statistics = run_test_evaluation(
        evaluation_dir=evaluation_dir,
        test_frame=test,
        test_labels_all=test_labels,
        test_costs_all=test_costs,
        train_labels_all=train_labels,
        train_costs_all=train_costs,
        candidate_models=candidate_models,
        ordered_models=ordered_models,
        selected_indices=selected_indices,
        order_indices=order_indices,
        random_groups=random_groups,
        random_order_records=random_order_records,
        main_policies=stage3["main_policies"],
        random_policies=stage3["random_policies"],
        confidence_cache=confidence_cache,
    )

    pipeline_metadata_dir.mkdir(parents=True, exist_ok=True)
    pipeline_metadata = {
        "dataset": DATASET_NAME,
        "run_id": run_id,
        "source_datasets": SOURCE_DATASETS,
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "candidate_model_count": len(candidate_models),
        "candidate_models": candidate_models,
        "stage1_method": "method2",
        "stage1_selected_models": selected_models,
        "random_group_count": len(random_groups),
        "random_group_size_distribution": RANDOM_GROUP_SIZES,
        "stage2_method2_order": ordered_models,
        "stage2_permutation_exports": False,
        "stage3_predictors": PREDICTORS,
        "stage3_random_threshold_runs": len(random_groups) * len(PREDICTORS),
        "evaluation_summary_rows": len(test_summary),
        "evaluation_per_sample_rows": len(test_details),
        "elapsed_seconds": time.perf_counter() - started,
        "stage_directories": {
            "stage1": str(stage1_dir),
            "stage2": str(stage2_dir),
            "stage3": str(stage3_dir),
            "evaluation": str(evaluation_dir),
        },
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    (pipeline_metadata_dir / "pipeline_run_metadata.json").write_text(
        json.dumps(pipeline_metadata, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\n" + "=" * 96)
    print("Mixed_8Datasets pipeline completed successfully.")
    print(f"Stage I selected models: {len(selected_models)}")
    print(f"Random groups: {len(random_groups)}")
    print(f"Stage II optimal orders: {1 + len(random_groups)}")
    print(f"Stage III threshold runs: {(1 + len(random_groups)) * len(PREDICTORS)}")
    print(f"Test summary rows: {len(test_summary)}")
    print(f"Elapsed seconds: {time.perf_counter() - started:.2f}")
    print(f"Stage I output: {stage1_dir.resolve()}")
    print(f"Stage II output: {stage2_dir.resolve()}")
    print(f"Stage III output: {stage3_dir.resolve()}")
    print(f"Evaluation output: {evaluation_dir.resolve()}")
    print("=" * 96)


if __name__ == "__main__":
    main()
