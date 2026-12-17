"""Build dataset-by-model-count tables using the Stage I coverage objective.

For every dataset and every requested model count, independently select exactly
k models. First maximize the number of questions answered correctly by at least
one selected model. Then minimize the average total cost of calling all selected
models, subject to preserving that maximum coverage.

Only training CSV files are used. This script does not train predictors, choose
cascade orders, optimize confidence thresholds, or evaluate test-set policies.

Dependencies: numpy, pandas, scipy, matplotlib.
Run: python stage1_model_count_tables.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack


# ============================================================================
# 1. USER CONFIGURATION
# ============================================================================

# Replace each path with its corresponding training CSV file.
# Relative paths are resolved from the current working directory.
# Windows example: Path(r"D:\your_project\dataset\MathVision_train.csv")
INPUT_FILES = {
    "MathVision": Path(r"MM-LargeCascadeBench\dataset\cascade\MathVision_train.csv"),
    "SEEDBench2_Plus": Path(r"MM-LargeCascadeBench\dataset\cascade\SEEDBench2_Plus_train.csv"),
    "BLINK_val": Path(r"MM-LargeCascadeBench\dataset\cascade\BLINK_val_train.csv"),
    "WeMath": Path(r"MM-LargeCascadeBench\dataset\cascade\WeMath_train.csv"),
    "MMStar": Path(r"MM-LargeCascadeBench\dataset\cascade\MMStar_train.csv"),
    "OCRBench": Path(r"MM-LargeCascadeBench\dataset\cascade\OCRBench_train.csv"),
    "SimpleVQA": Path(r"MM-LargeCascadeBench\dataset\cascade\SimpleVQA_train.csv"),
    "MMMU_Pro_10c": Path(r"MM-LargeCascadeBench\dataset\cascade\MMMU_Pro_10c_train.csv"),
}

# Remove dataset names here to run a subset of the configured inputs.
DATASETS_TO_RUN = list(INPUT_FILES)
MODEL_COUNTS = list(range(1, 9))

OUTPUT_DIR = Path(r"MM-LargeCascadeBench\code\experiment cascade_system_with_different_quantity")
CREATE_RUN_SUBDIRECTORY = True

ID_COLUMN = "dataset_idx"
CORRECT_SUFFIX = "_correct"
COST_SUFFIX = "_cost"
INPUT_ENCODING = "utf-8-sig"
OUTPUT_ENCODING = "utf-8-sig"

# None includes every model with a *_correct column and requires its *_cost
# column. Alternatively, provide model names without either column suffix.
SELECTABLE_MODELS = None

# A limit applies separately to each of the two optimization phases.
# Set to None to allow the solver to run without a time limit.
SOLVER_TIME_LIMIT_SECONDS = 600.0
SHOW_SOLVER_LOG = False

# CSV files always retain unrounded numeric values. Figures display formatted
# values only. A table has no cost axis, so no logarithmic transform is applied.
SAVE_TABLE_FIGURES = True
FIGURE_FORMATS = ("png", "pdf", "svg")
FIGURE_DPI = 300
ACCURACY_DECIMALS = 2
COST_SIGNIFICANT_DIGITS = 4


# ============================================================================
# 2. INPUT VALIDATION AND LOADING
# ============================================================================

@dataclass
class DatasetData:
    name: str
    path: Path
    sample_count: int
    models: list[str]
    correct: np.ndarray
    mean_costs: np.ndarray
    input_sha256: str


class OptimizationNotProven(RuntimeError):
    def __init__(self, message: str, records: list[dict]):
        super().__init__(message)
        self.records = records


def validate_configuration() -> None:
    if not DATASETS_TO_RUN or len(set(DATASETS_TO_RUN)) != len(DATASETS_TO_RUN):
        raise ValueError("DATASETS_TO_RUN must contain distinct dataset names.")
    if not MODEL_COUNTS or any(type(k) is not int or k < 1 for k in MODEL_COUNTS):
        raise ValueError("MODEL_COUNTS must contain positive integers.")
    if MODEL_COUNTS != sorted(set(MODEL_COUNTS)):
        raise ValueError("MODEL_COUNTS must be distinct and sorted.")
    unknown = set(DATASETS_TO_RUN) - set(INPUT_FILES)
    if unknown:
        raise ValueError(f"Missing input configuration for: {sorted(unknown)}")
    if SELECTABLE_MODELS is not None:
        if not SELECTABLE_MODELS or len(set(SELECTABLE_MODELS)) != len(SELECTABLE_MODELS):
            raise ValueError("SELECTABLE_MODELS must contain distinct model names.")
    if SOLVER_TIME_LIMIT_SECONDS is not None:
        limit = float(SOLVER_TIME_LIMIT_SECONDS)
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("SOLVER_TIME_LIMIT_SECONDS must be positive or None.")
    if not set(FIGURE_FORMATS).issubset({"png", "pdf", "svg"}):
        raise ValueError("Supported figure formats are png, pdf, and svg.")
    missing = [str(INPUT_FILES[d]) for d in DATASETS_TO_RUN
               if not Path(INPUT_FILES[d]).expanduser().is_file()]
    if missing:
        raise FileNotFoundError("Training CSV files not found:\n" + "\n".join(missing))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_correct(series: pd.Series, column: str) -> np.ndarray:
    mapping = {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
    parsed = series.astype("string").str.strip().str.lower().map(mapping)
    if parsed.isna().any():
        examples = series[parsed.isna()].head(5).tolist()
        raise ValueError(f"Missing or nonbinary correctness labels in {column}: {examples}")
    return parsed.to_numpy(dtype=np.bool_)


def load_dataset(name: str, path: Path) -> DatasetData:
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV input file: {path}")
    with path.open("r", encoding=INPUT_ENCODING, newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(header) != len(set(header)):
        raise ValueError(f"Empty or duplicate CSV column names: {path}")
    if ID_COLUMN not in header:
        raise ValueError(f"Required ID column '{ID_COLUMN}' is missing: {path}")
    available = [column[:-len(CORRECT_SUFFIX)] for column in header
                 if column.endswith(CORRECT_SUFFIX)]
    models = sorted(available if SELECTABLE_MODELS is None else SELECTABLE_MODELS)
    if len(models) < max(MODEL_COUNTS):
        raise ValueError(f"{name}: found {len(models)} candidates; need at least {max(MODEL_COUNTS)}.")
    required = [ID_COLUMN] + [model + suffix for model in models
                              for suffix in (CORRECT_SUFFIX, COST_SUFFIX)]
    missing = sorted(set(required) - set(header))
    if missing:
        raise ValueError(f"{name}: required columns are missing: {missing}")

    # Read only the required columns. Question text, images, and model responses
    # are not needed for this Stage I summary.
    frame = pd.read_csv(path, usecols=required, dtype="string",
                        encoding=INPUT_ENCODING, keep_default_na=False)
    if frame.empty:
        raise ValueError(f"{name}: the training dataset is empty.")
    ids = frame[ID_COLUMN].str.strip()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{name}: sample IDs must be nonempty and unique.")
    correct = np.column_stack([parse_correct(frame[m + CORRECT_SUFFIX], m + CORRECT_SUFFIX)
                               for m in models])
    mean_costs = []
    for model in models:
        column = model + COST_SUFFIX
        costs = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError(f"{name}: {column} contains missing, nonnumeric, negative, or infinite costs.")
        mean_costs.append(float(np.mean(costs)))
    means = np.asarray(mean_costs, dtype=np.float64)
    if not np.isfinite(means).all() or not math.isfinite(math.fsum(means)):
        raise ValueError(f"{name}: cost values are too large for numeric optimization.")
    return DatasetData(name, path, len(frame), models, correct, means, file_sha256(path))


# ============================================================================
# 3. EXACT-CARDINALITY MAXIMUM COVERAGE AND COST TIE-BREAK
# ============================================================================

class CoverageProblem:
    def __init__(self, data: DatasetData):
        self.data = data
        self.model_count = len(data.models)

        # Merge identical correctness rows while preserving their multiplicities.
        # Keep every model column, including identical or entirely wrong models.
        patterns, weights = np.unique(data.correct, axis=0, return_counts=True)
        nonzero = patterns.any(axis=1)
        patterns = patterns[nonzero]
        self.weights = weights[nonzero].astype(np.float64)
        self.pattern_count = len(patterns)
        m, p = self.model_count, self.pattern_count

        coverage = hstack([-csr_matrix(patterns, dtype=np.float64), eye(p)], format="csr")
        cardinality = csr_matrix(np.r_[np.ones(m), np.zeros(p)].reshape(1, -1))
        self.base_matrix = vstack([coverage, cardinality], format="csr")
        self.weight_row = csr_matrix(np.r_[np.zeros(m), self.weights].reshape(1, -1))
        self.bounds = Bounds(np.zeros(m + p), np.ones(m + p))

        # Model selections are binary. Coverage variables can be continuous:
        # maximizing their positive weighted sum makes every covered row equal 1.
        self.integrality = np.r_[np.ones(m, dtype=np.int32), np.zeros(p, dtype=np.int32)]

    def solve_phase(self, k: int, phase: str, optimum_count: int | None = None):
        m, p = self.model_count, self.pattern_count
        lower = np.r_[np.full(p, -np.inf), float(k)]
        upper = np.r_[np.zeros(p), float(k)]
        matrix = self.base_matrix
        if phase == "coverage":
            objective = np.r_[np.zeros(m), -self.weights]
        else:
            # A common positive scale preserves the cost objective. Do not round
            # per-model costs or mix coverage and cost in one weighted objective.
            largest = float(np.max(self.data.mean_costs))
            cost_coefficients = (self.data.mean_costs / largest * 10000.0
                                 if largest > 0 else self.data.mean_costs.copy())
            objective = np.r_[cost_coefficients, np.zeros(p)]
            matrix = vstack([matrix, self.weight_row], format="csr")
            lower = np.r_[lower, float(optimum_count)]
            upper = np.r_[upper, float(optimum_count)]
        options = {"mip_rel_gap": 0.0, "presolve": True, "disp": SHOW_SOLVER_LOG}
        if SOLVER_TIME_LIMIT_SECONDS is not None:
            options["time_limit"] = float(SOLVER_TIME_LIMIT_SECONDS)
        started = time.perf_counter()
        result = milp(c=objective, integrality=self.integrality, bounds=self.bounds,
                      constraints=LinearConstraint(matrix, lower, upper), options=options)
        record = {
            "dataset": self.data.name, "model_count": k, "phase": phase,
            "solver_status": int(result.status), "solver_message": str(result.message),
            "solver_success": bool(result.success),
            "mip_gap": getattr(result, "mip_gap", None),
            "mip_dual_bound": getattr(result, "mip_dual_bound", None),
            "objective_value": getattr(result, "fun", None),
            "elapsed_seconds": time.perf_counter() - started,
        }
        return result, record

    def selection_from_result(self, result, k: int) -> list[int]:
        if result.x is None:
            raise ValueError("The solver did not return a model selection.")
        selections = np.asarray(result.x[:self.model_count], dtype=float)
        if (not np.isfinite(selections).all()
                or not np.allclose(selections, np.rint(selections), rtol=0, atol=1e-5)):
            raise ValueError("The solver returned a nonintegral model selection.")
        chosen = np.flatnonzero(selections > 0.5).tolist()
        if len(chosen) != k:
            raise ValueError(f"The solver returned {len(chosen)} models instead of {k}.")
        return chosen

    def select(self, k: int) -> tuple[list[int], list[dict]]:
        records = []
        first, record = self.solve_phase(k, "coverage")
        records.append(record)
        if first.status != 0:
            raise OptimizationNotProven(
                f"Maximum coverage was not proved for {self.data.name}, k={k}. "
                "Increase SOLVER_TIME_LIMIT_SECONDS or set it to None.", records)
        selected = self.selection_from_result(first, k)
        best_count = int(self.data.correct[:, selected].any(axis=1).sum())
        if first.fun is None or not math.isclose(-float(first.fun), best_count, abs_tol=1e-5, rel_tol=0):
            raise ValueError("Recomputed coverage does not match the optimization objective.")

        second, record = self.solve_phase(k, "cost_tiebreak", best_count)
        records.append(record)
        if second.status != 0:
            raise OptimizationNotProven(
                f"Maximum coverage was proved, but the minimum-cost tie-break was not "
                f"proved for {self.data.name}, k={k}. Increase the solver time limit.", records)
        chosen = self.selection_from_result(second, k)
        actual_count = int(self.data.correct[:, chosen].any(axis=1).sum())
        if actual_count != best_count:
            raise ValueError("The cost tie-break changed the certified coverage count.")
        return chosen, records


# ============================================================================
# 4. CSV EXPORT AND TABLE FIGURES
# ============================================================================

def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding=OUTPUT_ENCODING, float_format="%.17g")


def draw_table(frame: pd.DataFrame, metric: str, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    accuracy = metric == "accuracy"
    title = "Maximum Combination Accuracy" if accuracy else "Mean Combination Cost"
    subtitle = ("Training set | Correct if any selected model is correct"
                if accuracy else "Training set | All selected models called for every question")
    note = ("Each model count is optimized independently; cost breaks accuracy ties."
            if accuracy else "Same selected combinations as the accuracy table; original input cost units.")
    display = []
    for row in frame.itertuples(index=False, name=None):
        values = [str(row[0])]
        for value in row[1:]:
            if pd.isna(value):
                text = "N/A"
            elif accuracy:
                text = f"{float(value):.{ACCURACY_DECIMALS}f}%"
            else:
                text = f"{float(value):.{COST_SIGNIFICANT_DIGITS - 1}e}"
            values.append(text)
        display.append(values)
    count = len(frame.columns) - 1
    fig, ax = plt.subplots(figsize=(3.4 + 1.16 * count, 2.0 + 0.34 * len(frame)))
    fig.patch.set_facecolor("white")
    ax.axis("off")
    ax.set_position([0.025, 0.145, 0.95, 0.62])
    table = ax.table(cellText=display, colLabels=["Dataset"] + [str(k) for k in MODEL_COUNTS],
                     cellLoc="center", colLoc="center", bbox=[0, 0, 1, 1],
                     colWidths=[0.24] + [0.76 / count] * count)
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#D7DFE7")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#23455F")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F1F5F8" if r % 2 == 0 else "white")
            if c == 0:
                cell.set_text_props(ha="left", weight="medium")
                cell.PAD = 0.08
    fig.text(0.5, 0.94, title, ha="center", fontsize=18, weight="bold", color="#183447")
    fig.text(0.5, 0.866, subtitle, ha="center", fontsize=10.5, color="#41576A")
    fig.text(0.5, 0.802, "Number of selected models", ha="center", fontsize=10, color="#41576A")
    fig.text(0.5, 0.07, note, ha="center", fontsize=9, color="#41576A")
    if frame.iloc[:, 1:].isna().any().any():
        fig.text(0.5, 0.025, "N/A: optimization failed or optimality was not proved. See errors.csv.",
                 ha="center", fontsize=9, color="#8A3434")
    basename = "accuracy_table" if accuracy else "mean_cost_table"
    for extension in FIGURE_FORMATS:
        fig.savefig(output_dir / f"{basename}.{extension}", dpi=FIGURE_DPI,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)


def export_results(output_dir: Path, summaries: list[dict], members: list[dict],
                   solver_records: list[dict], errors: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = {(row["dataset"], row["model_count"]): row for row in summaries}
    accuracy_rows, cost_rows = [], []
    for dataset in DATASETS_TO_RUN:
        accuracy_row, cost_row = {"dataset": dataset}, {"dataset": dataset}
        for k in MODEL_COUNTS:
            row = records.get((dataset, k))
            accuracy_row[str(k)] = row["combination_accuracy_percent"] if row else np.nan
            cost_row[str(k)] = row["mean_total_cost"] if row else np.nan
        accuracy_rows.append(accuracy_row)
        cost_rows.append(cost_row)
    accuracy_table, cost_table = pd.DataFrame(accuracy_rows), pd.DataFrame(cost_rows)
    save_csv(accuracy_table, output_dir / "accuracy_table.csv")
    save_csv(cost_table, output_dir / "mean_cost_table.csv")
    summary_columns = ["dataset", "model_count", "sample_count", "candidate_model_count",
                       "covered_sample_count", "combination_accuracy", "combination_accuracy_percent",
                       "mean_total_cost", "coverage_optimal", "cost_tiebreak_optimal",
                       "selected_models_json"]
    member_columns = ["dataset", "model_count", "model_name", "individual_accuracy",
                      "individual_mean_cost"]
    solver_columns = ["dataset", "model_count", "phase", "solver_status", "solver_message",
                      "solver_success", "mip_gap", "mip_dual_bound", "objective_value", "elapsed_seconds"]
    save_csv(pd.DataFrame(summaries, columns=summary_columns), output_dir / "selection_summary.csv")
    save_csv(pd.DataFrame(members, columns=member_columns), output_dir / "selected_models.csv")
    save_csv(pd.DataFrame(solver_records, columns=solver_columns), output_dir / "solver_status.csv")
    save_csv(pd.DataFrame(errors, columns=["dataset", "model_count", "error_type", "message"]),
             output_dir / "errors.csv")
    return accuracy_table, cost_table


# ============================================================================
# 5. MAIN ENTRY POINT
# ============================================================================

def main() -> int:
    validate_configuration()
    output_dir = Path(OUTPUT_DIR).expanduser().resolve()
    if CREATE_RUN_SUBDIRECTORY:
        output_dir /= "run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Stage I: Maximum Coverage by Model Count")
    print("Selection split: train")
    print("Cost: mean total cost of calling every selected model")
    print(f"Output directory: {output_dir}")

    summaries, members, solver_records, errors, input_records = [], [], [], [], []
    for dataset in DATASETS_TO_RUN:
        try:
            data = load_dataset(dataset, Path(INPUT_FILES[dataset]))
            problem = CoverageProblem(data)
            input_records.append({"dataset": dataset, "path": str(data.path),
                                  "sha256": data.input_sha256, "sample_count": data.sample_count,
                                  "candidate_models": data.models,
                                  "nonzero_correctness_patterns": problem.pattern_count})
        except Exception as exc:
            print(f"{dataset}: input validation failed: {exc}")
            errors.append({"dataset": dataset, "model_count": "", "error_type": type(exc).__name__,
                           "message": str(exc)})
            continue

        print(f"\n{dataset}: {data.sample_count:,} samples, {len(data.models)} candidate models")
        previous_covered_count = -1
        for k in MODEL_COUNTS:
            try:
                chosen, phase_records = problem.select(k)
                solver_records.extend(phase_records)
                covered_count = int(data.correct[:, chosen].any(axis=1).sum())
                if covered_count < previous_covered_count:
                    raise ValueError("Certified maximum coverage decreased as model count increased.")
                previous_covered_count = covered_count
                accuracy = covered_count / data.sample_count
                mean_cost = math.fsum(float(data.mean_costs[j]) for j in chosen)
                selected_names = [data.models[j] for j in chosen]
                summaries.append({
                    "dataset": dataset, "model_count": k, "sample_count": data.sample_count,
                    "candidate_model_count": len(data.models), "covered_sample_count": covered_count,
                    "combination_accuracy": accuracy, "combination_accuracy_percent": accuracy * 100,
                    "mean_total_cost": mean_cost, "coverage_optimal": True,
                    "cost_tiebreak_optimal": True,
                    "selected_models_json": json.dumps(selected_names, ensure_ascii=True),
                })
                members.extend({"dataset": dataset, "model_count": k, "model_name": data.models[j],
                                "individual_accuracy": float(data.correct[:, j].mean()),
                                "individual_mean_cost": float(data.mean_costs[j])} for j in chosen)
                print(f"  k={k}: accuracy={accuracy:.6%}, mean_cost={mean_cost:.10g}")
            except Exception as exc:
                if isinstance(exc, OptimizationNotProven):
                    solver_records.extend(exc.records)
                errors.append({"dataset": dataset, "model_count": k,
                               "error_type": type(exc).__name__, "message": str(exc)})
                print(f"  k={k}: FAILED: {exc}")
            # Preserve completed cells after every optimization, including failures.
            export_results(output_dir, summaries, members, solver_records, errors)

    accuracy_table, cost_table = export_results(output_dir, summaries, members, solver_records, errors)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_split": "train", "reported_split": "train", "model_counts": MODEL_COUNTS,
        "accuracy_definition": "Fraction of all samples with at least one correct selected model.",
        "accuracy_table_unit": "percent", "selection_summary_accuracy_unit": "fraction",
        "cost_definition": "Mean over all samples of the sum of all selected model call costs.",
        "cost_unit": "Unchanged from the input CSV files.",
        "selection_objectives": ["maximum covered sample count", "minimum mean total all-model cost"],
        "model_list_semantics": "Unordered subset displayed alphabetically, not a cascade execution order.",
        "optimality_requirement": "Both MILP phases must return status 0; floating-point solver tolerances apply.",
        "mip_rel_gap": 0.0, "solver_time_limit_seconds_per_phase": SOLVER_TIME_LIMIT_SECONDS,
        "requested_cells": len(DATASETS_TO_RUN) * len(MODEL_COUNTS),
        "completed_cells": len(summaries), "error_count": len(errors), "inputs": input_records,
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "pandas_version": pd.__version__, "scipy_version": scipy.__version__,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=True),
                                                 encoding="utf-8")
    if SAVE_TABLE_FIGURES:
        draw_table(accuracy_table, "accuracy", output_dir)
        draw_table(cost_table, "cost", output_dir)
    print("\nAccuracy table (percent):")
    print(accuracy_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nMean total cost table:")
    print(cost_table.to_string(index=False, float_format=lambda x: f"{x:.8g}"))
    print(f"\nCompleted cells: {len(summaries)}/{len(DATASETS_TO_RUN) * len(MODEL_COUNTS)}")
    print(f"Saved results to: {output_dir}")
    if errors:
        print("Some cells were not completed. Review errors.csv and solver_status.csv.")
        return 1
    print("All requested combinations were solved successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
