from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix, eye, hstack, vstack


# ============================================================
# USER CONFIGURATION
# ============================================================

# Input training dataset. Supported formats: CSV, XLSX, XLSM, XLS.
INPUT_FILE = Path(
    r"MM-LargeCascadeBench\dataset\cascade\SEEDBench2_Plus_train.csv"
)

# Worksheet name used only when INPUT_FILE is an Excel file.
SHEET_NAME = "Sheet1"

# Directory for CSV result files.
OUTPUT_DIR = Path(
    r"MM-LargeCascadeBench\code\stage I model_selection\SEEDBench2_Plus\method4"
)

# Model count constraints.
MIN_MODELS = 6
MAX_MODELS = 12

# Required joint answer coverage.
TARGET_COVERAGE = 0.90

# MILP solver settings.
TIME_LIMIT_SECONDS = 300
MIP_REL_GAP = 0.005

# Cost scaling factor for numerical stability.
COST_SCALE = 1_000_000

# Optional model whitelist. None means use every *_correct column.
# Example: SELECTABLE_MODELS = ["model_A", "model_B"]
SELECTABLE_MODELS = None

# Column names and file encoding.
ID_COLUMN = "dataset_idx"
CSV_ENCODING = "utf-8-sig"


# ============================================================
# 1. DATA LOADING AND VALIDATION
# ============================================================

def load_dataset(input_file: Path) -> pd.DataFrame:
    """Load a CSV or Excel dataset."""

    if not input_file.is_file():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    suffix = input_file.suffix.lower()

    if suffix == ".csv":
        frame = pd.read_csv(
            input_file,
            encoding=CSV_ENCODING,
            low_memory=False
        )
    elif suffix in {".xlsx", ".xlsm"}:
        frame = pd.read_excel(
            input_file,
            sheet_name=SHEET_NAME,
            engine="openpyxl"
        )
    elif suffix == ".xls":
        frame = pd.read_excel(
            input_file,
            sheet_name=SHEET_NAME
        )
    else:
        raise ValueError(
            f"Unsupported input format '{suffix}'. "
            "Use .csv, .xlsx, .xlsm, or .xls."
        )

    if frame.empty:
        raise ValueError("The input dataset is empty.")

    return frame


def parse_binary_column(series: pd.Series, column_name: str) -> np.ndarray:
    """Convert True/False or 1/0 labels into strict binary values."""

    values = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "1.0": 1,
        "0.0": 0
    }
    converted = values.map(mapping)

    if converted.isna().any():
        examples = series[converted.isna()].head(5).tolist()
        raise ValueError(
            f"Column '{column_name}' contains missing or invalid labels. "
            f"Only True/False or 1/0 are accepted. Examples: {examples}"
        )

    return converted.to_numpy(dtype=np.int8)


def parse_numeric_column(series: pd.Series, column_name: str) -> np.ndarray:
    """Convert numeric values and reject missing or invalid entries."""

    converted = pd.to_numeric(series, errors="coerce")
    values = converted.to_numpy(dtype=float)

    invalid = ~np.isfinite(values)
    if invalid.any():
        rows = (np.flatnonzero(invalid)[:10] + 2).tolist()
        raise ValueError(
            f"Column '{column_name}' contains missing or invalid values. "
            f"Example source row numbers: {rows}"
        )

    return values


def identify_models(frame: pd.DataFrame) -> list:
    """Identify candidate models from *_correct columns."""

    available = sorted(
        str(column)[:-len("_correct")]
        for column in frame.columns
        if str(column).endswith("_correct")
    )

    if SELECTABLE_MODELS is None:
        models = available
    else:
        missing = sorted(set(SELECTABLE_MODELS) - set(available))
        if missing:
            raise ValueError(f"Requested models were not found: {missing}")
        models = list(SELECTABLE_MODELS)

    if not models:
        raise ValueError("No model columns ending in '_correct' were found.")

    if MIN_MODELS < 1:
        raise ValueError("MIN_MODELS must be at least 1.")
    if MAX_MODELS < MIN_MODELS:
        raise ValueError("MAX_MODELS must be greater than or equal to MIN_MODELS.")
    if len(models) < MIN_MODELS:
        raise ValueError(
            f"Only {len(models)} candidate models are available, "
            f"but MIN_MODELS is {MIN_MODELS}."
        )
    if MAX_MODELS > len(models):
        raise ValueError(
            f"MAX_MODELS ({MAX_MODELS}) cannot exceed the number of "
            f"candidate models ({len(models)})."
        )

    return models


# ============================================================
# 2. BUILD MODEL PERFORMANCE MATRICES
# ============================================================

def build_model_statistics(frame: pd.DataFrame, model_names: list):
    """Build correctness, cost, and individual model statistics."""

    correctness_columns = []
    cost_columns = []

    for model in model_names:
        correct_column = f"{model}_correct"
        cost_column = f"{model}_cost"

        if correct_column not in frame.columns:
            raise ValueError(f"Missing correctness column: {correct_column}")
        if cost_column not in frame.columns:
            raise ValueError(f"Missing cost column: {cost_column}")

        correctness_columns.append(
            parse_binary_column(frame[correct_column], correct_column)
        )

        costs = parse_numeric_column(frame[cost_column], cost_column)
        if (costs < 0).any():
            raise ValueError(f"Cost column '{cost_column}' contains negative values.")
        cost_columns.append(costs)

    correctness = np.column_stack(correctness_columns).astype(np.int8)
    cost_matrix = np.column_stack(cost_columns).astype(float)

    average_costs = cost_matrix.mean(axis=0)
    accuracies = correctness.mean(axis=0)
    correct_counts = correctness.sum(axis=0)

    model_statistics = pd.DataFrame({
        "model": model_names,
        "accuracy": accuracies,
        "average_cost": average_costs,
        "correct_count": correct_counts,
        "sample_count": len(frame)
    })

    return correctness, average_costs, model_statistics


# ============================================================
# 3. BUILD THE MILP MODEL
# ============================================================

def build_optimization_problem(correctness: np.ndarray, average_costs: np.ndarray):
    """Build the minimum-cost MILP under a target coverage constraint."""

    n_questions, n_models = correctness.shape
    n_variables = n_models + n_questions

    # x[j] = 1 if model j is selected.
    # z[i] = 1 if question i is covered by at least one selected model.

    # Constraint 1: z[i] <= sum_j(correctness[i, j] * x[j]).
    coverage_matrix = hstack([
        -csr_matrix(correctness),
        eye(n_questions, format="csr")
    ], format="csr")

    # Constraint 2: select between MIN_MODELS and MAX_MODELS.
    count_matrix = csr_matrix(
        np.concatenate([
            np.ones(n_models),
            np.zeros(n_questions)
        ]).reshape(1, -1)
    )

    # Constraint 3: achieve the required number of covered questions.
    required_count = int(
        np.ceil(TARGET_COVERAGE * n_questions - 1e-12)
    )
    target_matrix = csr_matrix(
        np.concatenate([
            np.zeros(n_models),
            np.ones(n_questions)
        ]).reshape(1, -1)
    )

    constraint_matrix = vstack([
        coverage_matrix,
        count_matrix,
        target_matrix
    ], format="csr")

    lower_bounds = np.concatenate([
        np.full(n_questions, -np.inf),
        [MIN_MODELS, required_count]
    ])

    upper_bounds = np.concatenate([
        np.zeros(n_questions),
        [MAX_MODELS, np.inf]
    ])

    constraints = LinearConstraint(
        constraint_matrix,
        lower_bounds,
        upper_bounds
    )

    # Minimize the total average cost of the selected models.
    objective = np.concatenate([
        average_costs * COST_SCALE,
        np.zeros(n_questions)
    ])

    bounds = Bounds(
        np.zeros(n_variables),
        np.ones(n_variables)
    )

    integrality = np.ones(n_variables, dtype=int)

    return objective, constraints, bounds, integrality, required_count


# ============================================================
# 4. SOLVE THE MILP
# ============================================================

def solve_optimization(correctness, average_costs):
    objective, constraints, bounds, integrality, required_count = (
        build_optimization_problem(correctness, average_costs)
    )

    print("\nStarting minimum-cost optimization under the coverage constraint...")
    print(f"Target coverage: {TARGET_COVERAGE:.2%}")
    print(f"Required covered questions: {required_count:,}")

    start_time = time.perf_counter()

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={
            "time_limit": TIME_LIMIT_SECONDS,
            "mip_rel_gap": MIP_REL_GAP,
            "disp": True
        }
    )

    elapsed_time = time.perf_counter() - start_time

    print(f"Solver time: {elapsed_time:.2f} seconds")
    print(f"Solver status: {result.message}")

    if result.x is None:
        raise RuntimeError(
            "The solver did not find a feasible solution. "
            "Check the target coverage, model-count constraints, and time limit."
        )

    return result, required_count, elapsed_time


# ============================================================
# 5. BUILD RESULT TABLES
# ============================================================

def build_result_tables(
    frame,
    model_names,
    correctness,
    average_costs,
    model_statistics,
    result,
    required_count,
    elapsed_time
):
    n_questions = len(frame)
    n_models = len(model_names)

    selected_indices = np.where(result.x[:n_models] > 0.5)[0]
    selected_models = [model_names[i] for i in selected_indices]

    if not MIN_MODELS <= len(selected_models) <= MAX_MODELS:
        raise RuntimeError("The selected model count violates the configured constraints.")

    selected_correctness = correctness[:, selected_indices]
    covered_mask = selected_correctness.any(axis=1)

    covered_count = int(covered_mask.sum())
    actual_coverage = covered_count / n_questions
    total_cost = float(average_costs[selected_indices].sum())

    if covered_count < required_count:
        raise RuntimeError("The final solution does not satisfy the target coverage.")

    selected_statistics = model_statistics[
        model_statistics["model"].isin(selected_models)
    ].copy().sort_values("average_cost")

    question_data = {
        "question_number": np.arange(1, n_questions + 1),
        "covered": covered_mask.astype(int),
        "number_of_selected_models_correct": selected_correctness.sum(axis=1)
    }

    if ID_COLUMN in frame.columns:
        question_data[ID_COLUMN] = frame[ID_COLUMN].astype(str).to_numpy()

    question_results = pd.DataFrame(question_data)

    if ID_COLUMN in frame.columns:
        coverage_by_dataset = (
            question_results
            .groupby(ID_COLUMN, dropna=False)
            .agg(
                total_questions=("covered", "count"),
                covered_questions=("covered", "sum")
            )
            .reset_index()
        )
        coverage_by_dataset["coverage_rate"] = (
            coverage_by_dataset["covered_questions"]
            / coverage_by_dataset["total_questions"]
        )
    else:
        coverage_by_dataset = pd.DataFrame({
            "scope": ["entire_dataset"],
            "total_questions": [n_questions],
            "covered_questions": [covered_count],
            "coverage_rate": [actual_coverage]
        })

    summary = pd.DataFrame({
        "metric": [
            "candidate_model_count",
            "selected_model_count",
            "minimum_model_count",
            "maximum_model_count",
            "target_coverage",
            "actual_coverage",
            "total_question_count",
            "covered_question_count",
            "total_model_cost",
            "solver_time_seconds",
            "solver_status",
            "solver_message",
            "mip_gap"
        ],
        "value": [
            n_models,
            len(selected_models),
            MIN_MODELS,
            MAX_MODELS,
            TARGET_COVERAGE,
            actual_coverage,
            n_questions,
            covered_count,
            total_cost,
            elapsed_time,
            result.status,
            str(result.message),
            getattr(result, "mip_gap", np.nan)
        ]
    })

    return (
        selected_models,
        selected_statistics,
        model_statistics,
        question_results,
        coverage_by_dataset,
        summary
    )


# ============================================================
# 6. SAVE CSV OUTPUTS
# ============================================================

def save_outputs(
    output_dir,
    summary,
    selected_statistics,
    model_statistics,
    coverage_by_dataset,
    question_results
):
    output_dir.mkdir(parents=True, exist_ok=True)

    output_tables = {
        "summary.csv": summary,
        "selected_models.csv": selected_statistics,
        "all_model_statistics.csv": model_statistics,
        "coverage_by_dataset.csv": coverage_by_dataset,
        "question_level_coverage.csv": question_results
    }

    for filename, table in output_tables.items():
        output_path = output_dir / filename
        table.to_csv(
            output_path,
            index=False,
            encoding=CSV_ENCODING
        )
        print(f"Saved: {output_path}")


# ============================================================
# 7. MAIN FUNCTION
# ============================================================

def main():
    print("=" * 65)
    print("Method 4: Minimum Cost under a Coverage Constraint")
    print("=" * 65)

    frame = load_dataset(INPUT_FILE)
    model_names = identify_models(frame)

    if not 0 < TARGET_COVERAGE <= 1:
        raise ValueError("TARGET_COVERAGE must be in the interval (0, 1].")

    print(f"Input file: {INPUT_FILE}")
    print(f"Training questions: {len(frame):,}")
    print(f"Candidate models: {len(model_names)}")
    print(f"Model count range: {MIN_MODELS} to {MAX_MODELS}")
    print(f"Target coverage: {TARGET_COVERAGE:.2%}")

    correctness, average_costs, model_statistics = build_model_statistics(
        frame,
        model_names
    )

    print(f"Correctness matrix shape: {correctness.shape}")
    print("Model performance statistics generated.")

    result, required_count, elapsed_time = solve_optimization(
        correctness,
        average_costs
    )

    tables = build_result_tables(
        frame,
        model_names,
        correctness,
        average_costs,
        model_statistics,
        result,
        required_count,
        elapsed_time
    )

    (
        selected_models,
        selected_statistics,
        model_statistics,
        question_results,
        coverage_by_dataset,
        summary
    ) = tables

    selected_indices = [model_names.index(name) for name in selected_models]
    covered_count = int(question_results["covered"].sum())
    actual_coverage = covered_count / len(frame)
    total_cost = float(average_costs[selected_indices].sum())

    print("\n" + "=" * 65)
    print("Optimization Results")
    print("=" * 65)
    print(f"Selected model count: {len(selected_models)}")
    print("\nSelected models:")
    for model in selected_models:
        print(model)

    print(f"\nTarget coverage: {TARGET_COVERAGE:.2%}")
    print(f"Covered questions: {covered_count:,}/{len(frame):,}")
    print(f"Actual answer coverage: {actual_coverage:.4%}")
    print(f"Total model cost: {total_cost:.12g}")
    print(f"Solver reached configured tolerance: {result.success}")
    print(f"MIP gap: {getattr(result, 'mip_gap', np.nan)}")

    save_outputs(
        OUTPUT_DIR,
        summary,
        selected_statistics,
        model_statistics,
        coverage_by_dataset,
        question_results
    )

    print(f"\nAll CSV results saved to: {OUTPUT_DIR.resolve()}")

    if not result.success:
        print(
            "Warning: The solver returned a feasible solution but did not "
            "prove optimality within the configured tolerance."
        )


if __name__ == "__main__":
    main()
