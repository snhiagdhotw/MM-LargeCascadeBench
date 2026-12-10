from pathlib import Path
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
    "MM-LargeCascadeBench\code\stage I model_selection\SEEDBench2_Plus\method3"
)

# Model selection constraints.
MIN_MODELS = 6
MAX_MODELS = 15

# Total cost budget. The unit must match the input *_cost columns.
COST_BUDGET = 0.00006

# MILP solver settings.
TIME_LIMIT_SECONDS = 600
MIP_REL_GAP = 0.0

# Optional model whitelist. None means use every *_correct column.
# Example: SELECTABLE_MODELS = ["model_A", "model_B"]
SELECTABLE_MODELS = None

# Input/output settings.
ID_COLUMN = "dataset_idx"
QUESTION_COLUMN = "question"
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
    """Convert a numeric column and reject missing or invalid values."""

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

    if len(models) < MIN_MODELS:
        raise ValueError(
            f"Only {len(models)} candidate models are available, "
            f"but MIN_MODELS is {MIN_MODELS}."
        )

    if MAX_MODELS < MIN_MODELS:
        raise ValueError("MAX_MODELS must be greater than or equal to MIN_MODELS.")

    return models


# ============================================================
# 2. BUILD MODEL PERFORMANCE MATRICES
# ============================================================

def build_matrices(frame: pd.DataFrame, model_names: list):
    """Build the binary correctness matrix and model cost statistics."""

    correctness_columns = []
    average_costs = []
    accuracies = []
    correct_counts = []

    for model in model_names:
        correct_column = f"{model}_correct"
        cost_column = f"{model}_cost"

        if correct_column not in frame.columns:
            raise ValueError(f"Missing correctness column: {correct_column}")
        if cost_column not in frame.columns:
            raise ValueError(f"Missing cost column: {cost_column}")

        correctness = parse_binary_column(
            frame[correct_column],
            correct_column
        )
        costs = parse_numeric_column(
            frame[cost_column],
            cost_column
        )

        if (costs < 0).any():
            raise ValueError(f"Cost column '{cost_column}' contains negative values.")

        correctness_columns.append(correctness)
        average_costs.append(float(costs.mean()))
        accuracies.append(float(correctness.mean()))
        correct_counts.append(int(correctness.sum()))

    matrix = np.column_stack(correctness_columns).astype(np.int8)
    average_costs = np.asarray(average_costs, dtype=float)
    accuracies = np.asarray(accuracies, dtype=float)

    model_statistics = pd.DataFrame({
        "model": model_names,
        "accuracy": accuracies,
        "average_cost": average_costs,
        "correct_count": correct_counts,
        "sample_count": len(frame)
    })

    return matrix, average_costs, model_statistics


# ============================================================
# 3. FEASIBILITY CHECK
# ============================================================

def validate_budget(average_costs: np.ndarray):
    """Check whether the budget can accommodate the minimum model count."""

    minimum_possible_cost = float(np.sort(average_costs)[:MIN_MODELS].sum())

    print(f"Minimum cost for {MIN_MODELS} models: {minimum_possible_cost:.12g}")
    print(f"Configured cost budget: {COST_BUDGET:.12g}")

    if COST_BUDGET < minimum_possible_cost - 1e-12:
        raise ValueError(
            "The configured cost budget is too low to select the minimum "
            "required number of models."
        )


# ============================================================
# 4. BUILD THE FIRST MILP: MAXIMUM COVERAGE UNDER COST BUDGET
# ============================================================

def build_first_milp(correctness: np.ndarray, average_costs: np.ndarray):
    """Build the maximum-coverage MILP with cost and model-count constraints."""

    n_questions, n_models = correctness.shape
    n_variables = n_models + n_questions

    # Maximize the number of covered questions.
    objective = np.concatenate([
        np.zeros(n_models),
        -np.ones(n_questions)
    ])

    # z_i <= sum_j(Y_ij * x_j)
    coverage_matrix = hstack([
        -csr_matrix(correctness),
        eye(n_questions, format="csr")
    ], format="csr")

    # Total selected model cost must not exceed the budget.
    cost_matrix = csr_matrix(
        np.concatenate([
            average_costs,
            np.zeros(n_questions)
        ]).reshape(1, -1)
    )

    # Select between MIN_MODELS and MAX_MODELS.
    count_matrix = csr_matrix(
        np.concatenate([
            np.ones(n_models),
            np.zeros(n_questions)
        ]).reshape(1, -1)
    )

    constraint_matrix = vstack([
        coverage_matrix,
        cost_matrix,
        count_matrix
    ], format="csr")

    lower_bounds = np.concatenate([
        np.full(n_questions, -np.inf),
        [-np.inf, MIN_MODELS]
    ])

    upper_bounds = np.concatenate([
        np.zeros(n_questions),
        [COST_BUDGET, MAX_MODELS]
    ])

    constraints = LinearConstraint(
        constraint_matrix,
        lower_bounds,
        upper_bounds
    )

    bounds = Bounds(
        np.zeros(n_variables),
        np.ones(n_variables)
    )

    integrality = np.ones(n_variables, dtype=int)

    return objective, constraints, bounds, integrality


# ============================================================
# 5. SOLVE THE FIRST MILP
# ============================================================

def solve_maximum_coverage(correctness, average_costs):
    objective, constraints, bounds, integrality = build_first_milp(
        correctness,
        average_costs
    )

    print("\nStarting Stage 1: maximize answer coverage...")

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

    if result.x is None:
        raise RuntimeError(
            "Stage 1 did not find a feasible solution. "
            "Check the cost budget, model-count constraints, and solver time limit. "
            f"Solver message: {result.message}"
        )

    if not result.success:
        print("Warning: Stage 1 returned a feasible solution without proving optimality.")
        print(result.message)

    n_models = correctness.shape[1]
    max_coverage = int(round(result.x[n_models:].sum()))

    print(f"Best coverage found in Stage 1: {max_coverage}")

    return result, max_coverage


# ============================================================
# 6. SOLVE THE SECOND MILP: MINIMUM COST AT MAXIMUM COVERAGE
# ============================================================

def solve_minimum_cost(
    first_result,
    max_coverage,
    correctness,
    average_costs
):
    """Minimize selected model cost while preserving Stage 1 coverage."""

    n_questions, n_models = correctness.shape
    n_variables = n_models + n_questions

    objective = np.concatenate([
        average_costs,
        np.zeros(n_questions)
    ])

    coverage_count_matrix = csr_matrix(
        np.concatenate([
            np.zeros(n_models),
            np.ones(n_questions)
        ]).reshape(1, -1)
    )

    # Rebuild the original constraints and append the maximum-coverage constraint.
    _, first_constraints, bounds, integrality = build_first_milp(
        correctness,
        average_costs
    )

    combined_matrix = vstack([
        first_constraints.A,
        coverage_count_matrix
    ], format="csr")

    combined_lower = np.concatenate([
        first_constraints.lb,
        [max_coverage]
    ])

    combined_upper = np.concatenate([
        first_constraints.ub,
        [np.inf]
    ])

    constraints = LinearConstraint(
        combined_matrix,
        combined_lower,
        combined_upper
    )

    if first_result.success:
        print("\nStarting Stage 2: minimize cost while preserving maximum coverage...")

        second_result = milp(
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

        if second_result.x is not None:
            if second_result.success:
                print("Stage 2 proved the minimum-cost solution.")
            else:
                print("Warning: Stage 2 found a feasible solution but did not prove optimality.")
                print(second_result.message)
            return second_result, second_result.success

        print("Stage 2 did not find a feasible solution. Using the Stage 1 solution.")
    else:
        print("Stage 1 did not prove optimality. Skipping Stage 2 to avoid claiming a proven maximum-coverage optimum.")

    return first_result, False


# ============================================================
# 7. BUILD RESULT TABLES
# ============================================================

def build_results(
    frame,
    model_names,
    correctness,
    average_costs,
    model_statistics,
    selected_indices,
    first_result,
    second_stage_optimal
):
    n_questions = len(frame)
    selected_models = [model_names[i] for i in selected_indices]

    selected_correctness = correctness[:, selected_indices]
    covered_mask = selected_correctness.any(axis=1)

    covered_count = int(covered_mask.sum())
    coverage_rate = covered_count / n_questions
    total_cost = float(average_costs[selected_indices].sum())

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

    if QUESTION_COLUMN in frame.columns:
        question_data[QUESTION_COLUMN] = frame[QUESTION_COLUMN].astype(str).to_numpy()

    question_results = pd.DataFrame(question_data)

    if ID_COLUMN in question_results.columns:
        first_columns = [ID_COLUMN, "question_number", "covered",
                         "number_of_selected_models_correct"]
        remaining = [c for c in question_results.columns if c not in first_columns]
        question_results = question_results[first_columns + remaining]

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
            "coverage_rate": [coverage_rate]
        })

    summary = pd.DataFrame({
        "metric": [
            "candidate_model_count",
            "selected_model_count",
            "minimum_model_count",
            "maximum_model_count",
            "cost_budget",
            "actual_combination_cost",
            "total_question_count",
            "covered_question_count",
            "answer_coverage_rate",
            "stage_1_proven_optimal",
            "stage_2_proven_optimal"
        ],
        "value": [
            len(model_names),
            len(selected_models),
            MIN_MODELS,
            MAX_MODELS,
            COST_BUDGET,
            total_cost,
            n_questions,
            covered_count,
            coverage_rate,
            bool(first_result.success),
            bool(second_stage_optimal)
        ]
    })

    return (
        selected_models,
        covered_mask,
        covered_count,
        coverage_rate,
        total_cost,
        selected_statistics,
        question_results,
        coverage_by_dataset,
        summary
    )


# ============================================================
# 8. SAVE CSV OUTPUTS
# ============================================================

def save_outputs(
    output_dir,
    model_statistics,
    selected_statistics,
    question_results,
    coverage_by_dataset,
    summary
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
# 9. MAIN FUNCTION
# ============================================================

def main():
    print("=" * 65)
    print("Method 3: Cost-Constrained Maximum Coverage")
    print("=" * 65)

    frame = load_dataset(INPUT_FILE)
    model_names = identify_models(frame)

    if MIN_MODELS < 1:
        raise ValueError("MIN_MODELS must be at least 1.")
    if MAX_MODELS > len(model_names):
        raise ValueError(
            f"MAX_MODELS ({MAX_MODELS}) cannot exceed the number of "
            f"candidate models ({len(model_names)})."
        )
    if COST_BUDGET < 0:
        raise ValueError("COST_BUDGET must be non-negative.")

    print(f"Input file: {INPUT_FILE}")
    print(f"Training questions: {len(frame):,}")
    print(f"Candidate models: {len(model_names)}")
    print(f"Model count range: {MIN_MODELS} to {MAX_MODELS}")
    print(f"Cost budget: {COST_BUDGET:.12g}")

    correctness, average_costs, model_statistics = build_matrices(
        frame,
        model_names
    )

    print(f"Correctness matrix shape: {correctness.shape}")

    validate_budget(average_costs)

    # Stage 1: maximize the number of covered questions under the budget.
    first_result, max_coverage = solve_maximum_coverage(
        correctness,
        average_costs
    )

    # Stage 2: minimize total selected cost while preserving Stage 1 coverage.
    final_result, second_stage_optimal = solve_minimum_cost(
        first_result,
        max_coverage,
        correctness,
        average_costs
    )

    selected_indices = np.where(
        final_result.x[:len(model_names)] > 0.5
    )[0]

    if not MIN_MODELS <= len(selected_indices) <= MAX_MODELS:
        raise RuntimeError(
            "The solver output violates the configured model-count constraints."
        )

    results = build_results(
        frame,
        model_names,
        correctness,
        average_costs,
        model_statistics,
        selected_indices,
        first_result,
        second_stage_optimal
    )

    (
        selected_models,
        covered_mask,
        covered_count,
        coverage_rate,
        total_cost,
        selected_statistics,
        question_results,
        coverage_by_dataset,
        summary
    ) = results

    print("\n" + "=" * 65)
    print("Optimization Results")
    print("=" * 65)
    print(f"Selected model count: {len(selected_models)}")
    print("\nSelected models:")
    for model in selected_models:
        print(model)

    print(f"\nCovered questions: {covered_count:,}")
    print(f"Total questions: {len(frame):,}")
    print(f"Answer coverage: {coverage_rate:.4%}")
    print(f"Total model cost: {total_cost:.12g}")
    print(f"Cost budget: {COST_BUDGET:.12g}")
    print(f"Stage 1 proven optimal: {first_result.success}")
    print(f"Stage 2 proven optimal: {second_stage_optimal}")

    # Verify the final solution respects the configured cost budget.
    if total_cost > COST_BUDGET + 1e-10:
        raise RuntimeError(
            "The final model combination exceeds the configured cost budget."
        )

    save_outputs(
        OUTPUT_DIR,
        model_statistics,
        selected_statistics,
        question_results,
        coverage_by_dataset,
        summary
    )

    print(f"\nAll CSV results saved to: {OUTPUT_DIR.resolve()}")

    if not first_result.success:
        print(
            "Warning: Stage 1 did not prove global maximum coverage. "
            "The reported solution is the best feasible solution returned."
        )
    if first_result.success and not second_stage_optimal:
        print(
            "Warning: Stage 2 did not prove global minimum cost. "
            "The Stage 1 feasible solution or the best Stage 2 feasible solution was retained."
        )


if __name__ == "__main__":
    main()
