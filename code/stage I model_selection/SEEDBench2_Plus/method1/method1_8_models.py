from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix, hstack, vstack, eye

# ============================================================
# USER CONFIGURATION
# ============================================================

INPUT_FILE = Path(r"MM-LargeCascadeBench_test\dataset\cascade\SEEDBench2_Plus_train.csv")
OUTPUT_DIR = Path(r"MM-LargeCascadeBench_test\code\stage I model_selection\SEEDBench2_Plus\method1")
SHEET_NAME = "Sheet1"                 # Used only for Excel input files
N_MODELS_TO_SELECT = 8
TIME_LIMIT_SECONDS = 600
MIP_REL_GAP = 0.0
ID_COLUMN = "dataset_idx"
CSV_ENCODING = "utf-8-sig"

# None selects every *_correct column. Or provide model names explicitly.
SELECTABLE_MODELS = None


def load_data(path):
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding=CSV_ENCODING, low_memory=False)
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, sheet_name=SHEET_NAME)
    else:
        raise ValueError("INPUT_FILE must be a CSV or Excel file.")
    if df.empty:
        raise ValueError("The input dataset is empty.")
    return df


def parse_binary_labels(series, column):
    values = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": 1, "false": 0, "1": 1, "0": 0,
        "1.0": 1, "0.0": 0
    }
    result = values.map(mapping)
    if result.isna().any():
        examples = series[result.isna()].head(5).tolist()
        raise ValueError(
            f"Invalid or missing labels in '{column}'. "
            f"Only True/False and 1/0 are accepted. Examples: {examples}"
        )
    return result.astype(np.int8)


def get_model_names(df):
    available = [
        str(c)[:-len("_correct")]
        for c in df.columns if str(c).endswith("_correct")
    ]
    if SELECTABLE_MODELS is None:
        names = available
    else:
        missing = sorted(set(SELECTABLE_MODELS) - set(available))
        if missing:
            raise ValueError(f"Requested model columns were not found: {missing}")
        names = list(SELECTABLE_MODELS)
    if len(names) < N_MODELS_TO_SELECT:
        raise ValueError(
            f"Only {len(names)} candidate models found; "
            f"{N_MODELS_TO_SELECT} are required."
        )
    return names


def greedy_max_coverage(A, k):
    n, m = A.shape
    covered = np.zeros(n, dtype=bool)
    selected = []
    remaining = set(range(m))
    for _ in range(k):
        best = max(
            sorted(remaining),
            key=lambda j: int((A[:, j].astype(bool) & ~covered).sum())
        )
        selected.append(best)
        covered |= A[:, best].astype(bool)
        remaining.remove(best)
    return selected, covered


def solve_milp(A, k):
    n, m = A.shape
    objective = np.concatenate([np.zeros(m), -np.ones(n)])

    coverage_matrix = hstack(
        [-csr_matrix(A), eye(n, format="csr")], format="csr"
    )
    selection_matrix = csr_matrix(
        np.concatenate([np.ones(m), np.zeros(n)]).reshape(1, -1)
    )
    matrix = vstack([coverage_matrix, selection_matrix], format="csr")

    lower = np.concatenate([np.full(n, -np.inf), [k]])
    upper = np.concatenate([np.zeros(n), [k]])

    return milp(
        c=objective,
        integrality=np.ones(m + n, dtype=int),
        bounds=Bounds(np.zeros(m + n), np.ones(m + n)),
        constraints=LinearConstraint(matrix, lower, upper),
        options={
            "time_limit": TIME_LIMIT_SECONDS,
            "mip_rel_gap": MIP_REL_GAP,
            "disp": True
        }
    )


def choose_solution(result, A, k, greedy_indices, greedy_covered):
    n, m = A.shape
    milp_indices = []
    milp_covered = np.zeros(n, dtype=bool)

    if result.x is not None:
        indices = np.where(result.x[:m] > 0.5)[0]
        if len(indices) == k:
            milp_indices = indices.tolist()
            milp_covered = A[:, milp_indices].any(axis=1)

    if len(milp_indices) == k and milp_covered.sum() >= greedy_covered.sum():
        indices, covered, method = milp_indices, milp_covered, "MILP"
    else:
        indices, covered, method = greedy_indices, greedy_covered, "Greedy"

    optimal = result.status == 0 and method == "MILP"
    return indices, covered, method, optimal


def make_output_tables(df, names, A, indices, covered,
                       greedy_covered, method, optimal, result):
    n, m = A.shape
    selected_names = [names[i] for i in indices]
    selected_A = A[:, indices]
    cover_counts = selected_A.sum(axis=1)

    unique_counts = (
        selected_A & (cover_counts[:, None] == 1)
    ).sum(axis=0)

    selected_stats = pd.DataFrame({
        "model_name": selected_names,
        "individual_correct_count": selected_A.sum(axis=0),
        "individual_accuracy": selected_A.mean(axis=0),
        "unique_coverage_count": unique_counts
    })

    all_stats = pd.DataFrame({
        "model_name": names,
        "correct_count": A.sum(axis=0),
        "individual_accuracy": A.mean(axis=0)
    }).sort_values("individual_accuracy", ascending=False)

    hit_names = []
    for i in range(n):
        hits = [
            selected_names[j] for j in range(len(selected_names))
            if selected_A[i, j] == 1
        ]
        hit_names.append("; ".join(hits))

    question_result = pd.DataFrame({
        "sample_number": np.arange(1, n + 1),
        "is_covered": covered.astype(int),
        "number_of_selected_models_correct": cover_counts,
        "correct_selected_models": hit_names
    })
    if ID_COLUMN in df.columns:
        question_result.insert(1, ID_COLUMN, df[ID_COLUMN].astype(str).to_numpy())

    covered_count = int(covered.sum())
    summary = pd.DataFrame({
        "metric": [
            "training_sample_count", "candidate_model_count",
            "selected_model_count", "covered_sample_count",
            "uncovered_sample_count", "maximum_answer_coverage",
            "greedy_covered_sample_count", "greedy_coverage_rate",
            "optimization_method", "proven_global_optimum",
            "solver_status", "solver_message", "mip_gap"
        ],
        "value": [
            n, m, len(selected_names), covered_count, n-covered_count,
            covered_count/n, int(greedy_covered.sum()),
            float(greedy_covered.mean()), method, optimal,
            result.status, str(result.message),
            getattr(result, "mip_gap", np.nan)
        ]
    })
    return summary, selected_stats, all_stats, question_result


def main():
    print("=" * 65)
    print("Method 1: Fixed-Number Maximum Coverage")
    print("=" * 65)

    df = load_data(INPUT_FILE)
    names = get_model_names(df)
    correct_columns = [f"{name}_correct" for name in names]

    A = np.column_stack([
        parse_binary_labels(df[column], column).to_numpy()
        for column in correct_columns
    ]).astype(np.int8)

    n, m = A.shape
    print(f"Input file: {INPUT_FILE}")
    print(f"Training samples: {n:,}")
    print(f"Candidate models: {m}")
    print(f"Models to select: {N_MODELS_TO_SELECT}")
    print(f"Correctness matrix shape: {A.shape}")

    greedy_indices, greedy_covered = greedy_max_coverage(A, N_MODELS_TO_SELECT)
    print(f"Greedy coverage: {greedy_covered.mean():.6f}")

    result = solve_milp(A, N_MODELS_TO_SELECT)
    indices, covered, method, optimal = choose_solution(
        result, A, N_MODELS_TO_SELECT, greedy_indices, greedy_covered
    )

    selected_names = [names[i] for i in indices]
    print("\nSelected models:")
    for i, name in enumerate(selected_names, 1):
        print(f"{i}. {name}")
    print(f"Covered samples: {int(covered.sum()):,}/{n:,}")
    print(f"Maximum answer coverage: {covered.mean():.6%}")
    print(f"Optimization method: {method}")
    print(f"Proven global optimum: {optimal}")

    tables = make_output_tables(
        df, names, A, indices, covered, greedy_covered, method, optimal, result
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_files = {
        "summary": OUTPUT_DIR / "summary.csv",
        "selected_models": OUTPUT_DIR / "selected_8_models.csv",
        "all_model_performance": OUTPUT_DIR / "all_model_performance.csv",
        "sample_coverage": OUTPUT_DIR / "sample_coverage.csv",
    }

    for table, output_path in zip(tables, output_files.values()):
        table.to_csv(
            output_path,
            index=False,
            encoding=CSV_ENCODING
        )
        print(f"Saved: {output_path}")

    print(f"\\nAll CSV results saved to: {OUTPUT_DIR.resolve()}")
    if not optimal:
        print(
            "Warning: Global optimality has not been proven. "
            "Check the solver status and MIP gap."
        )


if __name__ == "__main__":
    main()
