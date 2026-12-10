from pathlib import Path
import math
import numpy as np
import pandas as pd


# ============================================================
# USER CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    r"MM-LargeCascadeBench\dataset\cascade\SEEDBench2_Plus_train.csv"
)

OUTPUT_DIR = Path(
    r"MM-LargeCascadeBench\code\stage I model_selection\SEEDBench2_Plus\random_model_combinations"
)

# Leave as None to generate 150 new random groups.
# Set this to random_group_members.csv to reuse the same groups
# when evaluating another split, such as validation or test.
RANDOM_GROUPS_FILE = None

# None uses all columns ending in "_correct".
SELECTABLE_MODELS = None

GROUP_SIZES = [8, 9, 10, 11, 12]
GROUPS_PER_SIZE = 30
RANDOM_SEED = 2026

CSV_ENCODING = "utf-8-sig"
CALCULATE_GROUP_COST = True


def load_dataset(path):
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, encoding=CSV_ENCODING, low_memory=False)
    elif suffix in {".xlsx", ".xlsm"}:
        df = pd.read_excel(path, engine="openpyxl")
    elif suffix == ".xls":
        df = pd.read_excel(path)
    else:
        raise ValueError("INPUT_FILE must be CSV, XLSX, XLSM, or XLS.")

    if df.empty:
        raise ValueError("The input dataset is empty.")
    return df


def identify_models(df):
    available = sorted(
        str(column)[:-len("_correct")]
        for column in df.columns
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
        raise ValueError("No '*_correct' columns were found.")

    if len(models) < max(GROUP_SIZES):
        raise ValueError(
            f"Only {len(models)} candidate models are available; "
            f"at least {max(GROUP_SIZES)} are required."
        )
    return models


def parse_binary(series, column):
    values = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": 1, "false": 0,
        "1": 1, "0": 0,
        "1.0": 1, "0.0": 0
    }
    parsed = values.map(mapping)

    if parsed.isna().any():
        examples = series[parsed.isna()].head(5).tolist()
        raise ValueError(
            f"Invalid or missing labels in '{column}'. "
            f"Expected True/False or 1/0. Examples: {examples}"
        )
    return parsed.to_numpy(dtype=np.int8)


def build_correctness_matrix(df, models):
    columns = []
    for model in models:
        column = f"{model}_correct"
        if column not in df.columns:
            raise ValueError(f"Missing correctness column: {column}")
        columns.append(parse_binary(df[column], column))

    matrix = np.column_stack(columns)
    if matrix.shape[0] == 0:
        raise ValueError("No samples are available.")
    return matrix


def calculate_average_costs(df, models):
    if not CALCULATE_GROUP_COST:
        return None

    cost_columns = [f"{model}_cost" for model in models]
    if not all(column in df.columns for column in cost_columns):
        print("Cost columns are incomplete; group cost statistics will be omitted.")
        return None

    costs = {}
    for model, column in zip(models, cost_columns):
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Cost column '{column}' contains invalid values.")
        if (values < 0).any():
            raise ValueError(f"Cost column '{column}' contains negative values.")
        costs[model] = float(values.mean())
    return costs


def generate_groups(models):
    rng = np.random.default_rng(RANDOM_SEED)
    groups = []

    for size in GROUP_SIZES:
        total_possible = math.comb(len(models), size)
        if total_possible < GROUPS_PER_SIZE:
            raise ValueError(
                f"Only {total_possible} unique groups are possible for size {size}; "
                f"{GROUPS_PER_SIZE} were requested."
            )

        chosen = set()
        while len(chosen) < GROUPS_PER_SIZE:
            indices = tuple(sorted(
                rng.choice(len(models), size=size, replace=False).tolist()
            ))
            chosen.add(indices)

        for number, indices in enumerate(sorted(chosen), start=1):
            groups.append({
                "group_id": f"k{size}_group_{number:02d}",
                "group_size": size,
                "models": [models[i] for i in indices]
            })
    return groups


def load_groups(path):
    if not path.is_file():
        raise FileNotFoundError(f"Random group file not found: {path}")

    df = pd.read_csv(path, encoding=CSV_ENCODING)
    required = {"group_id", "group_size", "model_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Random group file is missing columns: {sorted(missing)}")

    groups = []
    for group_id, part in df.groupby("group_id", sort=False):
        names = part["model_name"].astype(str).tolist()
        size_values = part["group_size"].unique()
        if len(size_values) != 1:
            raise ValueError(f"Inconsistent group_size values for {group_id}.")
        size = int(size_values[0])
        if len(names) != size or len(names) != len(set(names)):
            raise ValueError(f"Invalid model membership for {group_id}.")
        groups.append({
            "group_id": str(group_id),
            "group_size": size,
            "models": names
        })
    return groups


def validate_groups(groups, models):
    available = set(models)
    ids = set()

    for group in groups:
        if group["group_id"] in ids:
            raise ValueError(f"Duplicate group ID: {group['group_id']}")
        ids.add(group["group_id"])

        size = group["group_size"]
        names = group["models"]
        if size not in GROUP_SIZES or len(names) != size:
            raise ValueError(f"Invalid group size for {group['group_id']}.")
        unknown = set(names) - available
        if unknown:
            raise ValueError(
                f"{group['group_id']} contains unknown models: {sorted(unknown)}"
            )

    expected = {size: GROUPS_PER_SIZE for size in GROUP_SIZES}
    actual = pd.Series(
        [group["group_size"] for group in groups]
    ).value_counts().to_dict()

    if actual != expected:
        raise ValueError(f"Expected group counts {expected}, but found {actual}.")


def evaluate_groups(df, models, correctness, groups, average_costs):
    model_index = {name: i for i, name in enumerate(models)}
    result_rows = []
    member_rows = []

    for group in groups:
        names = group["models"]
        indices = [model_index[name] for name in names]

        covered = correctness[:, indices].any(axis=1)
        covered_count = int(covered.sum())

        row = {
            "group_id": group["group_id"],
            "group_size": group["group_size"],
            "sample_count": len(df),
            "covered_sample_count": covered_count,
            "uncovered_sample_count": len(df) - covered_count,
            "answer_coverage": float(covered.mean())
        }

        if average_costs is not None:
            row["sum_of_mean_model_costs"] = float(
                sum(average_costs[name] for name in names)
            )

        result_rows.append(row)

        for order, model in enumerate(names, start=1):
            member_rows.append({
                "group_id": group["group_id"],
                "group_size": group["group_size"],
                "model_order": order,
                "model_name": model
            })

    results = pd.DataFrame(result_rows)
    members = pd.DataFrame(member_rows)

    summary_rows = []
    for size in GROUP_SIZES:
        subset = results[results["group_size"] == size]
        values = subset["answer_coverage"]

        summary_rows.append({
            "group_size": size,
            "group_count": len(subset),
            "coverage_mean": float(values.mean()),
            "coverage_std": float(values.std(ddof=1)),
            "coverage_min": float(values.min()),
            "coverage_median": float(values.median()),
            "coverage_max": float(values.max()),
            "coverage_q25": float(values.quantile(0.25)),
            "coverage_q75": float(values.quantile(0.75))
        })

    return results, members, pd.DataFrame(summary_rows)


def main():
    print("=" * 70)
    print("Random Model Combination Baseline")
    print("=" * 70)

    if GROUPS_PER_SIZE < 1:
        raise ValueError("GROUPS_PER_SIZE must be at least 1.")
    if not GROUP_SIZES or len(GROUP_SIZES) != len(set(GROUP_SIZES)):
        raise ValueError("GROUP_SIZES must be a non-empty list of unique sizes.")
    if any(not isinstance(size, int) or size < 1 for size in GROUP_SIZES):
        raise ValueError("Every group size must be a positive integer.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(INPUT_FILE)
    models = identify_models(df)
    correctness = build_correctness_matrix(df, models)
    average_costs = calculate_average_costs(df, models)

    print(f"Input file: {INPUT_FILE}")
    print(f"Sample count: {len(df):,}")
    print(f"Candidate model count: {len(models)}")
    print(f"Group sizes: {GROUP_SIZES}")
    print(f"Groups per size: {GROUPS_PER_SIZE}")

    if RANDOM_GROUPS_FILE is None:
        groups = generate_groups(models)
        print(f"Generated {len(groups)} unique random groups.")
    else:
        groups = load_groups(RANDOM_GROUPS_FILE)
        print(f"Loaded {len(groups)} existing random groups.")

    validate_groups(groups, models)

    results, members, summary = evaluate_groups(
        df, models, correctness, groups, average_costs
    )

    outputs = {
        "random_group_results.csv": results,
        "random_group_members.csv": members,
        "random_group_summary.csv": summary
    }

    for filename, table in outputs.items():
        path = OUTPUT_DIR / filename
        table.to_csv(path, index=False, encoding=CSV_ENCODING)
        print(f"Saved: {path}")

    print("\nRandom group summary:")
    print(summary.to_string(index=False))
    print(f"\nTotal random groups: {len(results)}")
    print(f"Random seed: {RANDOM_SEED}")
    print("Completed successfully.")


if __name__ == "__main__":
    main()
