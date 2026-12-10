from pathlib import Path
import ast
import csv
import itertools
import json
import math
import random
import time

import numpy as np
import pandas as pd


# ============================================================
# USER CONFIGURATION
# ============================================================

# Input 1: raw training dataset with per-question correctness and cost.
RAW_DATA_FILE = Path(
    r"MM-LargeCascadeBench\dataset\cascade\SEEDBench2_Plus_train.csv"
)

# Inputs 2-5: selected model lists produced by Stage I methods.
# Set each MODEL_COLUMN explicitly if automatic detection is unsuitable.
METHOD_CONFIG = {
    "method1": {
        "file": Path(r"MM-LargeCascadeBench\code\stage I model_selection\SEEDBench2_Plus\method1\selected_8_models.csv"),
        "sheet": "Sheet1",
        "model_column": "model_name",
    },
    "method2": {
        "file": Path(r"MM-LargeCascadeBench\code\stage I model_selection\SEEDBench2_Plus\method2\final_selected_models.csv"),
        "sheet": "Sheet1",
        "model_column": "model",
    },
    "method3": {
        "file": Path(r"MM-LargeCascadeBench\code\stage I model_selection\SEEDBench2_Plus\method3\selected_models.csv"),
        "sheet": "Sheet1",
        "model_column": "model",
    },
    "method4": {
        "file": Path(r"MM-LargeCascadeBench\code\stage I model_selection\SEEDBench2_Plus\method4\selected_models.csv"),
        "sheet": "Sheet1",
        "model_column": "model",
    },
}

# Input 6: membership table for the 150 random model groups.
# Expected columns: group_id, group_size, model_name.
RANDOM_GROUPS_FILE = Path(
    r"MM-LargeCascadeBench\code\stage I model_selection\SEEDBench2_Plus\random_model_combinations\random_group_members.csv"
)

# Output root directory.
OUTPUT_DIR = Path(
    r"MM-LargeCascadeBench\code\stage II ordering_optimization\SEEDBench2_Plus"
)

# Raw data column names.
ID_COLUMN = "dataset_idx"
MODEL_COLUMN = "model"
CORRECT_COLUMN = "correct"
COST_COLUMN = "cost"

# For method1-method4:
# M <= 8: export all M! orders.
# M >= 9: export 100,000 unique orders, including the exact optimum.
SAMPLE_ORDER_COUNT = 100_000
RANDOM_SEED = 2026

# Exact subset dynamic programming limit.
MAX_EXACT_DP_MODELS = 20

# Number of orders evaluated at a time when writing question-level matrices.
ORDERS_PER_BATCH = 32

CSV_ENCODING = "utf-8-sig"


# ============================================================
# 1. GENERIC INPUT FUNCTIONS
# ============================================================

def read_table(path, sheet_name="Sheet1"):
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, encoding=CSV_ENCODING, low_memory=False)
    if suffix in {".xlsx", ".xlsm"}:
        return pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    if suffix == ".xls":
        return pd.read_excel(path, sheet_name=sheet_name)

    raise ValueError(f"Unsupported input format: {suffix}")


def parse_correct(value):
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"true", "1", "1.0"}:
            return True
        if value in {"false", "0", "0.0"}:
            return False
    if pd.notna(value) and value in (0, 1):
        return bool(value)
    raise ValueError(f"Correctness must be binary 0/1 or True/False: {value!r}")


def parse_record(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Model cell is not a dictionary: {value!r}")
    try:
        record = json.loads(value)
    except json.JSONDecodeError:
        record = ast.literal_eval(value)
    if not isinstance(record, dict):
        raise ValueError("Model cell must contain a dictionary.")
    return record


def load_raw_data():
    frame = read_table(RAW_DATA_FILE)
    frame.columns = [str(column).strip() for column in frame.columns]

    if ID_COLUMN not in frame.columns:
        raise ValueError(f"Missing sample ID column: {ID_COLUMN}")
    if frame[ID_COLUMN].isna().any():
        raise ValueError("Sample IDs contain missing values.")

    frame[ID_COLUMN] = frame[ID_COLUMN].astype(str).str.strip()
    if (frame[ID_COLUMN] == "").any():
        raise ValueError("Sample IDs contain blank values.")

    return frame


# ============================================================
# 2. LOAD FOUR STAGE-I MODEL COMBINATIONS
# ============================================================

def detect_model_column(frame, configured_column, source_path):
    if configured_column:
        if configured_column not in frame.columns:
            raise ValueError(
                f"Model column '{configured_column}' was not found in "
                f"{source_path}. Available columns: {list(frame.columns)}"
            )
        return configured_column

    candidates = [
        "model_name",
        "model",
        "selected_model",
        "Model",
        "model_id",
    ]
    found = [column for column in candidates if column in frame.columns]

    if len(found) != 1:
        raise ValueError(
            f"Could not uniquely detect the model column in {source_path}. "
            f"Available columns: {list(frame.columns)}. "
            "Set model_column in METHOD_CONFIG."
        )
    return found[0]


def load_method_models(method_name, config):
    frame = read_table(config["file"], config.get("sheet", "Sheet1"))
    frame.columns = [str(column).strip() for column in frame.columns]

    column = detect_model_column(
        frame,
        config.get("model_column"),
        config["file"]
    )

    values = frame[column]
    values = values.dropna().astype(str).str.strip()
    models = values.tolist()

    if not models or any(not name for name in models):
        raise ValueError(f"{method_name} has an empty selected-model list.")
    if len(models) != len(set(models)):
        raise ValueError(f"{method_name} contains duplicate model names.")

    return models


# ============================================================
# 3. LOAD THE 150 RANDOM GROUPS
# ============================================================

def load_random_groups(path):
    frame = read_table(path)
    frame.columns = [str(column).strip() for column in frame.columns]

    required = {"group_id", "group_size", "model_name"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Random group file is missing columns: {sorted(missing)}"
        )

    groups = []
    for group_id, part in frame.groupby("group_id", sort=False):
        model_names = part["model_name"].astype(str).str.strip().tolist()
        sizes = pd.to_numeric(part["group_size"], errors="raise").unique()

        if len(sizes) != 1:
            raise ValueError(f"Inconsistent group_size values in {group_id}.")

        group_size = int(sizes[0])
        if len(model_names) != group_size:
            raise ValueError(
                f"{group_id} declares {group_size} models but contains "
                f"{len(model_names)} model entries."
            )
        if len(model_names) != len(set(model_names)):
            raise ValueError(f"{group_id} contains duplicate model names.")
        if any(not name for name in model_names):
            raise ValueError(f"{group_id} contains blank model names.")

        groups.append({
            "group_id": str(group_id),
            "group_size": group_size,
            "models": model_names,
        })

    expected_sizes = {8: 30, 9: 30, 10: 30, 11: 30, 12: 30}
    actual_sizes = pd.Series(
        [group["group_size"] for group in groups]
    ).value_counts().to_dict()

    if len(groups) != 150 or actual_sizes != expected_sizes:
        raise ValueError(
            "The random group file must contain exactly 150 groups: "
            f"30 each of sizes 8, 9, 10, 11, and 12. "
            f"Found {len(groups)} groups with counts {actual_sizes}."
        )

    return groups


# ============================================================
# 4. BUILD PER-QUESTION CORRECTNESS AND COST MATRICES
# ============================================================

def build_matrices(frame, models):
    if MODEL_COLUMN in frame.columns and {
        CORRECT_COLUMN, COST_COLUMN
    }.issubset(frame.columns):
        ids = frame[ID_COLUMN].drop_duplicates().tolist()
        subset = frame[frame[MODEL_COLUMN].isin(models)].copy()

        if subset.duplicated([ID_COLUMN, MODEL_COLUMN]).any():
            raise ValueError("Duplicate sample/model records found in long-format data.")

        correct_df = subset.pivot(
            index=ID_COLUMN,
            columns=MODEL_COLUMN,
            values=CORRECT_COLUMN
        ).reindex(index=ids, columns=models)

        cost_df = subset.pivot(
            index=ID_COLUMN,
            columns=MODEL_COLUMN,
            values=COST_COLUMN
        ).reindex(index=ids, columns=models)

    else:
        if frame[ID_COLUMN].duplicated().any():
            raise ValueError("Duplicate sample IDs found in wide-format data.")

        ids = frame[ID_COLUMN].tolist()
        correct_df = pd.DataFrame(index=frame.index)
        cost_df = pd.DataFrame(index=frame.index)

        for model in models:
            if model in frame.columns:
                records = frame[model].map(parse_record)
                if any(
                    CORRECT_COLUMN not in record or COST_COLUMN not in record
                    for record in records
                ):
                    raise ValueError(
                        f"Model '{model}' records must contain correct and cost."
                    )
                correct_df[model] = records.map(
                    lambda record: record[CORRECT_COLUMN]
                )
                cost_df[model] = records.map(
                    lambda record: record[COST_COLUMN]
                )

            elif (
                f"{model}_{CORRECT_COLUMN}" in frame.columns
                and f"{model}_{COST_COLUMN}" in frame.columns
            ):
                correct_df[model] = frame[f"{model}_{CORRECT_COLUMN}"]
                cost_df[model] = frame[f"{model}_{COST_COLUMN}"]

            else:
                raise ValueError(
                    f"Missing per-question correctness/cost data for model: {model}"
                )

    if not ids:
        raise ValueError("The raw training dataset contains no samples.")
    if correct_df.isna().any().any():
        raise ValueError("Correctness records are incomplete; missing labels are not treated as incorrect.")
    if cost_df.isna().any().any():
        raise ValueError("Cost records are incomplete; missing costs are not treated as zero.")

    correct = np.asarray(
        [[parse_correct(value) for value in row] for row in correct_df.to_numpy()],
        dtype=bool
    )
    costs = cost_df.to_numpy(dtype=np.float64)

    if not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError("Costs must be finite and non-negative.")

    return ids, correct, costs


# ============================================================
# 5. EXACT OPTIMAL ORDER SEARCH
# ============================================================

def exact_best_order(correct, costs):
    """Find the globally minimum mean cumulative cost using subset DP."""

    n, m = correct.shape
    if m > MAX_EXACT_DP_MODELS:
        raise ValueError(
            f"Exact DP supports at most {MAX_EXACT_DP_MODELS} models; received {m}."
        )

    state_count = 1 << m
    masks = np.zeros(n, dtype=np.int64)

    for model_index in range(m):
        masks |= correct[:, model_index].astype(np.int64) << model_index

    subset_cost = np.zeros((state_count, m), dtype=np.float64)
    for model_index in range(m):
        subset_cost[:, model_index] = np.bincount(
            masks,
            weights=costs[:, model_index],
            minlength=state_count
        )

    for bit in range(m):
        stride = 1 << bit
        for start in range(0, state_count, stride * 2):
            subset_cost[
                start + stride:start + 2 * stride
            ] += subset_cost[start:start + stride]

    dp = np.full(state_count, np.inf, dtype=np.float64)
    parent = np.full(state_count, -1, dtype=np.int16)
    dp[0] = 0.0
    full_mask = state_count - 1

    for state in range(state_count):
        remaining = full_mask ^ state
        for model_index in range(m):
            if remaining & (1 << model_index):
                next_state = state | (1 << model_index)
                candidate = dp[state] + subset_cost[remaining, model_index]
                if candidate < dp[next_state]:
                    dp[next_state] = candidate
                    parent[next_state] = model_index

    order = []
    state = full_mask
    while state:
        model_index = int(parent[state])
        if model_index < 0:
            raise RuntimeError("Failed to reconstruct the optimal order.")
        order.append(model_index)
        state ^= 1 << model_index

    order.reverse()
    return tuple(order), float(dp[full_mask] / n)


def evaluate_order_batch(correct, costs, orders):
    """Evaluate per-question calls and cumulative cost for a batch of orders."""

    n, m = correct.shape
    batch_size = len(orders)

    calls = np.full((n, batch_size), m + 1, dtype=np.uint16)
    totals = np.zeros((n, batch_size), dtype=np.float64)
    active = np.ones((n, batch_size), dtype=bool)

    for position in range(m):
        model_indices = np.asarray(
            [order[position] for order in orders],
            dtype=np.int32
        )
        current_correct = correct[:, model_indices]
        current_cost = costs[:, model_indices]

        totals += np.where(active, current_cost, 0.0)
        hits = active & current_correct
        calls[hits] = position + 1
        active[hits] = False

    return calls, totals


# ============================================================
# 6. PERMUTATION NUMBERING AND SAMPLING
# ============================================================

def permutation_rank(order):
    """Return the 1-based lexicographic rank of a permutation."""

    remaining = list(range(len(order)))
    rank = 0

    for model_index in order:
        position = remaining.index(model_index)
        rank += position * math.factorial(len(remaining) - 1)
        remaining.pop(position)

    return rank + 1


def permutation_unrank(rank, model_count):
    """Convert a zero-based lexicographic rank into a permutation."""

    remaining = list(range(model_count))
    order = []

    for count in range(model_count, 0, -1):
        block_size = math.factorial(count - 1)
        position, rank = divmod(rank, block_size)
        order.append(remaining.pop(position))

    return tuple(order)


def generate_orders(model_count, best_order):
    total = math.factorial(model_count)
    best_rank = permutation_rank(best_order) - 1

    if model_count <= 8:
        orders = list(itertools.permutations(range(model_count)))
        return orders, list(range(1, total + 1)), total, True

    if SAMPLE_ORDER_COUNT > total:
        raise ValueError(
            f"Only {total} permutations exist, fewer than "
            f"{SAMPLE_ORDER_COUNT} requested."
        )

    rng = random.Random(RANDOM_SEED)
    sampled_ranks = rng.sample(
        range(total - 1),
        SAMPLE_ORDER_COUNT - 1
    )
    sampled_ranks = [
        rank if rank < best_rank else rank + 1
        for rank in sampled_ranks
    ]
    sampled_ranks.append(best_rank)
    sampled_ranks.sort()

    orders = [
        permutation_unrank(rank, model_count)
        for rank in sampled_ranks
    ]
    numbers = [rank + 1 for rank in sampled_ranks]

    if len(set(numbers)) != SAMPLE_ORDER_COUNT:
        raise RuntimeError("Duplicate permutation IDs were generated.")
    if best_rank + 1 not in numbers:
        raise RuntimeError("The exact optimal order is missing from the sample.")

    return orders, numbers, total, False


# ============================================================
# 7. EXPORT FULL ORDER RESULTS FOR METHOD1-METHOD4
# ============================================================

def export_method_orders(
    output_dir, ids, models, correct, costs,
    orders, order_numbers, best_order, best_number, best_mean
):
    output_dir.mkdir(parents=True, exist_ok=True)

    calls_path = output_dir / "model_call_counts.csv"
    costs_path = output_dir / "total_costs.csv"
    summary_path = output_dir / "order_summary.csv"
    mapping_path = output_dir / "order_mapping.csv"

    question_headers = [str(value) for value in ids]
    summary_rows = []
    mapping_rows = []

    with (
        calls_path.open("w", newline="", encoding=CSV_ENCODING) as calls_file,
        costs_path.open("w", newline="", encoding=CSV_ENCODING) as costs_file
    ):
        calls_writer = csv.writer(calls_file)
        costs_writer = csv.writer(costs_file)

        calls_writer.writerow(["order_id"] + question_headers)
        costs_writer.writerow(["order_id"] + question_headers)

        for start in range(0, len(orders), ORDERS_PER_BATCH):
            batch_orders = orders[start:start + ORDERS_PER_BATCH]
            batch_numbers = order_numbers[start:start + ORDERS_PER_BATCH]

            call_matrix, cost_matrix = evaluate_order_batch(
                correct, costs, batch_orders
            )

            for column, (order, number) in enumerate(
                zip(batch_orders, batch_numbers)
            ):
                order_id = f"order_{number:012d}"
                call_values = call_matrix[:, column]
                cost_values = cost_matrix[:, column]

                calls_writer.writerow([order_id] + call_values.tolist())
                costs_writer.writerow([order_id] + cost_values.tolist())

                covered_count = int((call_values <= len(models)).sum())
                mean_cost = float(cost_values.mean())

                summary_rows.append({
                    "order_id": order_id,
                    "mean_total_cost": mean_cost,
                    "mean_model_calls": float(call_values.mean()),
                    "covered_sample_count": covered_count,
                    "uncovered_sample_count": len(ids) - covered_count,
                    "answer_coverage": covered_count / len(ids),
                    "is_exact_optimal_order": int(number == best_number),
                    "difference_from_exact_optimum": mean_cost - best_mean
                })

                mapping_row = {
                    "order_id": order_id,
                    "is_exact_optimal_order": int(number == best_number)
                }
                for position, model_index in enumerate(order, start=1):
                    mapping_row[f"model_{position}"] = models[model_index]
                mapping_rows.append(mapping_row)

            calls_file.flush()
            costs_file.flush()

            completed = min(start + len(batch_orders), len(orders))
            print(
                f"{output_dir.name}: exported {completed:,}/{len(orders):,} orders",
                flush=True
            )

    pd.DataFrame(summary_rows).to_csv(
        summary_path, index=False, encoding=CSV_ENCODING
    )
    pd.DataFrame(mapping_rows).to_csv(
        mapping_path, index=False, encoding=CSV_ENCODING
    )

    optimal_order_path = output_dir / "exact_optimal_order.csv"
    pd.DataFrame([{
        "order_id": f"order_{best_number:012d}",
        **{
            f"model_{position}": models[model_index]
            for position, model_index in enumerate(best_order, start=1)
        },
        "exact_minimum_mean_cost": best_mean
    }]).to_csv(
        optimal_order_path, index=False, encoding=CSV_ENCODING
    )

    return [calls_path, costs_path, summary_path, mapping_path, optimal_order_path]


# ============================================================
# 8. SOLVE THE 150 RANDOM GROUPS: OPTIMAL ORDER ONLY
# ============================================================

def solve_random_groups(groups, raw_frame, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    result_rows = []
    order_rows = []
    question_rows = []

    for group_number, group in enumerate(groups, start=1):
        group_id = group["group_id"]
        models = group["models"]

        print(
            f"\nRandom group {group_number}/150: {group_id}, "
            f"{len(models)} models",
            flush=True
        )

        ids, correct, costs = build_matrices(raw_frame, models)
        best_order, best_mean = exact_best_order(correct, costs)
        best_number = permutation_rank(best_order)

        call_matrix, cost_matrix = evaluate_order_batch(
            correct, costs, [best_order]
        )

        calls = call_matrix[:, 0]
        per_question_cost = cost_matrix[:, 0]
        covered_count = int((calls <= len(models)).sum())

        result_rows.append({
            "group_id": group_id,
            "group_size": len(models),
            "sample_count": len(ids),
            "exact_optimal_order_id": f"order_{best_number:012d}",
            "exact_minimum_mean_cost": best_mean,
            "mean_model_calls": float(calls.mean()),
            "covered_sample_count": covered_count,
            "uncovered_sample_count": len(ids) - covered_count,
            "answer_coverage": covered_count / len(ids)
        })

        order_row = {
            "group_id": group_id,
            "group_size": len(models),
            "exact_optimal_order_id": f"order_{best_number:012d}",
            "exact_minimum_mean_cost": best_mean
        }
        for position, model_index in enumerate(best_order, start=1):
            order_row[f"model_{position}"] = models[model_index]
        order_rows.append(order_row)

        # Store the optimal order's per-question calls and cost in a long table.
        for sample_id, call_count, sample_cost in zip(ids, calls, per_question_cost):
            question_rows.append({
                "group_id": group_id,
                "group_size": len(models),
                "dataset_idx": sample_id,
                "model_call_count": int(call_count),
                "total_cost": float(sample_cost)
            })

        print(
            f"Optimal mean cost: {best_mean:.12g}; "
            f"coverage: {covered_count}/{len(ids)}",
            flush=True
        )

    pd.DataFrame(result_rows).to_csv(
        output_dir / "random_group_optimal_summary.csv",
        index=False,
        encoding=CSV_ENCODING
    )
    pd.DataFrame(order_rows).to_csv(
        output_dir / "random_group_optimal_orders.csv",
        index=False,
        encoding=CSV_ENCODING
    )
    pd.DataFrame(question_rows).to_csv(
        output_dir / "random_group_optimal_question_results.csv",
        index=False,
        encoding=CSV_ENCODING
    )


# ============================================================
# 9. RUN ONE OF THE FOUR STAGE-I METHODS
# ============================================================

def run_one_method(method_name, config, raw_frame, output_root):
    print("\n" + "=" * 72)
    print(f"Processing {method_name}")
    print("=" * 72)

    models = load_method_models(method_name, config)
    ids, correct, costs = build_matrices(raw_frame, models)

    sample_count, model_count = correct.shape
    total_orders = math.factorial(model_count)

    print(f"Selected models: {model_count}")
    print(f"Training samples: {sample_count:,}")
    print(f"Total possible orders: {total_orders:,}")

    best_order, best_mean = exact_best_order(correct, costs)
    best_number = permutation_rank(best_order)

    verify_calls, verify_costs = evaluate_order_batch(
        correct, costs, [best_order]
    )
    verified_mean = float(verify_costs[:, 0].mean())

    if not np.isclose(best_mean, verified_mean, rtol=1e-10, atol=1e-12):
        raise AssertionError(
            f"{method_name}: exact DP failed direct cost verification."
        )

    print(f"Exact minimum mean cost: {best_mean:.12g}")
    print(f"Exact optimal order ID: order_{best_number:012d}")

    orders, numbers, _, full_enumeration = generate_orders(
        model_count,
        best_order
    )

    print(
        f"Orders to export: {len(orders):,}; "
        f"full enumeration: {full_enumeration}"
    )

    method_output = output_root / method_name
    paths = export_method_orders(
        method_output,
        ids,
        models,
        correct,
        costs,
        orders,
        numbers,
        best_order,
        best_number,
        best_mean
    )

    metadata = pd.DataFrame([{
        "method": method_name,
        "training_file": str(RAW_DATA_FILE),
        "selection_file": str(config["file"]),
        "sample_count": sample_count,
        "model_count": model_count,
        "total_possible_orders": total_orders,
        "exported_order_count": len(orders),
        "full_enumeration": full_enumeration,
        "random_seed": RANDOM_SEED,
        "exact_optimal_order_id": f"order_{best_number:012d}",
        "exact_minimum_mean_cost": best_mean
    }])
    metadata.to_csv(
        method_output / "run_summary.csv",
        index=False,
        encoding=CSV_ENCODING
    )

    return paths


# ============================================================
# 10. MAIN
# ============================================================

def main():
    started = time.perf_counter()

    print("=" * 72)
    print("Stage II: Four Methods and 150 Random Model Groups")
    print("=" * 72)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_frame = load_raw_data()
    print(f"Raw training dataset: {RAW_DATA_FILE}")
    print(f"Training rows: {len(raw_frame):,}")

    all_paths = []

    # Run method1-method4 with full enumeration or 100,000 sampled orders.
    for method_name, config in METHOD_CONFIG.items():
        all_paths.extend(
            run_one_method(method_name, config, raw_frame, OUTPUT_DIR)
        )

    # Random groups: find and export only the exact optimal order for each group.
    random_groups = load_random_groups(RANDOM_GROUPS_FILE)
    print(f"\nLoaded random model groups: {len(random_groups)}")

    random_output = OUTPUT_DIR / "random_150_groups"
    solve_random_groups(random_groups, raw_frame, random_output)

    elapsed = time.perf_counter() - started

    print("\n" + "=" * 72)
    print("All Stage II computations completed.")
    print("=" * 72)
    print(f"Methods processed: {len(METHOD_CONFIG)}")
    print(f"Random groups processed: {len(random_groups)}")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
