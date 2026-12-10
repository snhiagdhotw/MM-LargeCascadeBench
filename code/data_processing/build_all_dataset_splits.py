
from pathlib import Path
import pandas as pd

# ============================================================
# 1. USER CONFIGURATION
# ============================================================

# Directory containing the six complete datasets
SOURCE_DIR = Path(
    r"MM-LargeCascadeBench\dataset\source"
)

# Directory containing the six ID CSV files
ID_DIR = Path(
    r"MM-LargeCascadeBench\dataset\splits"
)

# Output directory
OUTPUT_DIR = Path(
    r"MM-LargeCascadeBench\dataset\cascade"
)

# Source ID column
SOURCE_ID_COLUMN = "dataset_idx"

# CSV encoding
INPUT_ENCODING = "utf-8-sig"
OUTPUT_ENCODING = "utf-8-sig"

# Dataset configuration
# Format:
# dataset_name: (source_filename, id_filename)

DATASET_CONFIG = {
    "MathVision": (
        "MathVision.csv",
        "MathVision_id.csv"
    ),

    "SEEDBench2_Plus": (
        "SEEDBench2_Plus.csv",
        "SEEDBench2_plus_id.csv"
    ),

    "BLINK_val": (
        "BLINK_val.csv",
        "BLINK_val_id.csv"
    ),

    "WeMath": (
        "WeMath.csv",
        "WeMath_id.csv"
    ),

    "MMStar": (
        "MMStar.csv",
        "MMStar_id.csv"
    ),

    "OCRBench": (
        "OCRBench.csv",
        "OCRBench_id.csv"
    ),
    "SimpleVQA": (
        "SimpleVQA.csv",
        "SimpleVQA_id.csv"
    ),

    "MMMU_Pro_10c": (
        "MMMU_Pro_10c.csv",
        "MMMU_Pro_10c_id.csv"
    ),
}

# Split column suffixes
SPLITS = {
    "train": "train",
    "val": "val",
    "test": "test",
}


# ============================================================
# 2. VALIDATE INPUT FILES
# ============================================================

def validate_inputs():

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Source directory not found: {SOURCE_DIR}"
        )

    if not ID_DIR.exists():
        raise FileNotFoundError(
            f"ID directory not found: {ID_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for dataset, (source_file, id_file) in DATASET_CONFIG.items():

        source_path = SOURCE_DIR / source_file
        id_path = ID_DIR / id_file

        if not source_path.exists():
            raise FileNotFoundError(
                f"Source file not found for {dataset}: "
                f"{source_path}"
            )

        if not id_path.exists():
            raise FileNotFoundError(
                f"ID file not found for {dataset}: "
                f"{id_path}"
            )


# ============================================================
# 3. LOAD SOURCE DATASET
# ============================================================

def load_source_data(source_path):

    df = pd.read_csv(
        source_path,
        encoding=INPUT_ENCODING,
        low_memory=False,
        dtype={SOURCE_ID_COLUMN: "string"}
    )

    if SOURCE_ID_COLUMN not in df.columns:
        raise ValueError(
            f"ID column '{SOURCE_ID_COLUMN}' "
            f"not found in {source_path.name}"
        )

    df[SOURCE_ID_COLUMN] = (
        df[SOURCE_ID_COLUMN].str.strip()
    )

    if df[SOURCE_ID_COLUMN].isna().any():
        raise ValueError(
            f"Missing IDs found in {source_path.name}"
        )

    if df[SOURCE_ID_COLUMN].duplicated().any():
        raise ValueError(
            f"Duplicate IDs found in {source_path.name}"
        )

    return df


# ============================================================
# 4. LOAD SPLIT IDS
# ============================================================

def load_split_ids(id_path, dataset):

    id_df = pd.read_csv(
        id_path,
        encoding=INPUT_ENCODING,
        dtype="string"
    )

    id_df = id_df.apply(
        lambda col: col.str.strip()
    )

    split_ids = {}

    for split in SPLITS:

        expected_column = f"{dataset}_{split}"

        if expected_column not in id_df.columns:
            raise ValueError(
                f"Column '{expected_column}' "
                f"not found in {id_path.name}. "
                f"Available columns: {list(id_df.columns)}"
            )

        ids = (
            id_df[expected_column]
            .dropna()
            .tolist()
        )

        if not ids:
            raise ValueError(
                f"No IDs found in {expected_column}"
            )

        if len(ids) != len(set(ids)):
            raise ValueError(
                f"Duplicate IDs found in {expected_column}"
            )

        split_ids[split] = ids

    return split_ids


# ============================================================
# 5. VALIDATE SPLIT IDS
# ============================================================

def validate_split_ids(df, split_ids, dataset):

    source_id_set = set(
        df[SOURCE_ID_COLUMN].tolist()
    )

    all_ids = []

    for split, ids in split_ids.items():

        missing_ids = [
            item for item in ids
            if item not in source_id_set
        ]

        if missing_ids:
            raise ValueError(
                f"{dataset} - {split}: "
                f"{len(missing_ids)} IDs not found "
                f"in the source dataset. "
                f"Examples: {missing_ids[:5]}"
            )

        all_ids.extend(ids)

    if len(all_ids) != len(set(all_ids)):
        raise ValueError(
            f"Overlapping IDs found in {dataset} splits."
        )

    print(f"{dataset}: ID validation passed.")


# ============================================================
# 6. GENERATE TRAIN / VAL / TEST FILES
# ============================================================

def generate_splits(df, split_ids, dataset):

    indexed_df = df.set_index(
        SOURCE_ID_COLUMN,
        drop=False
    )

    results = []

    for split, ids in split_ids.items():

        # Extract samples in the original ID order
        split_df = indexed_df.loc[ids].copy()

        split_df.reset_index(
            drop=True,
            inplace=True
        )

        # Generate output filename
        output_filename = (
            f"{dataset}_{split}.csv"
        )

        output_path = OUTPUT_DIR / output_filename

        # Save CSV
        split_df.to_csv(
            output_path,
            index=False,
            encoding=OUTPUT_ENCODING
        )

        results.append({
            "dataset": dataset,
            "split": split,
            "sample_count": len(split_df),
            "output_file": output_filename
        })

        print(
            f"  Saved {output_filename}: "
            f"{len(split_df):,} rows"
        )

    return results


# ============================================================
# 7. PROCESS ALL DATASETS
# ============================================================

def process_all_datasets():

    all_results = []

    for dataset, (source_filename, id_filename) in DATASET_CONFIG.items():

        print("\n" + "=" * 60)
        print(f"Processing dataset: {dataset}")
        print("=" * 60)

        source_path = SOURCE_DIR / source_filename
        id_path = ID_DIR / id_filename

        # Load source dataset
        df = load_source_data(source_path)

        print(f"Source rows: {len(df):,}")

        # Load split IDs
        split_ids = load_split_ids(
            id_path,
            dataset
        )

        # Validate IDs
        validate_split_ids(
            df,
            split_ids,
            dataset
        )

        # Generate three CSV files
        results = generate_splits(
            df,
            split_ids,
            dataset
        )

        all_results.extend(results)

    return all_results


# ============================================================
# 8. GENERATE SUMMARY
# ============================================================

def save_summary(results):

    summary_df = pd.DataFrame(results)

    summary_path = OUTPUT_DIR / "split_summary.csv"

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding=OUTPUT_ENCODING
    )

    print("\n" + "=" * 60)
    print("Final Summary")
    print("=" * 60)

    print(
        summary_df.to_string(index=False)
    )

    print("-" * 60)

    print(
        f"Total datasets: {len(DATASET_CONFIG)}"
    )

    print(
        f"Total output files: {len(summary_df)}"
    )

    print(
        f"Total samples: "
        f"{summary_df['sample_count'].sum():,}"
    )

    print(f"Output directory: {OUTPUT_DIR}")


# ============================================================
# 9. MAIN FUNCTION
# ============================================================

def main():

    print("=" * 60)
    print("Multi-Dataset Split Generation")
    print("=" * 60)

    validate_inputs()

    results = process_all_datasets()

    save_summary(results)

    print("\nAll datasets processed successfully.")


# ============================================================
# 10. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
