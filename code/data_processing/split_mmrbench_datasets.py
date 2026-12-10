from pathlib import Path
import pandas as pd

# ============================================================
# 1. USER CONFIGURATION
# ============================================================

# Input CSV file
INPUT_FILE = Path(
    r"MM-LargeCascadeBench\dataset\source\MMR-Bench.csv"
)

# Output directory
OUTPUT_DIR = Path(
    r"MM-LargeCascadeBench\dataset\source"
)

# Dataset identifier column
DATASET_COLUMN = "dataset_idx"

# Datasets to retain
TARGET_DATASETS = [
    "MathVision",
    "SEEDBench2_Plus",
    "BLINK_val",
    "WeMath",
    "MMStar",
    "OCRBench",
    "SimpleVQA",
    "MMMU_Pro_10c",
]

# CSV settings
ENCODING_CANDIDATES = [
    "utf-8-sig",
    "utf-8",
    "gb18030"
]

CHUNK_SIZE = 50000

# Save summary file
SAVE_SUMMARY = True


# ============================================================
# 2. ENCODING DETECTION
# ============================================================

def detect_encoding(file_path):
    """Detect a readable CSV encoding."""

    for encoding in ENCODING_CANDIDATES:
        try:
            pd.read_csv(
                file_path,
                encoding=encoding,
                nrows=5
            )
            return encoding

        except UnicodeDecodeError:
            continue

    raise ValueError(
        "Unable to decode the input CSV file. "
        "Please check its encoding."
    )


# ============================================================
# 3. MAIN PROCESSING FUNCTION
# ============================================================

def main():

    # Validate input
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file does not exist: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("MMRBench Dataset Splitting")
    print("=" * 60)

    # Detect encoding
    encoding = detect_encoding(INPUT_FILE)

    print(f"Input file: {INPUT_FILE}")
    print(f"Encoding: {encoding}")

    # Read column names
    columns = pd.read_csv(
        INPUT_FILE,
        encoding=encoding,
        nrows=0
    ).columns

    if DATASET_COLUMN not in columns:
        raise ValueError(
            f"Column '{DATASET_COLUMN}' was not found. "
            f"Available columns: {list(columns)}"
        )

    print(f"Dataset identifier column: {DATASET_COLUMN}")

    # Prepare output files
    output_files = {
        dataset: OUTPUT_DIR / f"{dataset}.csv"
        for dataset in TARGET_DATASETS
    }

    # Remove previous output files
    for output_file in output_files.values():
        if output_file.exists():
            output_file.unlink()

    # Initialize counters
    dataset_counts = {
        dataset: 0
        for dataset in TARGET_DATASETS
    }

    written_datasets = set()

    # Process CSV in chunks
    reader = pd.read_csv(
        INPUT_FILE,
        encoding=encoding,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk_index, chunk in enumerate(reader, start=1):

        # Convert dataset identifiers to strings
        dataset_values = (
            chunk[DATASET_COLUMN]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        # Match each target dataset without modifying original IDs
        for dataset in TARGET_DATASETS:

            mask = (
                dataset_values.eq(dataset)
                | dataset_values.str.startswith(
                    dataset + "_",
                    na=False
                )
            )

            subset = chunk.loc[mask]

            if subset.empty:
                continue

            output_file = output_files[dataset]

            # Append data to the corresponding CSV file
            subset.to_csv(
                output_file,
                mode="a",
                index=False,
                encoding="utf-8-sig",
                header=dataset not in written_datasets
            )

            written_datasets.add(dataset)

            dataset_counts[dataset] += len(subset)

        print(f"Processed chunk {chunk_index}")

    # Create empty files when no records are found
    for dataset, output_file in output_files.items():

        if dataset not in written_datasets:

            pd.DataFrame(
                columns=columns
            ).to_csv(
                output_file,
                index=False,
                encoding="utf-8-sig"
            )

    # Generate summary
    summary = pd.DataFrame({
        "dataset": TARGET_DATASETS,
        "sample_count": [
            dataset_counts[dataset]
            for dataset in TARGET_DATASETS
        ]
    })

    if SAVE_SUMMARY:

        summary_file = OUTPUT_DIR / "split_summary.csv"

        summary.to_csv(
            summary_file,
            index=False,
            encoding="utf-8-sig"
        )

    # Print results
    print("\n" + "=" * 60)
    print("Splitting Completed")
    print("=" * 60)

    for dataset, count in dataset_counts.items():
        print(f"{dataset}: {count:,} rows")

    print("-" * 60)

    total_rows = sum(dataset_counts.values())

    print(f"Total retained rows: {total_rows:,}")
    print(f"Output directory: {OUTPUT_DIR}")

    print("\nGenerated files:")

    for output_file in output_files.values():
        print(f"  {output_file.name}")

    if SAVE_SUMMARY:
        print("  split_summary.csv")

    print("\nAll operations completed successfully.")


# ============================================================
# 4. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
