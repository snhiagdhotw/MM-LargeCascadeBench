"""
Build one mixed train/validation/test dataset from the prepared ID files.

For each of the eight source datasets, this script:
    1. Reads the corresponding original train/validation/test cascade CSV.
    2. Reads the mixed split ID file.
    3. Selects only the requested dataset_idx rows.
    4. Adds a source_dataset column to preserve dataset provenance.
    5. Concatenates the eight datasets into three mixed CSV files.

All original source columns are preserved. The script does not regenerate
model answers, correctness labels, costs, images, or text features.

Expected ID split files:
    <ID_SPLIT_DIR>/train_ids.csv
    <ID_SPLIT_DIR>/validation_ids.csv
    <ID_SPLIT_DIR>/test_ids.csv

Each ID file must contain:
    source_dataset, dataset_idx

Expected source cascade files:
    <CASCADE_DATA_DIR>/<Dataset>_train.csv
    <CASCADE_DATA_DIR>/<Dataset>_val.csv
    <CASCADE_DATA_DIR>/<Dataset>_test.csv

Output:
    <CASCADE_DATA_DIR>/Mixed_8Datasets_train.csv
    <CASCADE_DATA_DIR>/Mixed_8Datasets_val.csv
    <CASCADE_DATA_DIR>/Mixed_8Datasets_test.csv
    <CASCADE_DATA_DIR>/Mixed_8Datasets_metadata/split_counts.csv
    <CASCADE_DATA_DIR>/Mixed_8Datasets_metadata/mixed_dataset_manifest.json

Dependencies:
    pandas, numpy

Run:
    python build_mixed_8_datasets.py
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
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

ID_COLUMN = "dataset_idx"
SOURCE_DATASET_COLUMN = "source_dataset"
CSV_ENCODING = "utf-8-sig"

# The ZIP file was generated with the internal folder name
# "mixed_6400_id_splits". Extract it under dataset/splits/.
ID_SPLIT_DIR = (
    PROJECT_ROOT
    / "code"
    / "evaluation"
    / "Multi-Dataset Evaluation"
    / "split"
)

# Existing per-dataset cascade CSV files containing question metadata,
# model correctness labels, and per-question model costs.
CASCADE_DATA_DIR = PROJECT_ROOT / "dataset" / "cascade"

# MMStar must point to the newly rerandomized MMStar split CSVs.
# These use the same filenames as the regular per-dataset cascade files.
SOURCE_FILES = {
    "MathVision": {
        "train": CASCADE_DATA_DIR / "MathVision_train.csv",
        "validation": CASCADE_DATA_DIR / "MathVision_val.csv",
        "test": CASCADE_DATA_DIR / "MathVision_test.csv",
    },
    "SEEDBench2_Plus": {
        "train": CASCADE_DATA_DIR / "SEEDBench2_Plus_train.csv",
        "validation": CASCADE_DATA_DIR / "SEEDBench2_Plus_val.csv",
        "test": CASCADE_DATA_DIR / "SEEDBench2_Plus_test.csv",
    },
    "BLINK_val": {
        "train": CASCADE_DATA_DIR / "BLINK_val_train.csv",
        "validation": CASCADE_DATA_DIR / "BLINK_val_val.csv",
        "test": CASCADE_DATA_DIR / "BLINK_val_test.csv",
    },
    "WeMath": {
        "train": CASCADE_DATA_DIR / "WeMath_train.csv",
        "validation": CASCADE_DATA_DIR / "WeMath_val.csv",
        "test": CASCADE_DATA_DIR / "WeMath_test.csv",
    },
    "MMStar": {
        "train": CASCADE_DATA_DIR / "MMStar_train.csv",
        "validation": CASCADE_DATA_DIR / "MMStar_val.csv",
        "test": CASCADE_DATA_DIR / "MMStar_test.csv",
    },
    "OCRBench": {
        "train": CASCADE_DATA_DIR / "OCRBench_train.csv",
        "validation": CASCADE_DATA_DIR / "OCRBench_val.csv",
        "test": CASCADE_DATA_DIR / "OCRBench_test.csv",
    },
    "SimpleVQA": {
        "train": CASCADE_DATA_DIR / "SimpleVQA_train.csv",
        "validation": CASCADE_DATA_DIR / "SimpleVQA_val.csv",
        "test": CASCADE_DATA_DIR / "SimpleVQA_test.csv",
    },
    "MMMU_Pro_10c": {
        "train": CASCADE_DATA_DIR / "MMMU_Pro_10c_train.csv",
        "validation": CASCADE_DATA_DIR / "MMMU_Pro_10c_val.csv",
        "test": CASCADE_DATA_DIR / "MMMU_Pro_10c_test.csv",
    },
}

ID_FILES = {
    "train": ID_SPLIT_DIR / "train_ids.csv",
    "validation": ID_SPLIT_DIR / "validation_ids.csv",
    "test": ID_SPLIT_DIR / "test_ids.csv",
}

# Keep the three CSVs directly under dataset/cascade so later scripts can
# use the standard naming pattern: <DatasetName>_train.csv / _val.csv / _test.csv.
OUTPUT_FILES = {
    "train": ID_SPLIT_DIR / "Mixed_8Datasets_train.csv",
    "validation": ID_SPLIT_DIR / "Mixed_8Datasets_val.csv",
    "test": ID_SPLIT_DIR / "Mixed_8Datasets_test.csv",
}

# Metadata and audit reports are kept separate from the three data CSVs.
OUTPUT_METADATA_DIR = ID_SPLIT_DIR / "Mixed_8Datasets_metadata"

# The selected ID files contain 480/160/160 questions from each dataset.
EXPECTED_PER_DATASET = {
    "train": 480,
    "validation": 160,
    "test": 160,
}

EXPECTED_TOTAL = {
    "train": 3840,
    "validation": 1280,
    "test": 1280,
}

# If True, validate that every source dataset contains the same model
# correctness/cost columns. This is recommended for a unified cascade.
REQUIRE_IDENTICAL_MODEL_COLUMNS = True

# Refuse to overwrite existing output files when False.
OVERWRITE_OUTPUTS = True

# Write an audit manifest and per-dataset count table.
SAVE_AUDIT_FILES = True


# =============================================================================
# 2. GENERAL HELPERS
# =============================================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path, label: str) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")

    frame = pd.read_csv(
        path,
        encoding=CSV_ENCODING,
        dtype={ID_COLUMN: "string"},
        low_memory=False,
    )
    frame.columns = [str(column).strip() for column in frame.columns]

    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(
            f"{label} has duplicate column names after trimming: {duplicates}"
        )

    if frame.empty:
        raise ValueError(f"{label} is empty: {path}")

    if ID_COLUMN not in frame.columns:
        raise ValueError(
            f"{label} is missing required column '{ID_COLUMN}': {path}"
        )

    ids = frame[ID_COLUMN].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError(f"{label} contains missing or blank {ID_COLUMN} values.")

    if ids.duplicated().any():
        examples = ids[ids.duplicated(keep=False)].head(10).tolist()
        raise ValueError(
            f"{label} contains duplicate {ID_COLUMN} values: {examples}"
        )

    frame[ID_COLUMN] = ids
    return frame


def read_id_file(split: str) -> pd.DataFrame:
    path = ID_FILES[split]
    frame = read_csv(path, f"{split} ID file")

    required = {SOURCE_DATASET_COLUMN, ID_COLUMN}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {sorted(missing)}. "
            "Expected source_dataset and dataset_idx."
        )

    frame[SOURCE_DATASET_COLUMN] = (
        frame[SOURCE_DATASET_COLUMN].astype("string").str.strip()
    )

    if frame[SOURCE_DATASET_COLUMN].isna().any() or (
        frame[SOURCE_DATASET_COLUMN] == ""
    ).any():
        raise ValueError(f"{path} contains blank source_dataset values.")

    unknown = sorted(set(frame[SOURCE_DATASET_COLUMN]) - set(DATASETS))
    if unknown:
        raise ValueError(
            f"{path} contains unknown source datasets: {unknown}"
        )

    if frame.duplicated([SOURCE_DATASET_COLUMN, ID_COLUMN]).any():
        raise ValueError(
            f"{path} contains duplicate (source_dataset, dataset_idx) pairs."
        )

    # The dataset_idx values should also be globally unique because the
    # original IDs are dataset-prefixed (for example, MathVision_123).
    if frame[ID_COLUMN].duplicated().any():
        examples = frame.loc[
            frame[ID_COLUMN].duplicated(keep=False),
            [SOURCE_DATASET_COLUMN, ID_COLUMN],
        ].head(10)
        raise ValueError(
            f"{path} contains globally duplicated dataset_idx values. "
            "Do not merge ambiguous IDs. Examples:\n"
            f"{examples.to_string(index=False)}"
        )

    counts = frame[SOURCE_DATASET_COLUMN].value_counts().to_dict()
    for dataset in DATASETS:
        actual = int(counts.get(dataset, 0))
        expected = EXPECTED_PER_DATASET[split]
        if actual != expected:
            raise ValueError(
                f"{path}: {dataset} has {actual} IDs; expected {expected}."
            )

    if len(frame) != EXPECTED_TOTAL[split]:
        raise ValueError(
            f"{path}: total rows={len(frame)}; "
            f"expected {EXPECTED_TOTAL[split]}."
        )

    return frame


def detect_model_columns(frame: pd.DataFrame, label: str) -> set[str]:
    correct_models = {
        str(column)[:-len("_correct")]
        for column in frame.columns
        if str(column).endswith("_correct")
    }
    cost_models = {
        str(column)[:-len("_cost")]
        for column in frame.columns
        if str(column).endswith("_cost")
    }

    if not correct_models:
        raise ValueError(
            f"{label} has no columns ending in '_correct'. "
            "Expected the original cascade CSV with per-model correctness "
            "and cost columns."
        )

    missing_cost = sorted(correct_models - cost_models)
    missing_correct = sorted(cost_models - correct_models)

    if missing_cost or missing_correct:
        raise ValueError(
            f"{label} has unmatched model columns. "
            f"Missing *_cost for: {missing_cost[:10]}; "
            f"missing *_correct for: {missing_correct[:10]}."
        )

    return correct_models


def validate_model_values(
    frame: pd.DataFrame,
    models: set[str],
    label: str,
):
    for model in sorted(models):
        correct_column = f"{model}_correct"
        cost_column = f"{model}_cost"

        correct = frame[correct_column]
        normalized = correct.astype("string").str.strip().str.lower()
        allowed = {"0", "1", "0.0", "1.0", "true", "false"}
        invalid_correct = normalized.isna() | ~normalized.isin(allowed)

        if invalid_correct.any():
            examples = correct[invalid_correct].head(5).tolist()
            raise ValueError(
                f"{label}: invalid values in {correct_column}: {examples}"
            )

        costs = pd.to_numeric(frame[cost_column], errors="coerce")
        invalid_cost = costs.isna() | ~np.isfinite(costs.to_numpy(dtype=float))
        if invalid_cost.any():
            examples = frame.loc[invalid_cost, cost_column].head(5).tolist()
            raise ValueError(
                f"{label}: missing or non-finite values in "
                f"{cost_column}: {examples}"
            )
        if (costs < 0).any():
            examples = costs[costs < 0].head(5).tolist()
            raise ValueError(
                f"{label}: negative values in {cost_column}: {examples}"
            )


def validate_split_independence(id_frames: dict[str, pd.DataFrame]):
    split_sets = {
        split: set(
            zip(
                frame[SOURCE_DATASET_COLUMN].astype(str),
                frame[ID_COLUMN].astype(str),
            )
        )
        for split, frame in id_frames.items()
    }

    names = list(split_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            left, right = names[i], names[j]
            overlap = split_sets[left] & split_sets[right]
            if overlap:
                raise ValueError(
                    f"ID leakage between {left} and {right}: "
                    f"{list(overlap)[:10]}"
                )


# =============================================================================
# 3. LOAD AND FILTER SOURCE CSV FILES
# =============================================================================

def load_source_file(dataset: str, split: str) -> tuple[pd.DataFrame, Path]:
    path = SOURCE_FILES[dataset][split]
    frame = read_csv(path, f"{dataset}/{split} source cascade CSV")

    if SOURCE_DATASET_COLUMN in frame.columns:
        existing = frame[SOURCE_DATASET_COLUMN].astype("string").str.strip()
        wrong = existing.notna() & (existing != dataset)
        if wrong.any():
            examples = existing[wrong].head(5).tolist()
            raise ValueError(
                f"{path} already contains a conflicting "
                f"{SOURCE_DATASET_COLUMN} column: {examples}"
            )
        frame = frame.drop(columns=[SOURCE_DATASET_COLUMN])

    return frame, path


def select_requested_rows(
    dataset: str,
    split: str,
    source: pd.DataFrame,
    requested_ids: list[str],
    source_path: Path,
) -> pd.DataFrame:
    source_ids = set(source[ID_COLUMN].astype(str))
    requested_set = set(requested_ids)

    missing = sorted(requested_set - source_ids)
    if missing:
        raise ValueError(
            f"{dataset}/{split}: {len(missing)} requested IDs are not present "
            f"in the source CSV {source_path}. Examples: {missing[:10]}. "
            "Check that the source CSV uses the same original split and "
            "dataset version as the ID files. For MMStar, use the "
            "rerandomized MMStar train/val/test CSVs."
        )

    # .loc preserves the deterministic order of the ID file.
    indexed = source.set_index(ID_COLUMN, drop=False)
    selected = indexed.loc[requested_ids].reset_index(drop=True)

    if len(selected) != EXPECTED_PER_DATASET[split]:
        raise RuntimeError(
            f"{dataset}/{split}: selected {len(selected)} rows, expected "
            f"{EXPECTED_PER_DATASET[split]}."
        )

    selected.insert(0, SOURCE_DATASET_COLUMN, dataset)
    return selected


def harmonize_columns(
    frames: list[pd.DataFrame],
    preferred_order: list[str],
) -> list[pd.DataFrame]:
    all_columns = set()
    for frame in frames:
        all_columns.update(frame.columns)

    ordered = [column for column in preferred_order if column in all_columns]
    remaining = sorted(all_columns - set(ordered))
    final_columns = ordered + remaining

    return [frame.reindex(columns=final_columns) for frame in frames]


def build_one_split(
    split: str,
    id_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict], set[str]]:
    selected_frames = []
    audit_rows = []
    model_sets = {}
    preferred_columns = None

    for dataset in DATASETS:
        requested_ids = id_frame.loc[
            id_frame[SOURCE_DATASET_COLUMN] == dataset,
            ID_COLUMN,
        ].astype(str).tolist()

        source, source_path = load_source_file(dataset, split)
        models = detect_model_columns(source, f"{dataset}/{split}")

        if REQUIRE_IDENTICAL_MODEL_COLUMNS:
            model_sets[dataset] = models

        if preferred_columns is None:
            preferred_columns = [
                SOURCE_DATASET_COLUMN,
                ID_COLUMN,
            ] + [
                column for column in source.columns
                if column != ID_COLUMN
            ]

        selected = select_requested_rows(
            dataset=dataset,
            split=split,
            source=source,
            requested_ids=requested_ids,
            source_path=source_path,
        )
        validate_model_values(
            selected,
            models,
            f"{dataset}/{split} selected rows",
        )
        selected_frames.append(selected)

        audit_rows.append({
            "dataset": dataset,
            "split": split,
            "source_file": str(source_path),
            "source_rows": int(len(source)),
            "selected_rows": int(len(selected)),
            "model_count": int(len(models)),
            "source_file_sha256": sha256_file(source_path),
        })

        print(
            f"  {dataset:<18} source={len(source):>6,} "
            f"selected={len(selected):>4,} models={len(models):>2}",
            flush=True,
        )

    if REQUIRE_IDENTICAL_MODEL_COLUMNS:
        reference_dataset = DATASETS[0]
        reference_models = model_sets[reference_dataset]
        differences = []
        for dataset in DATASETS[1:]:
            if model_sets[dataset] != reference_models:
                differences.append({
                    "dataset": dataset,
                    "missing_models": sorted(reference_models - model_sets[dataset]),
                    "extra_models": sorted(model_sets[dataset] - reference_models),
                })
        if differences:
            raise ValueError(
                "The eight source datasets do not have identical model "
                "correctness/cost columns. A unified cascade requires a "
                "consistent candidate-model schema. Differences:\n"
                + json.dumps(differences, indent=2)
            )

    frames = harmonize_columns(selected_frames, preferred_columns or [])
    combined = pd.concat(frames, ignore_index=True, sort=False)

    expected_total = EXPECTED_TOTAL[split]
    if len(combined) != expected_total:
        raise RuntimeError(
            f"{split}: merged row count={len(combined)}, "
            f"expected {expected_total}."
        )

    if combined[ID_COLUMN].duplicated().any():
        examples = combined.loc[
            combined[ID_COLUMN].duplicated(keep=False),
            [SOURCE_DATASET_COLUMN, ID_COLUMN],
        ].head(10)
        raise ValueError(
            f"{split}: duplicate global IDs after merging:\n"
            f"{examples.to_string(index=False)}"
        )

    actual_counts = combined[SOURCE_DATASET_COLUMN].value_counts().to_dict()
    for dataset in DATASETS:
        actual = int(actual_counts.get(dataset, 0))
        expected = EXPECTED_PER_DATASET[split]
        if actual != expected:
            raise RuntimeError(
                f"{split}: {dataset} has {actual} merged rows; "
                f"expected {expected}."
            )

    model_columns = set()
    if model_sets:
        model_columns = model_sets[DATASETS[0]]

    return combined, audit_rows, model_columns


# =============================================================================
# 4. MAIN
# =============================================================================

def main():
    print("=" * 88)
    print("Build Mixed Dataset from ID Split Files")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"ID split directory: {ID_SPLIT_DIR}")
    print(f"Source cascade directory: {CASCADE_DATA_DIR}")
    print(f"Output metadata directory: {OUTPUT_METADATA_DIR}")
    print("=" * 88)

    if not OVERWRITE_OUTPUTS:
        existing = [path for path in OUTPUT_FILES.values() if path.exists()]
        if existing:
            raise FileExistsError(
                "Output files already exist and OVERWRITE_OUTPUTS=False:\n"
                + "\n".join(str(path) for path in existing)
            )

    # Load all ID files first and validate no overlap before reading large CSVs.
    id_frames = {
        split: read_id_file(split)
        for split in ("train", "validation", "test")
    }
    validate_split_independence(id_frames)

    CASCADE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_METADATA_DIR.mkdir(parents=True, exist_ok=True)

    all_audit_rows = []
    split_metadata = {}
    common_models = None

    for split in ("train", "validation", "test"):
        print(f"\nBuilding {split} split...", flush=True)

        combined, audit_rows, models = build_one_split(
            split=split,
            id_frame=id_frames[split],
        )

        output_path = OUTPUT_FILES[split]
        combined.to_csv(
            output_path,
            index=False,
            encoding=CSV_ENCODING,
        )

        # Read back the file and verify its IDs and row count.
        written = pd.read_csv(
            output_path,
            encoding=CSV_ENCODING,
            dtype={ID_COLUMN: "string"},
            low_memory=False,
        )
        if len(written) != EXPECTED_TOTAL[split]:
            raise RuntimeError(
                f"Output verification failed for {output_path}: "
                f"{len(written)} rows."
            )

        if set(written[ID_COLUMN].astype(str)) != set(
            id_frames[split][ID_COLUMN].astype(str)
        ):
            raise RuntimeError(
                f"Output ID verification failed for {output_path}."
            )

        if common_models is None:
            common_models = models
        elif models and common_models != models:
            raise RuntimeError("Model schema changed between output splits.")

        all_audit_rows.extend(audit_rows)
        split_metadata[split] = {
            "output_file": str(output_path),
            "rows": int(len(combined)),
            "dataset_counts": {
                dataset: int(
                    combined[SOURCE_DATASET_COLUMN].eq(dataset).sum()
                )
                for dataset in DATASETS
            },
            "sha256": sha256_file(output_path),
        }

        print(
            f"Saved {output_path} ({len(combined):,} rows)",
            flush=True,
        )

    if SAVE_AUDIT_FILES:
        audit = pd.DataFrame(all_audit_rows)
        audit.to_csv(
            OUTPUT_METADATA_DIR / "source_file_audit.csv",
            index=False,
            encoding=CSV_ENCODING,
        )

        count_rows = []
        for split in ("train", "validation", "test"):
            for dataset in DATASETS:
                count_rows.append({
                    "split": split,
                    "dataset": dataset,
                    "sample_count": EXPECTED_PER_DATASET[split],
                })
        pd.DataFrame(count_rows).to_csv(
            OUTPUT_METADATA_DIR / "split_counts.csv",
            index=False,
            encoding=CSV_ENCODING,
        )

    manifest = {
        "dataset_name": "Mixed_8Datasets",
        "datasets": DATASETS,
        "total_samples": 6400,
        "samples_per_dataset": 800,
        "split_ratio": "6:2:2",
        "samples_per_dataset_by_split": EXPECTED_PER_DATASET,
        "total_samples_by_split": EXPECTED_TOTAL,
        "id_column": ID_COLUMN,
        "source_dataset_column": SOURCE_DATASET_COLUMN,
        "candidate_model_count": len(common_models or []),
        "candidate_models": sorted(common_models or []),
        "mmstar_source_policy": (
            "MMStar source files must correspond to the rerandomized "
            "MMStar_new_split IDs used in the mixed ID files."
        ),
        "input_id_files": {
            split: str(path)
            for split, path in ID_FILES.items()
        },
        "source_files": {
            dataset: {
                split: str(path)
                for split, path in SOURCE_FILES[dataset].items()
            }
            for dataset in DATASETS
        },
        "outputs": split_metadata,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
    }

    (OUTPUT_METADATA_DIR / "mixed_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("Mixed dataset construction completed successfully.")
    print(f"Candidate models: {len(common_models or [])}")
    for split in ("train", "validation", "test"):
        print(
            f"{split:<12}: {EXPECTED_TOTAL[split]:>5,} rows -> "
            f"{OUTPUT_FILES[split]}"
        )
    print(f"Audit files: {OUTPUT_METADATA_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        traceback.print_exc()
        raise
