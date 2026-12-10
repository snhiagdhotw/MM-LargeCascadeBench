from pathlib import Path
from datetime import datetime
import json
import re
import numpy as np
import pandas as pd

# ============================================================
# USER CONFIGURATION
# ============================================================

VALIDATION_FILE = Path(r"D:\python\MM-LargeCascadeBench_test\dataset\cascade\SimpleVQA_val.csv")

METHOD_ORDER_FILES = {
    "method1": Path(r"D:\python\MM-LargeCascadeBench_test\code\stage II ordering_optimization\SimpleVQA\method1\exact_optimal_order.csv"),
    "method2": Path(r"D:\python\MM-LargeCascadeBench_test\code\stage II ordering_optimization\SimpleVQA\method2\exact_optimal_order.csv"),
    "method3": Path(r"D:\python\MM-LargeCascadeBench_test\code\stage II ordering_optimization\SimpleVQA\method3\exact_optimal_order.csv"),
    "method4": Path(r"D:\python\MM-LargeCascadeBench_test\code\stage II ordering_optimization\SimpleVQA\method4\exact_optimal_order.csv"),
}

PREDICTION_DIRS = {
    "lightgbm": Path(r"D:\python\MM-LargeCascadeBench_test\dataset\confidence\SimpleVQA\lightgbm\prediction"),
    "logistic_regression": Path(r"D:\python\MM-LargeCascadeBench_test\dataset\confidence\SimpleVQA\logistic_regression\prediction"),
    "mlp": Path(r"D:\python\MM-LargeCascadeBench_test\dataset\confidence\SimpleVQA\mlp\prediction"),
    "catboost": Path(r"D:\python\MM-LargeCascadeBench_test\dataset\confidence\SimpleVQA\catboost\prediction"),
    "ft_transformer": Path(r"D:\python\MM-LargeCascadeBench_test\dataset\confidence\SimpleVQA\ft_transformer\prediction"),
    "tabiclv2": Path(r"D:\python\MM-LargeCascadeBench_test\dataset\confidence\SimpleVQA\tabiclv2\prediction"),
}

FILE_OVERRIDES = {}
ID_COLUMN = "dataset_idx"
PREDICTION_LABEL_COLUMN = "correct"
CONFIDENCE_COLUMN_CANDIDATES = ["confidence", "confidence_raw", "predicted_confidence"]
DATASET_PREFIX = None

OUTPUT_ROOT = Path(r"D:\python\MM-LargeCascadeBench_test\code\stage III preparation\SimpleVQA")
CSV_ENCODING = "utf-8-sig"
COLUMNS_PER_MODEL = len(PREDICTION_DIRS) + 2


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
    raise ValueError(f"Unsupported file format: {suffix}")


def checked_ids(series, source):
    if series.isna().any():
        raise ValueError(f"{source}: sample IDs contain missing values.")
    ids = series.astype(str).str.strip()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{source}: sample IDs are blank or duplicated.")
    if DATASET_PREFIX is not None and not ids.str.startswith(DATASET_PREFIX).all():
        raise ValueError(f"{source}: sample IDs do not match DATASET_PREFIX.")
    return pd.Index(ids, name=ID_COLUMN)


def read_validation():
    frame = read_table(VALIDATION_FILE)
    frame.columns = [str(c).strip() for c in frame.columns]
    if ID_COLUMN not in frame:
        raise ValueError(f"Validation file is missing {ID_COLUMN}.")
    return frame


def load_order(path, method):
    frame = read_table(path)
    if len(frame) != 1:
        raise ValueError(f"{method}: exact optimal order file must contain one row.")
    positions = []
    for column in frame.columns:
        match = re.fullmatch(r"model_(\d+)", str(column))
        if match:
            positions.append((int(match.group(1)), column))
    positions.sort()
    if not positions or [p for p, _ in positions] != list(range(1, len(positions) + 1)):
        raise ValueError(f"{method}: expected continuous model_1, model_2, ... columns.")
    cols = [c for _, c in positions]
    if frame[cols].isna().any().any():
        raise ValueError(f"{method}: optimal order contains missing model names.")
    models = [str(frame.iloc[0][c]).strip() for c in cols]
    if any(not m for m in models) or len(models) != len(set(models)):
        raise ValueError(f"{method}: model names are blank or duplicated.")
    order_id = str(frame.iloc[0]["order_id"]) if "order_id" in frame else "exact_optimal_order"
    return models, order_id


def safe_model_name(model):
    return re.sub(r"[^\w.-]+", "_", model)


def find_prediction_file(predictor, model):
    override = FILE_OVERRIDES.get((predictor, model))
    if override is not None:
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(f"Prediction override not found: {path}")
        return path

    folder = PREDICTION_DIRS[predictor]
    if not folder.is_dir():
        raise FileNotFoundError(f"Prediction directory not found: {folder}")

    safe = safe_model_name(model)
    patterns = [
        re.compile(re.escape(safe) + r"(?:_[0-9a-fA-F]{8})?_validation\.csv$", re.I),
        re.compile(re.escape(safe) + r"_[0-9a-fA-F]{8}\.csv$", re.I),
    ]
    matches = [
        p for p in folder.glob("*.csv")
        if any(pattern.fullmatch(p.name) for pattern in patterns)
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"{predictor}/{model}: expected one prediction file, found {len(matches)}. "
            f"Directory: {folder}; matches: {matches}. Use FILE_OVERRIDES if needed."
        )
    return matches[0]


def load_prediction(path):
    frame = pd.read_csv(path, encoding=CSV_ENCODING, dtype={ID_COLUMN: str})
    frame.columns = [str(c).strip() for c in frame.columns]
    required = {ID_COLUMN, PREDICTION_LABEL_COLUMN}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    confidence_column = next(
        (c for c in CONFIDENCE_COLUMN_CANDIDATES if c in frame.columns), None
    )
    if confidence_column is None:
        raise ValueError(
            f"{path}: no raw confidence column found. "
            f"Expected one of {CONFIDENCE_COLUMN_CANDIDATES}; calibrated confidence is excluded."
        )

    ids = checked_ids(frame[ID_COLUMN], path)
    labels = frame[PREDICTION_LABEL_COLUMN].astype(str).str.strip().str.lower()
    labels = pd.to_numeric(labels.replace({"true": "1", "false": "0"}), errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{path}: correctness labels must be binary.")

    confidence = pd.to_numeric(frame[confidence_column], errors="raise").to_numpy(float)
    if not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError(f"{path}: confidence must be finite and within [0, 1].")

    result = pd.DataFrame({
        "correct": labels.astype(int).to_numpy(),
        "confidence": confidence
    }, index=ids)
    return result


def align_prediction(prediction, ids, source):
    missing = ids.difference(prediction.index)
    extra = prediction.index.difference(ids)
    if len(missing) or len(extra):
        raise ValueError(
            f"{source}: validation IDs mismatch. Missing={len(missing)}, extra={len(extra)}; "
            f"missing examples={missing[:5].tolist()}, extra examples={extra[:5].tolist()}."
        )
    return prediction.reindex(ids)


def parse_correct(series, column):
    values = series.astype(str).str.strip().str.lower()
    parsed = pd.to_numeric(values.replace({"true": "1", "false": "0"}), errors="raise")
    if not parsed.isin([0, 1]).all():
        raise ValueError(f"{column}: correctness values must be binary.")
    return parsed.astype(int)


def assemble_method(models, ids, original, cache):
    columns = {}
    order_rows = []
    source_rows = []

    for position, model in enumerate(models, 1):
        prefix = f"A{position}__{model}"
        label_col = f"{model}_correct"
        cost_col = f"{model}_cost"
        missing = {label_col, cost_col} - set(original.columns)
        if missing:
            raise ValueError(f"Validation source is missing {model} columns: {sorted(missing)}")

        truth = parse_correct(original[label_col], label_col)
        truth.index = ids

        cost = pd.to_numeric(original[cost_col], errors="raise").to_numpy(float)
        if not np.isfinite(cost).all() or (cost < 0).any():
            raise ValueError(f"{model}: cost contains invalid or negative values.")
        cost = pd.Series(cost, index=ids)

        for predictor in PREDICTION_DIRS:
            prediction, path = cache[(predictor, model)]
            prediction = align_prediction(prediction, ids, path)
            if not truth.equals(prediction["correct"]):
                bad = ids[truth.to_numpy() != prediction["correct"].to_numpy()]
                raise ValueError(
                    f"{model}/{predictor}: correctness labels differ from validation source. "
                    f"Examples: {bad[:5].tolist()}"
                )
            columns[f"{prefix}__{predictor}_confidence"] = prediction["confidence"]
            source_rows.append({
                "model": model,
                "predictor": predictor,
                "prediction_file": str(path),
                "validation_source_file": str(VALIDATION_FILE)
            })

        columns[f"{prefix}__correct"] = truth
        columns[f"{prefix}__cost"] = cost
        order_rows.append({
            "model_position": f"A{position}",
            "model_name": model,
            "first_output_column": 2 + COLUMNS_PER_MODEL * (position - 1),
            "last_output_column": 1 + COLUMNS_PER_MODEL * position,
            "columns_per_model": COLUMNS_PER_MODEL
        })

    table = pd.DataFrame(columns, index=ids).reset_index()
    expected = 1 + COLUMNS_PER_MODEL * len(models)
    if table.shape != (len(ids), expected):
        raise RuntimeError(f"Unexpected output shape {table.shape}; expected {len(ids)} x {expected}.")
    return table, pd.DataFrame(order_rows), pd.DataFrame(source_rows)


def main():
    print("=" * 70)
    print("Stage III Preparation: Validation Cascade Tables")
    print("=" * 70)

    original = read_validation()
    ids = checked_ids(original[ID_COLUMN], VALIDATION_FILE)
    original = original.copy()
    original.index = ids
    if original.empty:
        raise ValueError("Validation dataset is empty.")

    orders = {
        method: load_order(path, method)
        for method, path in METHOD_ORDER_FILES.items()
    }
    all_models = list(dict.fromkeys(
        model for models, _ in orders.values() for model in models
    ))

    print(f"Validation samples: {len(ids):,}")
    print(f"Unique models across methods: {len(all_models)}")
    print(f"Confidence predictors: {len(PREDICTION_DIRS)}")

    cache = {}
    for predictor, folder in PREDICTION_DIRS.items():
        if not folder.is_dir():
            raise FileNotFoundError(f"Prediction directory not found: {folder}")
        for model in all_models:
            path = find_prediction_file(predictor, model)
            cache[(predictor, model)] = (load_prediction(path), path)
        print(f"{predictor}: loaded {len(all_models)} validation prediction files.", flush=True)

    prepared = []
    for method, (models, order_id) in orders.items():
        table, mapping, sources = assemble_method(models, ids, original, cache)
        mapping.insert(0, "order_id", order_id)
        prepared.append((method, table, mapping, sources))
        print(f"{method}: {len(models)} models, {len(table)} samples, {len(table.columns)} columns.")

    output_dir = OUTPUT_ROOT / datetime.now().strftime("validation_%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=False)

    for method, table, mapping, sources in prepared:
        method_dir = output_dir / method
        method_dir.mkdir(parents=True, exist_ok=True)
        outputs = {
            f"{method}_validation_data.csv": table,
            f"{method}_model_order.csv": mapping,
            f"{method}_sources.csv": sources
        }
        for filename, data in outputs.items():
            path = method_dir / filename
            data.to_csv(path, index=False, encoding=CSV_ENCODING)
            print(f"Saved: {path}")

    metadata = {
        "validation_file": str(VALIDATION_FILE),
        "method_order_files": {name: str(path) for name, path in METHOD_ORDER_FILES.items()},
        "predictors": list(PREDICTION_DIRS),
        "validation_sample_count": len(ids),
        "unique_model_count": len(all_models),
        "columns_per_model": COLUMNS_PER_MODEL,
        "confidence_type": "raw uncalibrated confidence",
        "calibrated_confidence_included": False,
        "test_predictions_used": False
    }
    pd.DataFrame(
        [{"key": key, "value": json.dumps(value) if isinstance(value, (dict, list)) else value}
         for key, value in metadata.items()]
    ).to_csv(output_dir / "run_metadata.csv", index=False, encoding=CSV_ENCODING)

    print("\nStage III preparation completed.")
    print(f"Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
