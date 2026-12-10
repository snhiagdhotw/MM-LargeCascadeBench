from pathlib import Path
import ast, base64, gc, hashlib, io, json, re
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss, log_loss,
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef
)

# ============================================================
# USER CONFIGURATION
# ============================================================

TRAIN_FILE = Path(r"MM-LargeCascadeBench\dataset\cascade\MMMU_Pro_10c_train.csv")
VALIDATION_FILE = Path(r"MM-LargeCascadeBench\dataset\cascade\MMMU_Pro_10c_val.csv")
TEST_FILE = Path(r"MM-LargeCascadeBench\dataset\cascade\MMMU_Pro_10c_test.csv")

# One dataset TSV provides image and question information.
# Required columns: index, image, question, answer.
# Optional multiple-choice columns: A, B, C, D.
DATASET_TSV_FILE = Path(r"MM-LargeCascadeBench\dataset\pictures\MMMU_Pro_10c.tsv")

# Question text and image data are read from the same dataset TSV.
# Model responses and correctness labels are read from split CSV files.

# All outputs, trained models, evaluation reports, and reusable caches.
OUTPUT_DIR = Path(r"MM-LargeCascadeBench\dataset\confidence\MMMU_Pro_10c")
DATASET_NAME = "MMMU_Pro_10c"

PREDICTOR_NAME = "tabiclv2"

IMAGE_MODEL = "openai/clip-vit-base-patch32"
TEXT_MODEL = "BAAI/bge-m3"
DEVICE = "auto"                  # auto, cuda, cpu
BATCH_SIZE = 8
TEXT_MAX_LENGTH = 512
RANDOM_SEED = 42
ECE_BINS = 15
CONFIDENCE_THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
PCA_COMPONENTS = 256             # Used by TabICLv2 only.

ID_COLUMN = "dataset_idx"
CACHE_DIR = OUTPUT_DIR / "cache"
PREDICTOR_OUTPUT_DIR = OUTPUT_DIR / PREDICTOR_NAME


def digest(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def save_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def resolve_device():
    import torch
    if DEVICE == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if DEVICE.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return DEVICE


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    return pd.read_csv(path, encoding="utf-8-sig", dtype={ID_COLUMN: "string"},
                       keep_default_na=False, low_memory=False)


def local_id(value):
    prefix = DATASET_NAME + "_"
    value = str(value).strip()
    if not value.startswith(prefix):
        raise ValueError(f"ID '{value}' does not start with '{prefix}'.")
    return value[len(prefix):]

def normalize_question_text(text):
    """Normalize Excel escape markers for question consistency checks."""

    import re

    text = str(text)

    # Remove Excel carriage-return escape markers.
    text = text.replace("_x000D_", "")

    # Normalize whitespace.
    text = text.replace("\r\n", " ")
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")

    text = re.sub(r"\s+", " ", text).strip()

    return text

def load_data():
    for path in (TRAIN_FILE, VALIDATION_FILE, TEST_FILE, DATASET_TSV_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    frames = {
        "train": read_csv(TRAIN_FILE),
        "validation": read_csv(VALIDATION_FILE),
        "test": read_csv(TEST_FILE),
    }

    # The same TSV supplies image data and question text.
    dataset_table = pd.read_csv(
        DATASET_TSV_FILE,
        sep="\t",
        dtype=str,
        keep_default_na=False
    )

    required_tsv_columns = {"index", "image", "question"}
    missing_tsv_columns = required_tsv_columns - set(dataset_table.columns)
    if missing_tsv_columns:
        raise ValueError(
            f"Dataset TSV is missing required columns: {sorted(missing_tsv_columns)}"
        )

    if dataset_table["index"].duplicated().any():
        raise ValueError("Dataset TSV contains duplicate index values.")

    dataset_table["index"] = dataset_table["index"].astype(str).str.strip()
    dataset_table.set_index("index", drop=False, inplace=True)

    # Resolve both common ID conventions:
    # 1) CSV dataset_idx includes the dataset prefix.
    # 2) TSV index contains either the local ID or the full dataset_idx.
    split_id_sets = {}
    for split, frame in frames.items():
        required_csv_columns = {ID_COLUMN, "question"}
        missing_csv_columns = required_csv_columns - set(frame.columns)
        if missing_csv_columns:
            raise ValueError(
                f"{split} CSV is missing required columns: "
                f"{sorted(missing_csv_columns)}"
            )

        if frame[ID_COLUMN].duplicated().any():
            raise ValueError(f"{split} CSV contains duplicate sample IDs.")

        full_ids = frame[ID_COLUMN].astype(str).str.strip().tolist()
        local_ids = [local_id(value) for value in full_ids]
        resolved_tsv_ids = []

        for full_id, short_id in zip(full_ids, local_ids):
            # Some datasets, including BLINK_val, store a split prefix
            # in the TSV index (for example, val_<local_id>).
            candidates = [
                short_id,
                full_id,
                f"val_{short_id}",
                f"test_{short_id}",
                f"train_{short_id}",
            ]

            matched_id = next(
                (candidate for candidate in candidates
                 if candidate in dataset_table.index),
                None
            )

            if matched_id is None:
                raise ValueError(
                    f"{split} sample ID could not be matched to the dataset TSV. "
                    f"CSV dataset_idx='{full_id}', tried TSV index values "
                    f"{candidates}. "
                    f"Example TSV indices: {dataset_table.index[:10].tolist()}"
                )

            resolved_tsv_ids.append(matched_id)

        split_id_sets[split] = set(local_ids)
        source = dataset_table.loc[resolved_tsv_ids]

        # Validate question alignment only.
        # The answer fields may differ between the benchmark CSV and source TSV.
        # Standard answers are not used as model features or confidence labels.
        csv_questions = (
            frame["question"]
            .apply(normalize_question_text)
            .to_numpy()
        )

        tsv_questions = (
            source["question"]
            .apply(normalize_question_text)
            .to_numpy()
        )
        if not np.array_equal(csv_questions, tsv_questions):
            mismatch_positions = np.flatnonzero(
                csv_questions != tsv_questions
            )[:10]
            examples = [
                {
                    "csv_id": full_ids[index],
                    "tsv_id": resolved_tsv_ids[index],
                    "csv_question": csv_questions[index][:200],
                    "tsv_question": tsv_questions[index][:200],
                }
                for index in mismatch_positions
            ]
            raise ValueError(
                f"{split} CSV and dataset TSV have mismatched questions. "
                f"Examples: {examples}"
            )

        # Build the question prompt from the TSV, not from the split CSV.
        option_columns = [
            column for column in ("A", "B", "C", "D")
            if column in source.columns
        ]
        frame["_local_id"] = local_ids
        frame["_tsv_id"] = resolved_tsv_ids
        frame["_prompt"] = [
            str(row["question"]) + "\n" + "\n".join(
                f"{column}. {row[column]}"
                for column in option_columns
                if str(row[column]).strip()
            )
            for _, row in source.iterrows()
        ]

    split_names = list(split_id_sets)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            left, right = split_names[i], split_names[j]
            overlap = split_id_sets[left] & split_id_sets[right]
            if overlap:
                raise ValueError(
                    f"Sample ID overlap between {left} and {right}: "
                    f"{sorted(overlap)[:10]}"
                )

    models = [
        column[:-len("_correct")]
        for column in frames["train"].columns
        if column.endswith("_correct")
    ]
    if not models:
        raise ValueError("No model label columns ending in '_correct' were found.")

    for model in models:
        for split, frame in frames.items():
            for column in (f"{model}_correct", f"{model}_prediction"):
                if column not in frame.columns:
                    raise ValueError(
                        f"{split} CSV is missing required model column: {column}"
                    )

            labels = pd.to_numeric(
                frame[f"{model}_correct"].replace({
                    "True": 1, "False": 0, "TRUE": 1, "FALSE": 0,
                    "true": 1, "false": 0
                }),
                errors="raise"
            )
            if not labels.isin([0, 1]).all():
                raise ValueError(
                    f"{split}/{model}_correct must contain only binary 0/1 labels."
                )
            frame[f"{model}_correct"] = labels.astype(int)

    print(f"Dataset: {DATASET_NAME}; models: {len(models)}")
    for split, frame in frames.items():
        print(f"{split}: {len(frame):,} rows")
    print(f"Dataset TSV: {DATASET_TSV_FILE}")

    return frames, dataset_table, models


def image_bytes(value, table, root, seen=None):
    value = str(value).strip()
    seen = set() if seen is None else seen
    if not value:
        raise ValueError("Empty image value.")
    if value.startswith("["):
        items = ast.literal_eval(value)
        if not isinstance(items, list) or not items:
            raise ValueError("Invalid image list.")
        return [b for item in items for b in image_bytes(item, table, root, seen.copy())]
    if value in table.index:
        if value in seen:
            raise ValueError("Circular image index reference.")
        return image_bytes(table.at[value, "image"], table, root, seen | {value})
    if len(value) < 2048 and not value.startswith("data:"):
        p = Path(value)
        for candidate in (p, root / p, root / "images" / DATASET_NAME / p):
            if candidate.is_file():
                return [candidate.read_bytes()]
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    try:
        return [base64.b64decode(re.sub(r"\s+", "", value), validate=True)]
    except Exception as exc:
        raise ValueError("Image value is not valid base64 or a resolvable path/index.") from exc


def extract_features(frames, image_table, device):
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    from sentence_transformers import SentenceTransformer

    all_frame = pd.concat([frames["train"], frames["validation"], frames["test"]], ignore_index=True)
    ids = all_frame["_local_id"].tolist()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    decoded = CACHE_DIR / "decoded_images"
    decoded.mkdir(parents=True, exist_ok=True)

    paths_by_id = {}
    image_hash_cache = {}
    unique_rows = all_frame.drop_duplicates("_local_id")
    for _, row in unique_rows.iterrows():
        local = row["_local_id"]
        value = image_table.at[row["_tsv_id"], "image"]
        source_key = digest(value)
        if source_key in image_hash_cache:
            paths_by_id[local] = image_hash_cache[source_key]
            continue
        paths = []
        for raw in image_bytes(value, image_table, DATASET_TSV_FILE.parent):
            with Image.open(io.BytesIO(raw)) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                pixel_hash = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                path = decoded / f"{pixel_hash}.png"
                if not path.exists():
                    image.save(path)
            paths.append(path)
        paths_by_id[local] = paths
        image_hash_cache[source_key] = paths

    clip_cache = CACHE_DIR / ("clip_" + digest(IMAGE_MODEL)[:16])
    clip_cache.mkdir(exist_ok=True)
    unique_paths = sorted({p for values in paths_by_id.values() for p in values})
    todo = [p for p in unique_paths if not (clip_cache / f"{p.stem}.npy").exists()]
    if todo:
        processor = CLIPImageProcessor.from_pretrained(IMAGE_MODEL)
        vision = CLIPVisionModelWithProjection.from_pretrained(IMAGE_MODEL).to(device).eval()
        for start in range(0, len(todo), BATCH_SIZE):
            batch_paths = todo[start:start+BATCH_SIZE]
            images = []
            for path in batch_paths:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.inference_mode():
                vectors = vision(**inputs).image_embeds
                vectors = torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()
            for path, vector in zip(batch_paths, vectors):
                np.save(clip_cache / f"{path.stem}.npy", vector.astype(np.float32))
            print(f"CLIP image cache: {min(start+len(batch_paths),len(todo))}/{len(todo)}")
        del vision, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    image_vectors = []
    for local in ids:
        vectors = [np.load(clip_cache / f"{p.stem}.npy", allow_pickle=False)
                   for p in paths_by_id[local]]
        vector = np.mean(vectors, axis=0)
        image_vectors.append(vector / max(float(np.linalg.norm(vector)), 1e-12))
    image_vectors = np.asarray(image_vectors, dtype=np.float32)

    text_cache = CACHE_DIR / ("bge_" + digest(TEXT_MODEL + str(TEXT_MAX_LENGTH) + "_headtail_v1")[:16])
    text_cache.mkdir(exist_ok=True)
    encoder = SentenceTransformer(TEXT_MODEL, device=device)
    encoder.max_seq_length = TEXT_MAX_LENGTH

    def encode_cached(texts):
        texts = [str(x) for x in texts]
        keys = [digest(x) for x in texts]
        missing = {}
        for key, text in zip(keys, texts):
            if not (text_cache / f"{key}.npy").exists():
                missing[key] = text
        if missing:
            items = list(missing.items())
            for start in range(0, len(items), BATCH_SIZE):
                batch = items[start:start+BATCH_SIZE]
                trimmed = []
                limit = TEXT_MAX_LENGTH - 8
                for _, text in batch:
                    token_ids = encoder.tokenizer.encode(text, add_special_tokens=False, truncation=False)
                    if len(token_ids) > limit:
                        token_ids = token_ids[:limit//2] + token_ids[-(limit-limit//2):]
                        text = encoder.tokenizer.decode(token_ids, skip_special_tokens=True)
                    trimmed.append(text)
                vectors = encoder.encode(trimmed, batch_size=BATCH_SIZE,
                    normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
                for (key, _), vector in zip(batch, vectors):
                    np.save(text_cache / f"{key}.npy", vector.astype(np.float32))
        return np.stack([np.load(text_cache / f"{key}.npy", allow_pickle=False) for key in keys])

    question_vectors = encode_cached(all_frame["_prompt"].tolist())
    response_vectors = {}
    for model in [c[:-11] for c in all_frame.columns if c.endswith("_prediction")]:
        response_vectors[model] = encode_cached(all_frame[f"{model}_prediction"].astype(str).tolist())

    del encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return all_frame, image_vectors, question_vectors, response_vectors


def make_features(image, question, response, raw):
    lengths = np.asarray([
        [np.log1p(len(str(x))), np.log1p(len(str(x).split())), int(not str(x).strip())]
        for x in raw
    ], dtype=np.float32)
    similarity = np.sum(question * response, axis=1, keepdims=True)
    return np.hstack([image, question, response, similarity, lengths]).astype(np.float32)


def calibration_metrics(y, p):
    edges = np.linspace(0, 1, ECE_BINS + 1)
    bins = np.searchsorted(edges[1:-1], p, side="right")
    ece = 0.0
    mce = 0.0
    for index in range(ECE_BINS):
        mask = bins == index
        if mask.any():
            gap = abs(float(y[mask].mean()) - float(p[mask].mean()))
            ece += float(mask.mean()) * gap
            mce = max(mce, gap)
    return ece, mce


def evaluate(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1-1e-7)
    both = len(np.unique(y)) == 2
    ece, mce = calibration_metrics(y, p)
    pred = (p >= 0.5).astype(int)
    result = {
        "n": len(y), "positive_count": int(y.sum()), "actual_accuracy": float(y.mean()),
        "mean_confidence": float(p.mean()),
        "AUROC": float(roc_auc_score(y, p)) if both else np.nan,
        "AUPRC": float(average_precision_score(y, p)) if both else np.nan,
        "Brier_score": float(brier_score_loss(y, p)),
        "Log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ECE": ece, "MCE": mce,
        "Accuracy_at_0.5": float(accuracy_score(y, pred)),
        "Balanced_accuracy_at_0.5": float(balanced_accuracy_score(y, pred)),
        "Precision_at_0.5": float(precision_score(y, pred, zero_division=0)),
        "Recall_at_0.5": float(recall_score(y, pred, zero_division=0)),
        "F1_at_0.5": float(f1_score(y, pred, zero_division=0)),
        "MCC_at_0.5": float(matthews_corrcoef(y, pred)),
    }
    coverage = []
    for threshold in CONFIDENCE_THRESHOLDS:
        accepted = p >= threshold
        coverage.append({
            "threshold": threshold,
            "coverage": float(accepted.mean()),
            "accepted_count": int(accepted.sum()),
            "accepted_accuracy": float(y[accepted].mean()) if accepted.any() else np.nan,
            "accepted_error_rate": float(1-y[accepted].mean()) if accepted.any() else np.nan,
        })
    return result, coverage


from lightgbm import LGBMClassifier

from tabicl import TabICLClassifier
import joblib

def fit_predictor(X_train, y_train, X_val, X_test, device):
    if len(np.unique(y_train)) < 2:
        p = float(y_train.mean())
        return None, np.full(len(X_val), p), np.full(len(X_test), p), {"constant": p}

    n_components = min(PCA_COMPONENTS, len(X_train)-1, X_train.shape[1])
    if n_components < 1:
        raise ValueError("Insufficient training samples for PCA.")

    # Cache the PCA-transformed features using a hash of all input matrices.
    cache_key = digest(
        str(n_components) +
        hashlib.sha256(np.ascontiguousarray(X_train).tobytes()).hexdigest() +
        hashlib.sha256(np.ascontiguousarray(X_val).tobytes()).hexdigest() +
        hashlib.sha256(np.ascontiguousarray(X_test).tobytes()).hexdigest()
    )
    pca_cache = CACHE_DIR / "tabiclv2_pca_cache"
    pca_cache.mkdir(parents=True, exist_ok=True)
    cache_file = pca_cache / f"{cache_key}.npz"

    if cache_file.exists():
        cached = np.load(cache_file, allow_pickle=False)
        Xtr, Xva, Xte = cached["X_train"], cached["X_val"], cached["X_test"]
        scaler = StandardScaler()
        scaler.mean_ = cached["scaler_mean"]
        scaler.scale_ = cached["scaler_scale"]
        scaler.var_ = cached["scaler_var"]
        scaler.n_features_in_ = len(scaler.mean_)
        scaler.n_samples_seen_ = len(X_train)
        pca = PCA(n_components=n_components)
        pca.components_ = cached["pca_components"]
        pca.mean_ = cached["pca_mean"]
        pca.explained_variance_ = cached["pca_explained_variance"]
        pca.explained_variance_ratio_ = cached["pca_explained_variance_ratio"]
        pca.singular_values_ = cached["pca_singular_values"]
        pca.n_components_ = n_components
        pca.n_features_in_ = Xtr.shape[1] if False else len(pca.mean_)
    else:
        scaler = StandardScaler()
        Xtr_scaled = scaler.fit_transform(X_train)
        Xva_scaled = scaler.transform(X_val)
        Xte_scaled = scaler.transform(X_test)
        pca = PCA(n_components=n_components, svd_solver="randomized",
                  random_state=RANDOM_SEED)
        Xtr = pca.fit_transform(Xtr_scaled).astype(np.float32)
        Xva = pca.transform(Xva_scaled).astype(np.float32)
        Xte = pca.transform(Xte_scaled).astype(np.float32)
        np.savez_compressed(
            cache_file, X_train=Xtr, X_val=Xva, X_test=Xte,
            scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
            scaler_var=scaler.var_, pca_components=pca.components_,
            pca_mean=pca.mean_, pca_explained_variance=pca.explained_variance_,
            pca_explained_variance_ratio=pca.explained_variance_ratio_,
            pca_singular_values=pca.singular_values_
        )

    clf = TabICLClassifier(
        n_estimators=1, batch_size=1, kv_cache=False,
        checkpoint_version="tabicl-classifier-v2-20260212.ckpt",
        device=device, use_fa3=False, random_state=RANDOM_SEED,
        n_jobs=4, verbose=True
    )
    clf.fit(Xtr, y_train)

    def predict(array):
        values = []
        class_index = list(clf.classes_).index(1)
        for start in range(0, len(array), 64):
            probabilities = clf.predict_proba(array[start:start+64])
            values.extend(probabilities[:, class_index].tolist())
        return np.asarray(values, dtype=float)

    return clf, predict(Xva), predict(Xte), {
        "scaler": scaler, "pca": pca, "pca_components": n_components
    }


def save_predictor(predictor, metadata, path):
    import joblib
    if predictor is None:
        joblib.dump({"predictor": None, "metadata": metadata}, path)
        return
    predictor_path = path.with_suffix(".tabicl.pkl")
    predictor.save(str(predictor_path), save_model_weights=False,
                   save_training_data=True, save_kv_cache=False)
    joblib.dump({"predictor_file": predictor_path.name, "metadata": metadata}, path)



def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTOR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = resolve_device()
    frames, image_table, models = load_data()
    all_frame, image, question, response_cache = extract_features(
        frames, image_table, device
    )
    n_train = len(frames["train"])
    n_val = len(frames["validation"])
    val_end = n_train + n_val

    metric_rows, coverage_rows = [], []
    prediction_dir = PREDICTOR_OUTPUT_DIR / "prediction"
    model_dir = PREDICTOR_OUTPUT_DIR / "model"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    for number, model_name in enumerate(models, 1):
        print(f"\n[{number}/{len(models)}] {PREDICTOR_NAME}: {model_name}")
        raw = all_frame[f"{model_name}_prediction"].astype(str).tolist()
        X = make_features(image, question, response_cache[model_name], raw)
        X_train, X_val, X_test = X[:n_train], X[n_train:val_end], X[val_end:]
        y_train = frames["train"][f"{model_name}_correct"].to_numpy(dtype=int)
        y_val = frames["validation"][f"{model_name}_correct"].to_numpy(dtype=int)
        y_test = frames["test"][f"{model_name}_correct"].to_numpy(dtype=int)

        predictor, p_val, p_test, metadata = fit_predictor(
            X_train, y_train, X_val, X_test, device
        )
        safe = re.sub(r"[^\w.-]+", "_", model_name)
        save_predictor(predictor, metadata, model_dir / f"{safe}.model")

        for split, frame, y, p in (
            ("validation", frames["validation"], y_val, p_val),
            ("test", frames["test"], y_test, p_test),
        ):
            pred = pd.DataFrame({
                ID_COLUMN: frame[ID_COLUMN].astype(str).to_numpy(),
                "confidence": p,
                "correct": y,
                "predicted_correct_at_0.5": (p >= 0.5).astype(int),
            })
            save_csv(pred, prediction_dir / f"{safe}_{split}.csv")
            scores, coverage = evaluate(y, p)
            metric_rows.append({
                "predictor": PREDICTOR_NAME, "model": model_name, "split": split, **scores
            })
            for item in coverage:
                coverage_rows.append({
                    "predictor": PREDICTOR_NAME, "model": model_name, "split": split, **item
                })
            print(f"{split}: AUROC={scores['AUROC']:.5f}, AUPRC={scores['AUPRC']:.5f}, "
                  f"Brier={scores['Brier_score']:.5f}, ECE={scores['ECE']:.5f}")

        save_csv(pd.DataFrame(metric_rows), PREDICTOR_OUTPUT_DIR / "evaluation_metrics.csv")
        save_csv(pd.DataFrame(coverage_rows), PREDICTOR_OUTPUT_DIR / "coverage_risk_metrics.csv")
        del predictor, X
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    config = {
        "predictor": PREDICTOR_NAME, "dataset": DATASET_NAME,
        "train_file": str(TRAIN_FILE), "validation_file": str(VALIDATION_FILE),
        "test_file": str(TEST_FILE), "dataset_tsv_file": str(DATASET_TSV_FILE),
        "text_source": "question and options from the same dataset TSV; model predictions from split CSV files", "image_model": IMAGE_MODEL,
        "text_model": TEXT_MODEL, "device": device, "seed": RANDOM_SEED,
    }
    (PREDICTOR_OUTPUT_DIR / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nCompleted. Predictor outputs: {PREDICTOR_OUTPUT_DIR}")
    print(f"Shared feature cache: {CACHE_DIR}")


if __name__ == "__main__":
    main()
