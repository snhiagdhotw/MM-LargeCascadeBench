"""
Train and evaluate KNN, LightGBM, and CatBoost routers for MM-LargeCascadeBench.

For each dataset:
    1. Load the Method 2 candidate-model set from its Stage II exact-order CSV.
    2. Load train/validation/test cascade CSVs containing per-model correctness
       labels and actual per-question costs.
    3. Reuse existing CLIP/SigLIP image embeddings and BGE-M3 question embeddings.
       This script never loads or runs CLIP, SigLIP, or BGE-M3 encoders.
    4. Train three routers using train labels only.
    5. Select hyperparameters using validation routing accuracy only.
    6. Route each test question to the candidate with the highest predicted
       probability of correctness.
    7. Evaluate the selected model's actual test correctness and actual test cost.
    8. Compare the three routers with the six Method 2 confidence cascades
       already recorded in the latest test_summary.csv.

Router definitions:
    KNN:
        One multi-output KNN router. The same nearest training questions are
        used to estimate the correctness probability of every candidate model.

    LightGBM:
        One shared binary classifier trained on question-model pairs.
        Candidate model identity is encoded as one-hot features.

    CatBoost:
        One shared binary classifier trained on question-model pairs.
        Candidate model identity is supplied as a categorical feature.

The shared LightGBM/CatBoost pairwise formulation makes candidate-model
probabilities come from the same predictor, reducing cross-model probability
scale differences that can occur when fitting an independent classifier for
each candidate model.

No candidate answer, response embedding, test label, or test cost is used as
a routing input. Actual test cost is read only after the router has selected
the model.

Dependencies:
    numpy, pandas, scikit-learn, lightgbm, catboost, pillow, joblib, matplotlib
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime
import ast
import base64
import hashlib
import io
import json
import re
import sys
import time
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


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

ROUTERS = ["knn", "lightgbm", "catboost"]

ID_COLUMN = "dataset_idx"
CSV_ENCODING = "utf-8-sig"

# -------------------------------------------------------------------------
# Dataset files
# -------------------------------------------------------------------------

CASCADE_DATA_DIR = PROJECT_ROOT / "dataset" / "cascade"
PICTURE_DATA_DIR = PROJECT_ROOT / "dataset" / "pictures"

TRAIN_FILES = {
    dataset: CASCADE_DATA_DIR / f"{dataset}_train.csv"
    for dataset in DATASETS
}
VALIDATION_FILES = {
    dataset: CASCADE_DATA_DIR / f"{dataset}_val.csv"
    for dataset in DATASETS
}
TEST_FILES = {
    dataset: CASCADE_DATA_DIR / f"{dataset}_test.csv"
    for dataset in DATASETS
}

# BLINK_val is stored in the original benchmark TSV as BLINK.tsv.
DATASET_TSV_FILES = {
    dataset: PICTURE_DATA_DIR / (
        "BLINK.tsv" if dataset == "BLINK_val" else f"{dataset}.tsv"
    )
    for dataset in DATASETS
}

# -------------------------------------------------------------------------
# Method 2 candidate-model files
# -------------------------------------------------------------------------
# Expected Stage II output layout:
#   code/stage II ordering_optimization/<Dataset>/method2/exact_optimal_order.csv
#
# The exact optimal order file contains model_1, model_2, ..., model_K.
# Its model set is the Method 2 candidate set. Routing ignores the order itself.
STAGE2_ROOT = PROJECT_ROOT / "code" / "stage II ordering_optimization"

METHOD2_ORDER_FILES = {
    dataset: (
        STAGE2_ROOT / dataset / "method2" / "exact_optimal_order.csv"
    )
    for dataset in DATASETS
}

# -------------------------------------------------------------------------
# Existing image/text feature caches
# -------------------------------------------------------------------------
# Cache convention follows the existing confidence-predictor scripts:
#   dataset/confidence/<Dataset>/cache/clip_<SHA256(image_model)[:16]>/
#   dataset/confidence/<Dataset>/cache/bge_<SHA256(text_model+length+mode)[:16]>/
#
# The feature files are keyed by image-pixel SHA256 and prompt-text SHA256.
# Override individual paths below only if a dataset's cache uses another path.
FEATURE_CACHE_ROOT = PROJECT_ROOT / "dataset" / "confidence"

IMAGE_MODEL_BY_DATASET = {
    dataset: "openai/clip-vit-base-patch32"
    for dataset in DATASETS
}
TEXT_MODEL = "BAAI/bge-m3"
TEXT_MAX_LENGTH = 512
TEXT_TRUNCATION_MODE = "_headtail_v1"

IMAGE_FEATURE_DIR_OVERRIDES = {}
TEXT_FEATURE_DIR_OVERRIDES = {}

# Existing confidence-feature prompts were constructed from the TSV question
# plus these available option columns. Keep this list aligned with the feature
# extraction scripts that created the existing BGE-M3 cache.
PROMPT_OPTION_COLUMNS = ("A", "B", "C", "D")

# -------------------------------------------------------------------------
# Existing cascade evaluation summaries
# -------------------------------------------------------------------------
# The latest valid file is selected from:
#   code/evaluation/<Dataset>/test_evaluation_<timestamp>/test_summary.csv
#
# The file must contain the six Method 2 confidence-cascade rows.
EVALUATION_ROOT = PROJECT_ROOT / "code" / "evaluation"
REQUIRE_CASCADE_COMPARISON = True
VALIDATE_CASCADE_TEST_IDS = True

# -------------------------------------------------------------------------
# Router training and hyperparameter search
# -------------------------------------------------------------------------

RANDOM_SEED = 42
N_JOBS = 4

# KNN uses cosine distance over the concatenated, row-normalized image/text
# embeddings. Configurations are ordered from smoother/simpler to more flexible.
KNN_CONFIGS = [
    {"n_neighbors": 30, "weights": "uniform"},
    {"n_neighbors": 30, "weights": "distance"},
    {"n_neighbors": 15, "weights": "uniform"},
    {"n_neighbors": 15, "weights": "distance"},
    {"n_neighbors": 5, "weights": "uniform"},
    {"n_neighbors": 5, "weights": "distance"},
]

# LightGBM and CatBoost each train one shared classifier on (question, model)
# pairs. The model identity is included as an input feature.
LIGHTGBM_CONFIGS = [
    {"n_estimators": 200, "num_leaves": 15, "learning_rate": 0.05},
    {"n_estimators": 400, "num_leaves": 15, "learning_rate": 0.05},
    {"n_estimators": 200, "num_leaves": 31, "learning_rate": 0.05},
    {"n_estimators": 400, "num_leaves": 31, "learning_rate": 0.05},
]

CATBOOST_CONFIGS = [
    {"iterations": 200, "depth": 4, "learning_rate": 0.05},
    {"iterations": 400, "depth": 4, "learning_rate": 0.05},
    {"iterations": 200, "depth": 6, "learning_rate": 0.05},
    {"iterations": 400, "depth": 6, "learning_rate": 0.05},
]

# If validation routing accuracy ties, keep the first configuration in the
# grids above. The grids are ordered from lower to higher model complexity.

# -------------------------------------------------------------------------
# Output
# -------------------------------------------------------------------------

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "code"
    / "evaluation"
    / "routing_vs_method2_cascade"
)
FIGURE_FORMATS = ["png", "pdf", "svg"]
FIGURE_DPI = 300
CSV_ENCODING_OUTPUT = "utf-8-sig"
SAVE_ROUTER_MODELS = True
SAVE_PER_SAMPLE_PREDICTIONS = True


# =============================================================================
# 2. GENERAL HELPERS
# =============================================================================

def sha256_text(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def normalize_id(value) -> str:
    if pd.isna(value):
        raise ValueError("Sample ID contains a missing value.")
    value = str(value).strip()
    if not value:
        raise ValueError("Sample ID is blank.")
    if re.fullmatch(r"-?\d+\.0+", value):
        value = value.split(".")[0]
    return value


def normalize_question(value) -> str:
    text = str(value)
    text = text.replace("_x000D_", " ")
    text = text.replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def read_split_csv(path: Path, split_name: str) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"{split_name} CSV not found: {path}")

    frame = pd.read_csv(
        path,
        encoding=CSV_ENCODING,
        dtype={ID_COLUMN: "string"},
        keep_default_na=False,
        low_memory=False,
    )
    frame.columns = [str(column).strip() for column in frame.columns]

    if frame.empty:
        raise ValueError(f"{split_name} CSV is empty: {path}")
    required_columns = {ID_COLUMN, "question"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{path} is missing required columns: {sorted(missing_columns)}"
        )

    frame[ID_COLUMN] = frame[ID_COLUMN].map(normalize_id)
    if frame[ID_COLUMN].duplicated().any():
        raise ValueError(f"{path} contains duplicate sample IDs.")

    return frame


def parse_binary(series: pd.Series, label: str) -> np.ndarray:
    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .replace({"true": "1", "false": "0"})
    )
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)

    if not np.isfinite(numeric).all() or not np.isin(numeric, [0, 1]).all():
        raise ValueError(f"{label} must contain only binary 0/1 values.")

    return numeric.astype(np.int8)


def parse_cost(series: pd.Series, label: str) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric < 0).any():
        raise ValueError(
            f"{label} contains missing, non-finite, or negative costs."
        )
    return numeric.astype(np.float64)


def save_csv(frame: pd.DataFrame, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding=CSV_ENCODING_OUTPUT)


def read_csv_required(path: Path, label: str) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    frame = pd.read_csv(path, encoding=CSV_ENCODING, low_memory=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty:
        raise ValueError(f"{label} is empty: {path}")
    return frame


def row_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def get_feature_cache_dirs(dataset: str) -> tuple[Path, Path]:
    cache_root = FEATURE_CACHE_ROOT / dataset / "cache"
    image_model = IMAGE_MODEL_BY_DATASET[dataset]

    image_default = cache_root / (
        "clip_" + sha256_text(image_model)[:16]
    )
    text_default = cache_root / (
        "bge_"
        + sha256_text(
            TEXT_MODEL + str(TEXT_MAX_LENGTH) + TEXT_TRUNCATION_MODE
        )[:16]
    )

    image_dir = Path(
        IMAGE_FEATURE_DIR_OVERRIDES.get(dataset, image_default)
    )
    text_dir = Path(
        TEXT_FEATURE_DIR_OVERRIDES.get(dataset, text_default)
    )
    return image_dir, text_dir


# =============================================================================
# 3. LOAD SPLITS AND METHOD 2 CANDIDATE MODELS
# =============================================================================

def load_method2_candidates(dataset: str) -> list[str]:
    path = Path(METHOD2_ORDER_FILES[dataset])
    if not path.is_file():
        raise FileNotFoundError(
            f"Method 2 exact-order file not found: {path}\n"
            "Update METHOD2_ORDER_FILES to the Stage II method2/"
            "exact_optimal_order.csv path for this dataset."
        )

    table = pd.read_csv(path, encoding=CSV_ENCODING, low_memory=False)
    table.columns = [str(column).strip() for column in table.columns]

    if len(table) != 1:
        raise ValueError(
            f"{path} must contain exactly one exact-optimal-order row; "
            f"found {len(table)}."
        )

    position_columns = []
    for column in table.columns:
        match = re.fullmatch(r"model_(\d+)", str(column))
        if match:
            position_columns.append((int(match.group(1)), column))
    position_columns.sort()

    if not position_columns:
        raise ValueError(f"{path} has no model_1, model_2, ... columns.")

    expected_positions = list(range(1, len(position_columns) + 1))
    actual_positions = [position for position, _ in position_columns]
    if actual_positions != expected_positions:
        raise ValueError(f"{path} has non-contiguous model position columns.")

    models = []
    for _, column in position_columns:
        value = table.iloc[0][column]
        if pd.isna(value) or not str(value).strip():
            raise ValueError(f"{path} contains a blank candidate model.")
        models.append(str(value).strip())

    if len(models) != len(set(models)):
        raise ValueError(f"{path} contains duplicate candidate models.")

    return models


def load_dataset_splits(dataset: str):
    frames = {
        "train": read_split_csv(TRAIN_FILES[dataset], f"{dataset}/train"),
        "validation": read_split_csv(
            VALIDATION_FILES[dataset], f"{dataset}/validation"
        ),
        "test": read_split_csv(TEST_FILES[dataset], f"{dataset}/test"),
    }

    split_ids = {
        name: set(frame[ID_COLUMN].tolist())
        for name, frame in frames.items()
    }
    split_names = list(split_ids)
    for left_index in range(len(split_names)):
        for right_index in range(left_index + 1, len(split_names)):
            left = split_names[left_index]
            right = split_names[right_index]
            overlap = split_ids[left] & split_ids[right]
            if overlap:
                raise ValueError(
                    f"{dataset}: ID leakage between {left} and {right}: "
                    f"{sorted(overlap)[:10]}"
                )

    candidates = load_method2_candidates(dataset)

    train_models = {
        column[:-len("_correct")]
        for column in frames["train"].columns
        if column.endswith("_correct")
    }
    for model in candidates:
        if model not in train_models:
            raise ValueError(
                f"{dataset}: Method 2 candidate '{model}' has no "
                f"{model}_correct column in the training CSV."
            )

    for split_name, frame in frames.items():
        missing_columns = []
        for model in candidates:
            for suffix in ("_correct", "_cost"):
                column = f"{model}{suffix}"
                if column not in frame.columns:
                    missing_columns.append(column)
        if missing_columns:
            raise ValueError(
                f"{dataset}/{split_name} is missing model columns: "
                f"{missing_columns[:20]}"
            )

    matrices = {}
    for split_name, frame in frames.items():
        labels = np.column_stack([
            parse_binary(frame[f"{model}_correct"], f"{split_name}/{model}_correct")
            for model in candidates
        ])
        costs = np.column_stack([
            parse_cost(frame[f"{model}_cost"], f"{split_name}/{model}_cost")
            for model in candidates
        ])
        matrices[split_name] = {
            "labels": labels,
            "costs": costs,
            "ids": frame[ID_COLUMN].to_numpy(dtype=str),
        }

    return frames, candidates, matrices


# =============================================================================
# 4. REUSE EXISTING CLIP/SIGLIP AND BGE-M3 FEATURE CACHES
# =============================================================================

def resolve_tsv_ids(
    dataset: str,
    frame: pd.DataFrame,
    image_table: pd.DataFrame,
    split_name: str,
) -> list[str]:
    resolved = []
    prefix = dataset + "_"

    for full_id in frame[ID_COLUMN].astype(str).tolist():
        short_id = full_id[len(prefix):] if full_id.startswith(prefix) else full_id

        candidates = [
            short_id,
            full_id,
            f"val_{short_id}",
            f"test_{short_id}",
            f"train_{short_id}",
        ]
        match = next(
            (candidate for candidate in candidates if candidate in image_table.index),
            None,
        )
        if match is None:
            raise ValueError(
                f"{dataset}/{split_name}: could not map sample ID '{full_id}' "
                f"to TSV index. Tried {candidates}. "
                f"Example TSV indices: {image_table.index[:10].tolist()}"
            )
        resolved.append(match)

    return resolved


def load_dataset_tsv(dataset: str) -> pd.DataFrame:
    path = Path(DATASET_TSV_FILES[dataset])
    if not path.is_file():
        raise FileNotFoundError(f"Dataset TSV not found: {path}")

    table = pd.read_csv(
        path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    table.columns = [str(column).strip() for column in table.columns]

    required = {"index", "image", "question"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required TSV columns: {sorted(missing)}"
        )

    table["index"] = table["index"].astype(str).str.strip()
    if table["index"].duplicated().any():
        raise ValueError(f"{path} contains duplicate TSV index values.")

    return table.set_index("index", drop=False)


def resolve_image_bytes(
    value: str,
    image_table: pd.DataFrame,
    tsv_root: Path,
    seen: set[str] | None = None,
) -> list[bytes]:
    value = str(value).strip()
    seen = set() if seen is None else seen

    if not value:
        raise ValueError("An image entry is empty.")

    if value.startswith("["):
        items = ast.literal_eval(value)
        if not isinstance(items, list) or not items:
            raise ValueError("An image list is empty or invalid.")
        return [
            item_bytes
            for item in items
            for item_bytes in resolve_image_bytes(
                item, image_table, tsv_root, seen.copy()
            )
        ]

    if value in image_table.index:
        if value in seen:
            raise ValueError(f"Circular TSV image reference detected: {value}")
        return resolve_image_bytes(
            image_table.at[value, "image"],
            image_table,
            tsv_root,
            seen | {value},
        )

    if len(value) < 2048 and not value.startswith("data:"):
        candidate = Path(value)
        for path in (
            candidate,
            tsv_root / candidate,
            tsv_root / "images" / candidate,
        ):
            if path.is_file():
                return [path.read_bytes()]

    if value.startswith("data:"):
        value = value.split(",", 1)[1]

    try:
        return [
            base64.b64decode(
                re.sub(r"\s+", "", value),
                validate=True,
            )
        ]
    except Exception as error:
        raise ValueError(
            "Image value is neither a valid base64 payload nor a resolvable path/index."
        ) from error


def image_pixel_hash(image_bytes: bytes) -> str:
    with Image.open(io.BytesIO(image_bytes)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        payload = str(image.size).encode("utf-8") + image.tobytes()
        return hashlib.sha256(payload).hexdigest()


def load_cached_vector(
    path: Path,
    feature_name: str,
    expected_dim: int | None = None,
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(
            f"Cached {feature_name} feature not found: {path}. "
            "This routing script is cache-reuse only and will not re-extract features."
        )

    vector = np.asarray(
        np.load(path, allow_pickle=False),
        dtype=np.float32,
    ).reshape(-1)

    if vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError(f"Cached {feature_name} feature is empty or non-finite: {path}")

    if expected_dim is not None and vector.shape[0] != expected_dim:
        raise ValueError(
            f"{path}: expected {expected_dim} dimensions for {feature_name}, "
            f"found {vector.shape[0]}."
        )

    return vector


def build_prompt(source_row: pd.Series) -> str:
    option_columns = [
        column for column in PROMPT_OPTION_COLUMNS
        if column in source_row.index and str(source_row[column]).strip()
    ]
    options = "\n".join(
        f"{column}. {source_row[column]}"
        for column in option_columns
    )
    return str(source_row["question"]) + "\n" + options


def load_split_features(
    dataset: str,
    split_name: str,
    frame: pd.DataFrame,
    image_table: pd.DataFrame,
    image_feature_dir: Path,
    text_feature_dir: Path,
    image_vector_cache: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    tsv_ids = resolve_tsv_ids(
        dataset,
        frame,
        image_table,
        split_name,
    )

    csv_questions = frame["question"].map(normalize_question).to_numpy()
    tsv_questions = np.asarray([
        normalize_question(image_table.at[tsv_id, "question"])
        for tsv_id in tsv_ids
    ])

    if not np.array_equal(csv_questions, tsv_questions):
        mismatch_positions = np.flatnonzero(csv_questions != tsv_questions)[:10]
        examples = [
            {
                "dataset_idx": frame.iloc[position][ID_COLUMN],
                "tsv_id": tsv_ids[position],
                "csv_question": csv_questions[position][:160],
                "tsv_question": tsv_questions[position][:160],
            }
            for position in mismatch_positions
        ]
        raise ValueError(
            f"{dataset}/{split_name}: CSV questions do not align with TSV. "
            f"Examples: {examples}"
        )

    image_vectors = []
    text_vectors = []
    image_hash_records = []
    text_hash_records = []

    for row_position, tsv_id in enumerate(tsv_ids):
        source_row = image_table.loc[tsv_id]

        raw_images = resolve_image_bytes(
            source_row["image"],
            image_table,
            Path(DATASET_TSV_FILES[dataset]).parent,
        )

        current_image_vectors = []
        current_hashes = []

        for raw_image in raw_images:
            image_hash = image_pixel_hash(raw_image)
            current_hashes.append(image_hash)

            if image_hash not in image_vector_cache:
                image_path = image_feature_dir / f"{image_hash}.npy"
                image_vector_cache[image_hash] = load_cached_vector(
                    image_path,
                    "image",
                )
            current_image_vectors.append(image_vector_cache[image_hash])

        image_matrix = np.stack(current_image_vectors, axis=0)
        image_vector = image_matrix.mean(axis=0)
        image_vector = image_vector / max(
            float(np.linalg.norm(image_vector)),
            1e-12,
        )

        prompt = build_prompt(source_row)
        prompt_hash = sha256_text(prompt)
        text_path = text_feature_dir / f"{prompt_hash}.npy"
        text_vector = load_cached_vector(
            text_path,
            "BGE-M3 question",
            expected_dim=1024,
        )
        text_vector = text_vector / max(
            float(np.linalg.norm(text_vector)),
            1e-12,
        )

        image_vectors.append(image_vector.astype(np.float32))
        text_vectors.append(text_vector.astype(np.float32))
        image_hash_records.append("|".join(current_hashes))
        text_hash_records.append(prompt_hash)

    image_matrix = np.stack(image_vectors).astype(np.float32)
    text_matrix = np.stack(text_vectors).astype(np.float32)

    if image_matrix.shape[0] != len(frame) or text_matrix.shape[0] != len(frame):
        raise RuntimeError(
            f"{dataset}/{split_name}: feature count does not match sample count."
        )

    # Each modality is row-normalized before concatenation. This prevents the
    # 1024-dimensional text block from dominating the 512-dimensional image block
    # solely because it contains more dimensions.
    features = np.concatenate([image_matrix, text_matrix], axis=1).astype(np.float32)

    feature_manifest = pd.DataFrame({
        ID_COLUMN: frame[ID_COLUMN].astype(str).to_numpy(),
        "tsv_id": tsv_ids,
        "image_hashes": image_hash_records,
        "text_prompt_hash": text_hash_records,
    })

    return features, feature_manifest


def load_all_features(
    dataset: str,
    frames: dict[str, pd.DataFrame],
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, Path]]:
    image_dir, text_dir = get_feature_cache_dirs(dataset)

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image feature cache directory not found: {image_dir}")
    if not text_dir.is_dir():
        raise FileNotFoundError(f"Text feature cache directory not found: {text_dir}")

    image_table = load_dataset_tsv(dataset)
    image_vector_cache = {}

    feature_matrices = {}
    manifests = []

    for split_name in ("train", "validation", "test"):
        matrix, manifest = load_split_features(
            dataset=dataset,
            split_name=split_name,
            frame=frames[split_name],
            image_table=image_table,
            image_feature_dir=image_dir,
            text_feature_dir=text_dir,
            image_vector_cache=image_vector_cache,
        )
        feature_matrices[split_name] = matrix
        manifest["split"] = split_name
        manifests.append(manifest)

        print(
            f"{dataset}/{split_name}: loaded cached multimodal features "
            f"{matrix.shape} from CLIP/SigLIP + BGE-M3.",
            flush=True,
        )

    dimensions = {
        matrix.shape[1]
        for matrix in feature_matrices.values()
    }
    if len(dimensions) != 1:
        raise ValueError(
            f"{dataset}: feature dimensions differ across splits: {dimensions}"
        )

    return (
        feature_matrices,
        pd.concat(manifests, ignore_index=True),
        {"image": image_dir, "text": text_dir},
    )


# =============================================================================
# 5. ROUTING MODEL IMPLEMENTATIONS
# =============================================================================

class ConstantProbabilityModel:
    def __init__(self, probability: float):
        self.probability = float(probability)
        self.classes_ = np.asarray([0, 1], dtype=int)

    def predict_proba(self, X):
        p = np.full(len(X), self.probability, dtype=np.float64)
        return np.column_stack([1.0 - p, p])


def positive_class_probability(estimator, X) -> np.ndarray:
    probabilities = np.asarray(estimator.predict_proba(X), dtype=np.float64)
    classes = np.asarray(getattr(estimator, "classes_", [0, 1]))

    if probabilities.ndim != 2:
        raise ValueError("predict_proba must return a two-dimensional array.")

    positive_positions = np.flatnonzero(classes == 1)
    if len(positive_positions) == 0:
        return np.zeros(probabilities.shape[0], dtype=np.float64)

    return probabilities[:, int(positive_positions[0])]


class KNNMultiLabelRouter:
    """One shared KNN model estimating all candidate correctness probabilities."""

    def __init__(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        n_neighbors: int,
        weights: str,
        n_jobs: int,
    ):
        from sklearn.neighbors import NearestNeighbors

        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.Y_train = np.asarray(Y_train, dtype=np.float32)
        self.n_neighbors = min(int(n_neighbors), len(self.X_train))
        self.weights = str(weights)
        self.n_jobs = int(n_jobs)
        self.neighbors = NearestNeighbors(
            n_neighbors=self.n_neighbors,
            metric="cosine",
            algorithm="brute",
            n_jobs=n_jobs,
        )
        self.neighbors.fit(self.X_train)

    def predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        distances, indices = self.neighbors.kneighbors(
            np.asarray(X, dtype=np.float32),
            return_distance=True,
        )
        neighbor_labels = self.Y_train[indices]

        if self.weights == "uniform":
            weights = np.ones_like(distances, dtype=np.float64)
        elif self.weights == "distance":
            zero_distance = distances <= 1e-12
            weights = 1.0 / np.maximum(distances, 1e-12)
            rows_with_exact_match = zero_distance.any(axis=1)
            if rows_with_exact_match.any():
                weights[rows_with_exact_match] = (
                    zero_distance[rows_with_exact_match].astype(np.float64)
                )
        else:
            raise ValueError(f"Unsupported KNN weight mode: {self.weights}")

        weighted_labels = (
            neighbor_labels.astype(np.float64) * weights[:, :, None]
        )
        denominator = np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        probabilities = weighted_labels.sum(axis=1) / denominator
        return np.clip(probabilities, 0.0, 1.0)


class LightGBMPairwiseRouter:
    """One LightGBM model over question-candidate-model pairs."""

    def __init__(self, estimator, candidate_count: int, feature_dim: int):
        self.estimator = estimator
        self.candidate_count = int(candidate_count)
        self.feature_dim = int(feature_dim)

    def predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        pair_features = make_lightgbm_pair_features(
            X,
            self.candidate_count,
        )
        probabilities = positive_class_probability(
            self.estimator,
            pair_features,
        )
        return probabilities.reshape(len(X), self.candidate_count)


class CatBoostPairwiseRouter:
    """One CatBoost model over question-candidate-model pairs."""

    def __init__(
        self,
        estimator,
        candidate_models: list[str],
        feature_dim: int,
    ):
        self.estimator = estimator
        self.candidate_models = list(candidate_models)
        self.feature_dim = int(feature_dim)

    def predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        pair_frame = make_catboost_pair_frame(
            X,
            self.candidate_models,
        )
        probabilities = positive_class_probability(
            self.estimator,
            pair_frame,
        )
        return probabilities.reshape(len(X), len(self.candidate_models))


def make_lightgbm_pair_features(
    X: np.ndarray,
    candidate_count: int,
) -> np.ndarray:
    sample_count, feature_dim = X.shape
    repeated_features = np.repeat(X, candidate_count, axis=0)
    model_identity = np.tile(
        np.eye(candidate_count, dtype=np.float32),
        (sample_count, 1),
    )
    return np.concatenate(
        [repeated_features, model_identity],
        axis=1,
    ).astype(np.float32)


def make_catboost_pair_frame(
    X: np.ndarray,
    candidate_models: list[str],
) -> pd.DataFrame:
    sample_count, feature_dim = X.shape
    candidate_count = len(candidate_models)

    repeated_features = np.repeat(X, candidate_count, axis=0)
    frame = pd.DataFrame(
        repeated_features,
        columns=[f"feature_{index}" for index in range(feature_dim)],
    )
    frame["model_id"] = np.tile(
        np.asarray(candidate_models, dtype=object),
        sample_count,
    )
    return frame


def fit_router_candidate(
    router_name: str,
    config: dict,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    candidate_models: list[str],
):
    if router_name == "knn":
        return KNNMultiLabelRouter(
            X_train=X_train,
            Y_train=Y_train,
            n_neighbors=config["n_neighbors"],
            weights=config["weights"],
            n_jobs=N_JOBS,
        )

    flattened_labels = Y_train.reshape(-1).astype(np.int8)
    if len(np.unique(flattened_labels)) == 1:
        estimator = ConstantProbabilityModel(float(flattened_labels[0]))
        if router_name == "lightgbm":
            return LightGBMPairwiseRouter(
                estimator,
                len(candidate_models),
                X_train.shape[1],
            )
        return CatBoostPairwiseRouter(
            estimator,
            candidate_models,
            X_train.shape[1],
        )

    if router_name == "lightgbm":
        from lightgbm import LGBMClassifier

        pair_features = make_lightgbm_pair_features(
            X_train,
            len(candidate_models),
        )
        estimator = LGBMClassifier(
            objective="binary",
            n_estimators=int(config["n_estimators"]),
            num_leaves=int(config["num_leaves"]),
            learning_rate=float(config["learning_rate"]),
            min_child_samples=20,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=RANDOM_SEED,
            n_jobs=N_JOBS,
            verbosity=-1,
        )
        estimator.fit(pair_features, flattened_labels)
        return LightGBMPairwiseRouter(
            estimator,
            len(candidate_models),
            X_train.shape[1],
        )

    if router_name == "catboost":
        from catboost import CatBoostClassifier

        pair_frame = make_catboost_pair_frame(
            X_train,
            candidate_models,
        )
        estimator = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=int(config["iterations"]),
            depth=int(config["depth"]),
            learning_rate=float(config["learning_rate"]),
            random_seed=RANDOM_SEED,
            thread_count=N_JOBS,
            verbose=False,
            allow_writing_files=False,
        )
        estimator.fit(
            pair_frame,
            flattened_labels,
            cat_features=["model_id"],
            verbose=False,
        )
        return CatBoostPairwiseRouter(
            estimator,
            candidate_models,
            X_train.shape[1],
        )

    raise ValueError(f"Unknown router: {router_name}")


# =============================================================================
# 6. ROUTING DECISION AND VALIDATION-BASED HYPERPARAMETER SELECTION
# =============================================================================

def select_candidate_indices(
    probability_matrix: np.ndarray,
    candidate_models: list[str],
    train_mean_costs: np.ndarray,
) -> np.ndarray:
    if probability_matrix.ndim != 2:
        raise ValueError("Router probability matrix must be two-dimensional.")
    if probability_matrix.shape[1] != len(candidate_models):
        raise ValueError("Probability columns do not match candidate model count.")

    max_probabilities = probability_matrix.max(axis=1)
    selected = np.empty(len(probability_matrix), dtype=np.int32)

    for row_index, maximum in enumerate(max_probabilities):
        tied = np.flatnonzero(
            np.isclose(
                probability_matrix[row_index],
                maximum,
                rtol=0.0,
                atol=1e-12,
            )
        )
        selected[row_index] = min(
            tied.tolist(),
            key=lambda index: (
                float(train_mean_costs[index]),
                candidate_models[index],
            ),
        )

    return selected


def get_router_configs(router_name: str) -> list[dict]:
    if router_name == "knn":
        return KNN_CONFIGS
    if router_name == "lightgbm":
        return LIGHTGBM_CONFIGS
    if router_name == "catboost":
        return CATBOOST_CONFIGS
    raise ValueError(f"Unknown router: {router_name}")


def tune_and_fit_router(
    router_name: str,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_validation: np.ndarray,
    Y_validation: np.ndarray,
    validation_costs: np.ndarray,
    candidate_models: list[str],
    train_mean_costs: np.ndarray,
):
    search_records = []
    best_model = None
    best_config = None
    best_validation_accuracy = -np.inf
    best_validation_probabilities = None
    best_validation_selected = None

    configs = get_router_configs(router_name)

    for config_index, config in enumerate(configs, start=1):
        started = time.perf_counter()

        model = fit_router_candidate(
            router_name=router_name,
            config=config,
            X_train=X_train,
            Y_train=Y_train,
            candidate_models=candidate_models,
        )
        probabilities = model.predict_proba_matrix(X_validation)

        selected = select_candidate_indices(
            probabilities,
            candidate_models,
            train_mean_costs,
        )
        rows = np.arange(len(Y_validation))
        selected_correct = Y_validation[rows, selected]
        selected_cost = validation_costs[rows, selected]

        validation_accuracy = float(selected_correct.mean())
        validation_mean_cost = float(selected_cost.mean())
        elapsed = time.perf_counter() - started

        search_records.append({
            "router": router_name,
            "config_index": config_index,
            "hyperparameters": json.dumps(config, sort_keys=True),
            "validation_accuracy": validation_accuracy,
            "validation_mean_cost": validation_mean_cost,
            "validation_selected_model_count": int(
                len(np.unique(selected))
            ),
            "fit_and_validation_seconds": elapsed,
            "is_selected": False,
        })

        print(
            f"    {router_name} config {config_index}/{len(configs)}: "
            f"validation_accuracy={validation_accuracy:.4%}, "
            f"validation_mean_cost={validation_mean_cost:.10g}",
            flush=True,
        )

        # Accuracy is the only hyperparameter-selection objective.
        # Exact ties retain the first, simpler configuration in the grid.
        if validation_accuracy > best_validation_accuracy + 1e-12:
            best_validation_accuracy = validation_accuracy
            best_model = model
            best_config = dict(config)
            best_validation_probabilities = probabilities
            best_validation_selected = selected

    if best_model is None:
        raise RuntimeError(f"{router_name}: no hyperparameter configuration was fitted.")

    search_frame = pd.DataFrame(search_records)
    best_index = int(
        search_frame["validation_accuracy"].to_numpy().argmax()
    )
    search_frame.loc[best_index, "is_selected"] = True

    return (
        best_model,
        best_config,
        search_frame,
        best_validation_probabilities,
        best_validation_selected,
    )


# =============================================================================
# 7. ROUTER EVALUATION AND OUTPUT
# =============================================================================

def evaluate_routing_split(
    router_name: str,
    split_name: str,
    probabilities: np.ndarray,
    selected_indices: np.ndarray,
    candidate_models: list[str],
    labels: np.ndarray,
    costs: np.ndarray,
    sample_ids: np.ndarray,
    train_mean_costs: np.ndarray,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    rows = np.arange(len(labels))
    selected_correct = labels[rows, selected_indices]
    selected_cost = costs[rows, selected_indices]
    selected_probability = probabilities[rows, selected_indices]
    selected_models = np.asarray(candidate_models, dtype=object)[selected_indices]

    summary = {
        "router": router_name,
        "split": split_name,
        "sample_count": int(len(labels)),
        "accuracy": float(selected_correct.mean()),
        "mean_cost": float(selected_cost.mean()),
        "total_cost": float(selected_cost.sum()),
        "mean_model_calls": 1.0,
        "candidate_model_count": int(len(candidate_models)),
        "selected_model_count_unique": int(len(np.unique(selected_indices))),
        "mean_selected_probability": float(selected_probability.mean()),
        "selection_tie_breaker": "lowest_training_mean_cost",
    }

    details = pd.DataFrame({
        ID_COLUMN: sample_ids,
        "router": router_name,
        "split": split_name,
        "selected_model": selected_models,
        "selected_model_index": selected_indices + 1,
        "predicted_correct_probability": selected_probability,
        "actual_correct": selected_correct.astype(int),
        "actual_cost": selected_cost,
        "selected_model_train_mean_cost": train_mean_costs[selected_indices],
        "model_call_count": 1,
    })

    for model_index, model_name in enumerate(candidate_models):
        details[f"predicted_probability__{model_name}"] = probabilities[:, model_index]

    distribution_records = []
    for model_index, model_name in enumerate(candidate_models):
        mask = selected_indices == model_index
        count = int(mask.sum())
        distribution_records.append({
            "router": router_name,
            "split": split_name,
            "model": model_name,
            "selected_count": count,
            "selection_rate": float(count / len(labels)),
            "accuracy_when_selected": (
                float(selected_correct[mask].mean()) if count else np.nan
            ),
            "mean_actual_cost_when_selected": (
                float(selected_cost[mask].mean()) if count else np.nan
            ),
        })

    return summary, details, pd.DataFrame(distribution_records)


def load_latest_test_summary(dataset: str) -> tuple[Path, pd.DataFrame]:
    dataset_dir = EVALUATION_ROOT / dataset
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Evaluation folder not found for {dataset}: {dataset_dir}"
        )

    valid_runs = [
        folder
        for folder in dataset_dir.glob("test_evaluation_*")
        if folder.is_dir() and (folder / "test_summary.csv").is_file()
    ]
    if not valid_runs:
        raise FileNotFoundError(
            f"No test_summary.csv found under {dataset_dir}/test_evaluation_*/."
        )

    latest_run = max(valid_runs, key=lambda folder: folder.name)
    summary_path = latest_run / "test_summary.csv"
    return summary_path, read_csv_required(summary_path, f"{dataset} test summary")


def load_method2_cascade_rows(
    dataset: str,
    candidate_models: list[str],
    test_ids: np.ndarray,
) -> tuple[pd.DataFrame, Path]:
    summary_path, summary = load_latest_test_summary(dataset)

    required = {"system_type", "method", "predictor", "accuracy", "mean_cost"}
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(
            f"{summary_path} is missing Method 2 comparison columns: {sorted(missing)}"
        )

    selected = summary[
        (summary["system_type"].astype(str).str.strip().str.lower()
         == "confidence_cascade")
        & (summary["method"].astype(str).str.strip().str.lower() == "method2")
    ].copy()

    if selected.empty:
        raise ValueError(
            f"{summary_path} contains no Method 2 confidence-cascade rows."
        )

    selected["predictor"] = selected["predictor"].astype(str).str.strip().str.lower()
    expected_predictors = {
        "lightgbm",
        "logistic_regression",
        "mlp",
        "catboost",
        "ft_transformer",
        "tabiclv2",
    }
    if set(selected["predictor"]) != expected_predictors or len(selected) != 6:
        raise ValueError(
            f"{dataset}: expected six Method 2 confidence cascades; "
            f"found predictors {sorted(selected['predictor'].unique())}."
        )

    if "model_order" in selected.columns:
        for order_value in selected["model_order"].dropna().astype(str).unique():
            order_models = [
                value.strip() for value in order_value.split("->")
                if value.strip()
            ]
            if set(order_models) != set(candidate_models):
                raise ValueError(
                    f"{dataset}: Method 2 cascade candidate set in test_summary "
                    "does not match the Stage II Method 2 order file."
                )

    if "model_count" in selected.columns:
        counts = pd.to_numeric(selected["model_count"], errors="coerce")
        if counts.notna().any() and not (counts.dropna() == len(candidate_models)).all():
            raise ValueError(
                f"{dataset}: Method 2 cascade model_count does not match "
                "the candidate set size."
            )

    per_sample_path = summary_path.parent / "test_per_sample_results.csv"
    if VALIDATE_CASCADE_TEST_IDS and per_sample_path.is_file():
        details = pd.read_csv(
            per_sample_path,
            encoding=CSV_ENCODING,
            dtype={ID_COLUMN: str},
            low_memory=False,
        )
        details.columns = [str(column).strip() for column in details.columns]
        required_detail = {ID_COLUMN, "system_type", "method", "predictor"}
        if required_detail.issubset(details.columns):
            method2_details = details[
                (details["system_type"].astype(str).str.strip().str.lower()
                 == "confidence_cascade")
                & (details["method"].astype(str).str.strip().str.lower() == "method2")
            ]
            if "predictor" not in method2_details.columns:
                raise ValueError(
                    f"{per_sample_path} has no predictor column for Method 2 rows."
                )

            expected_ids = set(map(str, test_ids))
            for predictor in expected_predictors:
                predictor_details = method2_details[
                    method2_details["predictor"].astype(str).str.strip().str.lower()
                    == predictor
                ]
                actual_ids = set(
                    predictor_details[ID_COLUMN].astype(str).str.strip().tolist()
                )
                if actual_ids != expected_ids or len(predictor_details) != len(expected_ids):
                    raise ValueError(
                        f"{dataset}/{predictor}: Method 2 per-sample test IDs "
                        "do not match the router test split. "
                        f"Missing={len(expected_ids - actual_ids)}, "
                        f"extra={len(actual_ids - expected_ids)}, "
                        f"rows={len(predictor_details)}, expected={len(expected_ids)}."
                    )

    cascade_accuracy = pd.to_numeric(
        selected["accuracy"], errors="coerce"
    ).to_numpy(dtype=float)
    cascade_cost = pd.to_numeric(
        selected["mean_cost"], errors="coerce"
    ).to_numpy(dtype=float)
    if (
        not np.isfinite(cascade_accuracy).all()
        or ((cascade_accuracy < 0) | (cascade_accuracy > 1)).any()
    ):
        raise ValueError(f"{dataset}: Method 2 cascade accuracy is invalid.")
    if not np.isfinite(cascade_cost).all() or (cascade_cost < 0).any():
        raise ValueError(f"{dataset}: Method 2 cascade mean_cost is invalid.")

    result = pd.DataFrame({
        "dataset": dataset,
        "system_type": "confidence_cascade",
        "system": "Method 2 Cascade",
        "router": "",
        "predictor": selected["predictor"].to_numpy(),
        "accuracy": cascade_accuracy,
        "mean_cost": cascade_cost,
        "mean_model_calls": (
            pd.to_numeric(
                selected["mean_model_calls"], errors="coerce"
            ).to_numpy(dtype=float)
            if "mean_model_calls" in selected.columns
            else np.full(len(selected), np.nan, dtype=float)
        ),
        "candidate_model_count": (
            pd.to_numeric(
                selected["model_count"], errors="coerce"
            ).to_numpy(dtype=float)
            if "model_count" in selected.columns
            else np.full(len(selected), len(candidate_models), dtype=float)
        ),
        "source_file": str(summary_path),
    })

    return result, summary_path


def plot_routing_vs_cascade(
    comparison: pd.DataFrame,
    dataset: str,
    output_base: Path,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(10, 7))

    cascade = comparison[
        comparison["system_type"] == "confidence_cascade"
    ]
    routers = comparison[
        comparison["system_type"] == "routing"
    ]

    cascade_colors = {
        "lightgbm": "tab:blue",
        "logistic_regression": "tab:orange",
        "mlp": "tab:green",
        "catboost": "tab:red",
        "ft_transformer": "tab:purple",
        "tabiclv2": "tab:brown",
    }
    router_markers = {
        "knn": "D",
        "lightgbm": "s",
        "catboost": "^",
    }

    for _, row in cascade.iterrows():
        predictor = row["predictor"]
        ax.scatter(
            row["accuracy"],
            row["mean_cost"],
            color=cascade_colors.get(predictor, "gray"),
            marker="o",
            s=105,
            edgecolors="black",
            linewidths=0.6,
            zorder=3,
        )
        ax.annotate(
            f"Method2-{predictor}",
            (row["accuracy"], row["mean_cost"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7,
        )

    router_colors = {
        "knn": "black",
        "lightgbm": "tab:cyan",
        "catboost": "tab:pink",
    }
    for _, row in routers.iterrows():
        router = row["router"]
        ax.scatter(
            row["accuracy"],
            row["mean_cost"],
            color=router_colors.get(router, "black"),
            marker=router_markers.get(router, "X"),
            s=155,
            edgecolors="black",
            linewidths=0.8,
            zorder=5,
        )
        ax.annotate(
            f"{router.upper()} Router",
            (row["accuracy"], row["mean_cost"]),
            xytext=(6, -10),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )

    positive = comparison[
        np.isfinite(comparison["mean_cost"])
        & (comparison["mean_cost"] > 0)
    ]
    if positive.empty:
        raise ValueError(f"{dataset}: no positive costs for logarithmic plotting.")

    ax.set_yscale("log")
    ax.set_xlabel("Test Accuracy")
    ax.set_ylabel("Mean Actual Cost per Question (log scale)")
    ax.set_title(f"{dataset}: Routing vs. Method 2 Cascade")
    ax.grid(True, which="both", linestyle="--", alpha=0.25)

    legend_items = [
        Line2D(
            [0], [0], marker="o", color="white",
            markerfacecolor="gray", markeredgecolor="black",
            markersize=9, label="Method 2 confidence cascades",
        ),
        Line2D(
            [0], [0], marker="D", color="white",
            markerfacecolor="black", markeredgecolor="black",
            markersize=10, label="KNN Router",
        ),
        Line2D(
            [0], [0], marker="s", color="white",
            markerfacecolor="tab:cyan", markeredgecolor="black",
            markersize=10, label="LightGBM Router",
        ),
        Line2D(
            [0], [0], marker="^", color="white",
            markerfacecolor="tab:pink", markeredgecolor="black",
            markersize=10, label="CatBoost Router",
        ),
    ]
    ax.legend(handles=legend_items, loc="best", fontsize=8)

    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    for extension in FIGURE_FORMATS:
        fig.savefig(
            output_base.with_suffix(f".{extension}"),
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )
    plt.close(fig)


def serialize_router_model(router_name: str, router, candidate_models: list[str]) -> dict:
    """Return a portable payload without custom wrapper-class instances."""

    if router_name == "knn":
        return {
            "router_type": "knn",
            "candidate_models": list(candidate_models),
            "X_train": router.X_train,
            "Y_train": router.Y_train,
            "n_neighbors": router.n_neighbors,
            "weights": router.weights,
            "n_jobs": router.n_jobs,
        }

    estimator = router.estimator
    if isinstance(estimator, ConstantProbabilityModel):
        estimator_payload = {
            "kind": "constant",
            "probability": estimator.probability,
        }
    else:
        estimator_payload = {
            "kind": "fitted_estimator",
            "estimator": estimator,
        }

    payload = {
        "router_type": router_name,
        "candidate_models": list(candidate_models),
        "feature_dimension": router.feature_dim,
        "estimator_payload": estimator_payload,
    }
    if router_name == "lightgbm":
        payload["candidate_count"] = router.candidate_count
    return payload


def load_router_model(model_path: Path):
    """Load a saved router artifact and reconstruct its runtime wrapper."""

    payload = joblib.load(model_path)
    router_type = payload["router_type"]

    if router_type == "knn":
        return KNNMultiLabelRouter(
            X_train=payload["X_train"],
            Y_train=payload["Y_train"],
            n_neighbors=payload["n_neighbors"],
            weights=payload["weights"],
            n_jobs=payload["n_jobs"],
        )

    estimator_payload = payload["estimator_payload"]
    if estimator_payload["kind"] == "constant":
        estimator = ConstantProbabilityModel(
            estimator_payload["probability"]
        )
    elif estimator_payload["kind"] == "fitted_estimator":
        estimator = estimator_payload["estimator"]
    else:
        raise ValueError(
            f"Unknown saved estimator payload: {estimator_payload['kind']}"
        )

    if router_type == "lightgbm":
        return LightGBMPairwiseRouter(
            estimator,
            payload["candidate_count"],
            payload["feature_dimension"],
        )
    if router_type == "catboost":
        return CatBoostPairwiseRouter(
            estimator,
            payload["candidate_models"],
            payload["feature_dimension"],
        )

    raise ValueError(f"Unknown saved router type: {router_type}")


# =============================================================================
# 8. ONE DATASET EXPERIMENT
# =============================================================================

def run_dataset(dataset: str) -> dict:
    started = time.perf_counter()

    print("\n" + "=" * 88)
    print(f"Dataset: {dataset}")
    print("=" * 88)

    frames, candidate_models, matrices = load_dataset_splits(dataset)
    train_mean_costs = matrices["train"]["costs"].mean(axis=0)

    print(f"Candidates from Method 2: {len(candidate_models)}")
    print(f"Train: {len(frames['train']):,}")
    print(f"Validation: {len(frames['validation']):,}")
    print(f"Test: {len(frames['test']):,}")

    feature_matrices, feature_manifest, feature_dirs = load_all_features(
        dataset,
        frames,
    )

    dataset_output = OUTPUT_ROOT / dataset
    dataset_output.mkdir(parents=True, exist_ok=True)

    save_csv(
        pd.DataFrame({
            "candidate_position": np.arange(1, len(candidate_models) + 1),
            "model": candidate_models,
            "train_mean_cost": train_mean_costs,
        }),
        dataset_output / "method2_candidate_models.csv",
    )
    save_csv(
        feature_manifest,
        dataset_output / "feature_manifest.csv",
    )

    cascade_rows, cascade_summary_path = load_method2_cascade_rows(
        dataset,
        candidate_models,
        matrices["test"]["ids"],
    )

    validation_summaries = []
    test_summaries = []
    all_test_details = []
    all_validation_details = []
    all_distributions = []
    all_search_records = []
    router_comparison_rows = []

    for router_name in ROUTERS:
        print(f"\nTraining router: {router_name}", flush=True)

        router_started = time.perf_counter()
        (
            best_model,
            best_config,
            search_frame,
            validation_probabilities,
            validation_selected,
        ) = tune_and_fit_router(
            router_name=router_name,
            X_train=feature_matrices["train"],
            Y_train=matrices["train"]["labels"],
            X_validation=feature_matrices["validation"],
            Y_validation=matrices["validation"]["labels"],
            validation_costs=matrices["validation"]["costs"],
            candidate_models=candidate_models,
            train_mean_costs=train_mean_costs,
        )

        validation_rows, validation_details, validation_distribution = (
            evaluate_routing_split(
                router_name=router_name,
                split_name="validation",
                probabilities=validation_probabilities,
                selected_indices=validation_selected,
                candidate_models=candidate_models,
                labels=matrices["validation"]["labels"],
                costs=matrices["validation"]["costs"],
                sample_ids=matrices["validation"]["ids"],
                train_mean_costs=train_mean_costs,
            )
        )

        test_prediction_started = time.perf_counter()
        test_probabilities = best_model.predict_proba_matrix(
            feature_matrices["test"]
        )
        test_selected = select_candidate_indices(
            test_probabilities,
            candidate_models,
            train_mean_costs,
        )
        test_prediction_seconds = time.perf_counter() - test_prediction_started

        test_rows, test_details, test_distribution = evaluate_routing_split(
            router_name=router_name,
            split_name="test",
            probabilities=test_probabilities,
            selected_indices=test_selected,
            candidate_models=candidate_models,
            labels=matrices["test"]["labels"],
            costs=matrices["test"]["costs"],
            sample_ids=matrices["test"]["ids"],
            train_mean_costs=train_mean_costs,
        )

        router_elapsed = time.perf_counter() - router_started
        validation_rows["dataset"] = dataset
        validation_rows["hyperparameters"] = json.dumps(best_config, sort_keys=True)
        validation_rows["router_training_and_tuning_seconds"] = router_elapsed

        test_rows["dataset"] = dataset
        test_rows["hyperparameters"] = json.dumps(best_config, sort_keys=True)
        test_rows["router_test_prediction_seconds"] = test_prediction_seconds
        test_rows["router_test_prediction_ms_per_question"] = (
            1000.0 * test_prediction_seconds / max(len(matrices["test"]["ids"]), 1)
        )

        validation_details["dataset"] = dataset
        test_details["dataset"] = dataset
        validation_distribution["dataset"] = dataset
        test_distribution["dataset"] = dataset

        validation_summaries.append(validation_rows)
        test_summaries.append(test_rows)
        all_validation_details.append(validation_details)
        all_test_details.append(test_details)
        all_distributions.extend([validation_distribution, test_distribution])

        search_frame["dataset"] = dataset
        all_search_records.append(search_frame)

        router_comparison_rows.append({
            "dataset": dataset,
            "system_type": "routing",
            "system": f"{router_name.upper()} Router",
            "router": router_name,
            "predictor": "",
            "accuracy": test_rows["accuracy"],
            "mean_cost": test_rows["mean_cost"],
            "mean_model_calls": 1.0,
            "candidate_model_count": len(candidate_models),
            "selected_model_count_unique": test_rows["selected_model_count_unique"],
            "hyperparameters": json.dumps(best_config, sort_keys=True),
            "source_file": "",
        })

        if SAVE_ROUTER_MODELS:
            model_dir = dataset_output / "models" / router_name
            model_dir.mkdir(parents=True, exist_ok=True)
            model_payload = serialize_router_model(
                router_name,
                best_model,
                candidate_models,
            )
            model_payload.update({
                "router_name": router_name,
                "train_mean_costs": train_mean_costs,
                "hyperparameters": best_config,
                "training_rule": (
                    "Train on train split only; tune by validation routing "
                    "accuracy; select argmax predicted correctness probability."
                ),
            })
            joblib.dump(
                model_payload,
                model_dir / "router.joblib",
                compress=3,
            )
            (model_dir / "metadata.json").write_text(
                json.dumps({
                    "dataset": dataset,
                    "router": router_name,
                    "candidate_models": candidate_models,
                    "hyperparameters": best_config,
                    "feature_dimension": int(feature_matrices["train"].shape[1]),
                    "selection_rule": "argmax_predicted_correctness_probability",
                    "tie_breaker": "lowest_training_mean_cost",
                    "test_cost_source": "selected_model_actual_test_cost",
                }, indent=2),
                encoding="utf-8",
            )

        save_csv(
            search_frame,
            dataset_output / f"{router_name}_hyperparameter_search.csv",
        )
        if SAVE_PER_SAMPLE_PREDICTIONS:
            save_csv(
                validation_details,
                dataset_output / f"{router_name}_validation_predictions.csv",
            )
            save_csv(
                test_details,
                dataset_output / f"{router_name}_test_predictions.csv",
            )
        save_csv(
            pd.concat([validation_distribution, test_distribution], ignore_index=True),
            dataset_output / f"{router_name}_selection_distribution.csv",
        )

        print(
            f"{router_name}: validation_accuracy={validation_rows['accuracy']:.4%}, "
            f"test_accuracy={test_rows['accuracy']:.4%}, "
            f"test_mean_actual_cost={test_rows['mean_cost']:.10g}, "
            f"test_mean_model_calls=1.0",
            flush=True,
        )

    validation_summary = pd.DataFrame(validation_summaries)
    test_summary = pd.DataFrame(test_summaries)
    validation_details_all = pd.concat(all_validation_details, ignore_index=True)
    test_details_all = pd.concat(all_test_details, ignore_index=True)
    distribution_all = pd.concat(all_distributions, ignore_index=True)
    search_all = pd.concat(all_search_records, ignore_index=True)

    comparison = pd.concat(
        [
            pd.DataFrame(router_comparison_rows),
            cascade_rows,
        ],
        ignore_index=True,
        sort=False,
    )

    save_csv(
        validation_summary,
        dataset_output / "routing_validation_summary.csv",
    )
    save_csv(
        test_summary,
        dataset_output / "routing_test_summary.csv",
    )
    save_csv(
        validation_details_all,
        dataset_output / "routing_validation_per_sample.csv",
    )
    save_csv(
        test_details_all,
        dataset_output / "routing_test_per_sample.csv",
    )
    save_csv(
        distribution_all,
        dataset_output / "routing_model_selection_distribution.csv",
    )
    save_csv(
        search_all,
        dataset_output / "routing_hyperparameter_search_all.csv",
    )
    save_csv(
        comparison,
        dataset_output / "routing_vs_method2_cascade.csv",
    )

    plot_routing_vs_cascade(
        comparison,
        dataset,
        dataset_output / "Figure_Routing_vs_Method2_Cascade",
    )

    metadata = {
        "dataset": dataset,
        "candidate_models": candidate_models,
        "candidate_model_count": len(candidate_models),
        "train_samples": len(frames["train"]),
        "validation_samples": len(frames["validation"]),
        "test_samples": len(frames["test"]),
        "image_feature_directory": str(feature_dirs["image"]),
        "text_feature_directory": str(feature_dirs["text"]),
        "image_model": IMAGE_MODEL_BY_DATASET[dataset],
        "text_model": TEXT_MODEL,
        "text_max_length": TEXT_MAX_LENGTH,
        "cascade_comparison_summary": str(cascade_summary_path),
        "routers": ROUTERS,
        "routing_rule": "argmax_predicted_correctness_probability",
        "tie_breaker": "lowest_training_mean_cost",
        "training_split_only": True,
        "validation_used_for": "hyperparameter_selection_by_routing_accuracy",
        "test_cost_source": "actual_cost_of_selected_candidate_model",
        "candidate_answers_used_as_features": False,
        "feature_reextraction": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (dataset_output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    return {
        "validation_summary": validation_summary,
        "test_summary": test_summary,
        "comparison": comparison,
        "search": search_all,
    }


# =============================================================================
# 9. MAIN
# =============================================================================

def validate_configuration():
    if len(DATASETS) != len(set(DATASETS)):
        raise ValueError("DATASETS contains duplicate entries.")
    if set(DATASETS) - set(TRAIN_FILES):
        raise ValueError("TRAIN_FILES does not cover every dataset.")
    if set(DATASETS) - set(VALIDATION_FILES):
        raise ValueError("VALIDATION_FILES does not cover every dataset.")
    if set(DATASETS) - set(TEST_FILES):
        raise ValueError("TEST_FILES does not cover every dataset.")
    if set(DATASETS) - set(DATASET_TSV_FILES):
        raise ValueError("DATASET_TSV_FILES does not cover every dataset.")
    if set(DATASETS) - set(METHOD2_ORDER_FILES):
        raise ValueError("METHOD2_ORDER_FILES does not cover every dataset.")
    if set(DATASETS) - set(IMAGE_MODEL_BY_DATASET):
        raise ValueError("IMAGE_MODEL_BY_DATASET does not cover every dataset.")
    if not ROUTERS:
        raise ValueError("ROUTERS is empty.")
    if not (0 < TEXT_MAX_LENGTH <= 8192):
        raise ValueError("TEXT_MAX_LENGTH must be between 1 and 8192.")
    if N_JOBS < 1:
        raise ValueError("N_JOBS must be at least 1.")


def main():
    validate_configuration()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("KNN / LightGBM / CatBoost Routing Experiment")
    print(f"Datasets: {DATASETS}")
    print(f"Routers: {ROUTERS}")
    print(f"Output: {OUTPUT_ROOT.resolve()}")
    print("=" * 88)

    all_validation = []
    all_test = []
    all_comparisons = []
    all_search = []
    failures = []

    for dataset in DATASETS:
        try:
            result = run_dataset(dataset)
            all_validation.append(result["validation_summary"])
            all_test.append(result["test_summary"])
            all_comparisons.append(result["comparison"])
            all_search.append(result["search"])
        except Exception as error:
            failures.append({
                "dataset": dataset,
                "error_type": type(error).__name__,
                "message": str(error),
            })
            print(f"\n{dataset} failed: {error}", flush=True)
            traceback.print_exc()

    if all_validation:
        save_csv(
            pd.concat(all_validation, ignore_index=True),
            OUTPUT_ROOT / "all_datasets_routing_validation_summary.csv",
        )
    if all_test:
        save_csv(
            pd.concat(all_test, ignore_index=True),
            OUTPUT_ROOT / "all_datasets_routing_test_summary.csv",
        )
    if all_comparisons:
        save_csv(
            pd.concat(all_comparisons, ignore_index=True, sort=False),
            OUTPUT_ROOT / "all_datasets_routing_vs_method2_cascade.csv",
        )
    if all_search:
        save_csv(
            pd.concat(all_search, ignore_index=True),
            OUTPUT_ROOT / "all_datasets_router_hyperparameter_search.csv",
        )
    if failures:
        save_csv(pd.DataFrame(failures), OUTPUT_ROOT / "errors.csv")

    metadata = {
        "datasets": DATASETS,
        "routers": ROUTERS,
        "routing_rule": "argmax predicted correctness probability",
        "tie_breaker": "lowest training-set mean cost",
        "feature_inputs": [
            "cached CLIP/SigLIP image embedding",
            "cached BGE-M3 question embedding",
        ],
        "candidate_models": "Method 2 selected model set from Stage II exact_optimal_order.csv",
        "train_policy": "fit on train split only",
        "validation_policy": "select hyperparameters by validation routing accuracy",
        "test_policy": (
            "select one model per question; evaluate its actual correctness and "
            "actual per-question cost from the test CSV"
        ),
        "cascade_comparison": "six Method 2 confidence cascades from latest test_summary.csv",
        "feature_reextraction": False,
        "failures": failures,
        "output_root": str(OUTPUT_ROOT),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    (OUTPUT_ROOT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("Routing experiment completed.")
    print(f"Successful datasets: {len(all_test)} / {len(DATASETS)}")
    print(f"Failed datasets: {len(failures)}")
    print(f"Output directory: {OUTPUT_ROOT.resolve()}")
    print("=" * 88)


if __name__ == "__main__":
    main()
