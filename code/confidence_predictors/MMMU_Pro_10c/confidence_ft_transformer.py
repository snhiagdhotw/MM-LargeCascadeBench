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
PREDICTOR_NAME = "ft_transformer"
IMAGE_MODEL = "openai/clip-vit-base-patch32"
TEXT_MODEL = "BAAI/bge-m3"
DEVICE = "auto"                  # auto, cuda, cpu
BATCH_SIZE = 8
TEXT_MAX_LENGTH = 512
RANDOM_SEED = 42
ECE_BINS = 15
CONFIDENCE_THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
FT_PCA_COMPONENTS = 48
FT_EPOCHS = 35
FT_BATCH_SIZE = 64
FT_LEARNING_RATE = 2e-4
FT_WEIGHT_DECAY = 1e-5
FT_D_TOKEN = 64
FT_HEADS = 4
FT_LAYERS = 3
FT_DROPOUT = 0.15

ID_COLUMN = "dataset_idx"
CACHE_DIR = OUTPUT_DIR / "cache"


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
        prompt_values = [
            str(row["question"]) + "\n" + "\n".join(
                f"{column}. {row[column]}"
                for column in option_columns
                if str(row[column]).strip()
            )
            for _, row in source.iterrows()
        ]
        extra_columns = pd.DataFrame({
            "_local_id": local_ids,
            "_tsv_id": resolved_tsv_ids,
            "_prompt": prompt_values,
        }, index=frame.index)
        frame = pd.concat([frame.copy(), extra_columns], axis=1)
        frames[split] = frame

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
    edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
    bins = np.searchsorted(edges[1:-1], p, side="right")
    ece_value = 0.0
    mce_value = 0.0
    for index in range(ECE_BINS):
        mask = bins == index
        if mask.any():
            gap = abs(float(y[mask].mean()) - float(p[mask].mean()))
            ece_value += float(mask.mean()) * gap
            mce_value = max(mce_value, gap)
    return ece_value, mce_value


def evaluate(y, probability):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 1e-7, 1.0 - 1e-7)
    both_classes = len(np.unique(y)) == 2
    ece_value, mce_value = calibration_metrics(y, p)
    predicted = (p >= 0.5).astype(int)

    metrics = {
        "sample_count": int(len(y)),
        "positive_count": int(y.sum()),
        "actual_accuracy": float(y.mean()),
        "mean_confidence": float(p.mean()),
        "AUROC": float(roc_auc_score(y, p)) if both_classes else np.nan,
        "AUPRC": float(average_precision_score(y, p)) if both_classes else np.nan,
        "Brier_score": float(brier_score_loss(y, p)),
        "Log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ECE": float(ece_value),
        "MCE": float(mce_value),
        "Accuracy_at_0.5": float(accuracy_score(y, predicted)),
        "Balanced_accuracy_at_0.5": float(balanced_accuracy_score(y, predicted)),
        "Precision_at_0.5": float(precision_score(y, predicted, zero_division=0)),
        "Recall_at_0.5": float(recall_score(y, predicted, zero_division=0)),
        "F1_at_0.5": float(f1_score(y, predicted, zero_division=0)),
        "MCC_at_0.5": float(matthews_corrcoef(y, predicted)),
    }

    coverage_rows = []
    for threshold in CONFIDENCE_THRESHOLDS:
        accepted = p >= threshold
        accepted_count = int(accepted.sum())
        accepted_accuracy = (
            float(y[accepted].mean()) if accepted_count else np.nan
        )
        coverage_rows.append({
            "threshold": threshold,
            "coverage": float(accepted.mean()),
            "accepted_count": accepted_count,
            "accepted_accuracy": accepted_accuracy,
            "accepted_error_rate": (
                float(1.0 - accepted_accuracy)
                if accepted_count else np.nan
            ),
        })

    return metrics, coverage_rows


def feature_matrix(image, question, response, raw_responses):
    lengths = np.asarray([
        [
            np.log1p(len(str(text))),
            np.log1p(len(str(text).split())),
            int(not str(text).strip())
        ]
        for text in raw_responses
    ], dtype=np.float32)

    similarity = np.sum(question * response, axis=1, keepdims=True)

    return np.hstack([
        image,
        question,
        response,
        similarity,
        lengths
    ]).astype(np.float32)


def array_digest(array):
    array = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(str(array.shape).encode("utf-8"))
    hasher.update(str(array.dtype).encode("utf-8"))
    hasher.update(array.tobytes())
    return hasher.hexdigest()


def reduce_ft_features(X, n_train, model_name, cache_dir):
    """
    Apply separate train-fitted StandardScaler + PCA transforms to
    CLIP image, BGE-M3 question, and BGE-M3 response embeddings.

    The final four scalar features are retained without PCA.
    """

    import joblib

    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] < 4:
        raise ValueError(f"Invalid FT-Transformer feature shape: {X.shape}")

    scalar_start = X.shape[1] - 4

    # Expected feature layout: CLIP 512 + BGE question 1024
    # + BGE response 1024 + four scalar features.
    expected_embedding_width = 512 + 1024 + 1024
    if scalar_start != expected_embedding_width:
        raise ValueError(
            f"Unexpected feature layout: got {X.shape[1]} columns. "
            f"Expected {expected_embedding_width + 4} columns "
            "from CLIP-B/32, BGE-M3, cosine similarity, and three length features."
        )

    blocks = [
        ("image", 0, 512),
        ("question", 512, 1536),
        ("response", 1536, 2560),
    ]

    reduced_blocks = []
    fitted_transforms = {}
    cache_dir = cache_dir / "ft_transformer_pca"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for block_name, start, end in blocks:
        block = np.asarray(X[:, start:end], dtype=np.float32)
        n_components = min(
            FT_PCA_COMPONENTS,
            block.shape[1],
            max(1, n_train - 1)
        )

        cache_key = hashlib.sha256(
            (
                block_name
                + array_digest(block)
                + str(n_train)
                + str(n_components)
                + str(RANDOM_SEED)
            ).encode("utf-8")
        ).hexdigest()

        transformed_path = cache_dir / f"{cache_key}_features.npy"
        transformer_path = cache_dir / f"{cache_key}_transform.joblib"

        if transformed_path.exists() and transformer_path.exists():
            transformed = np.load(transformed_path, mmap_mode=None, allow_pickle=False)
            transform_bundle = joblib.load(transformer_path)
            if transformed.shape != (len(X), n_components):
                raise ValueError(
                    f"Invalid cached PCA feature shape for block '{block_name}'."
                )
            print(
                f"Reused PCA cache: {block_name} "
                f"({block.shape[1]} -> {n_components})",
                flush=True
            )
        else:
            from sklearn.preprocessing import StandardScaler
            from sklearn.decomposition import PCA

            scaler = StandardScaler()
            train_scaled = scaler.fit_transform(block[:n_train])
            all_scaled = scaler.transform(block)

            pca = PCA(
                n_components=n_components,
                svd_solver="randomized",
                random_state=RANDOM_SEED
            )
            pca.fit(train_scaled)
            transformed = pca.transform(all_scaled).astype(np.float32)

            transform_bundle = {
                "scaler": scaler,
                "pca": pca,
                "input_start": start,
                "input_end": end,
                "n_components": n_components,
                "fit_sample_count": n_train,
                "explained_variance_ratio_sum": float(
                    pca.explained_variance_ratio_.sum()
                ),
            }

            np.save(transformed_path, transformed)
            joblib.dump(transform_bundle, transformer_path)

            print(
                f"Computed PCA: {block_name} "
                f"({block.shape[1]} -> {n_components}), "
                f"explained_variance={transform_bundle['explained_variance_ratio_sum']:.4f}",
                flush=True
            )

        reduced_blocks.append(np.asarray(transformed, dtype=np.float32))
        fitted_transforms[block_name] = transform_bundle

    scalar_features = X[:, scalar_start:].astype(np.float32)
    reduced_blocks.append(scalar_features)

    X_reduced = np.hstack(reduced_blocks).astype(np.float32)

    expected_output_width = 3 * FT_PCA_COMPONENTS + 4
    if X_reduced.shape[1] != expected_output_width:
        raise RuntimeError(
            f"Unexpected reduced feature width: {X_reduced.shape[1]}; "
            f"expected {expected_output_width}."
        )

    print(
        f"FT feature reduction for {model_name}: "
        f"{X.shape[1]} -> {X_reduced.shape[1]}",
        flush=True
    )

    return X_reduced, fitted_transforms


import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


class FTTransformerNet(nn.Module):
    """FT-Transformer for continuous features with one token per feature."""

    def __init__(
        self,
        n_features,
        d_token=FT_D_TOKEN,
        n_heads=FT_HEADS,
        n_layers=FT_LAYERS,
        dropout=FT_DROPOUT
    ):
        super().__init__()
        self.n_features = n_features
        self.weight = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_features, d_token))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))

        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Sequential(
            nn.Linear(d_token, d_token),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token, 1)
        )

    def forward(self, x):
        tokens = (
            x.unsqueeze(-1) * self.weight.unsqueeze(0)
            + self.bias.unsqueeze(0)
        )
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([cls, tokens], dim=1))
        return self.head(self.norm(encoded[:, 0])).squeeze(-1)


class FTTransformerClassifier:
    """Training and probability prediction wrapper."""

    def __init__(self, device):
        self.device = device
        self.model = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        torch.manual_seed(RANDOM_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(RANDOM_SEED)

        self.model = FTTransformerNet(X.shape[1]).to(self.device)

        dataset = TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(y)
        )
        generator = torch.Generator().manual_seed(RANDOM_SEED)
        loader = DataLoader(
            dataset,
            batch_size=FT_BATCH_SIZE,
            shuffle=True,
            generator=generator,
            num_workers=0
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=FT_LEARNING_RATE,
            weight_decay=FT_WEIGHT_DECAY
        )
        criterion = nn.BCEWithLogitsLoss()

        for epoch in range(FT_EPOCHS):
            self.model.train()
            losses = []

            for batch_index, (features, labels) in enumerate(loader, start=1):
                features = features.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(features)
                loss = criterion(logits, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                losses.append(float(loss.detach().cpu()))

            if epoch == 0 or (epoch + 1) % 5 == 0:
                print(
                    f"FT-Transformer epoch {epoch + 1}/{FT_EPOCHS}, "
                    f"loss={np.mean(losses):.6f}",
                    flush=True
                )

        self.model.eval()
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        predictions = []

        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(X), FT_BATCH_SIZE):
                batch = torch.from_numpy(
                    X[start:start + FT_BATCH_SIZE]
                ).to(self.device)
                probability = torch.sigmoid(self.model(batch))
                predictions.append(probability.cpu().numpy())

        positive = (
            np.concatenate(predictions)
            if predictions
            else np.empty(0, dtype=np.float32)
        )
        return np.column_stack([1.0 - positive, positive])


def save_model(classifier, preprocessing, model_path, preprocessing_path, metadata):
    import joblib

    torch.save(
        {
            "state_dict": classifier.model.state_dict(),
            "n_features": classifier.model.n_features,
            "d_token": FT_D_TOKEN,
            "n_heads": FT_HEADS,
            "n_layers": FT_LAYERS,
            "dropout": FT_DROPOUT,
            "metadata": metadata,
        },
        model_path
    )
    joblib.dump(preprocessing, preprocessing_path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    predictor_output_dir = OUTPUT_DIR / PREDICTOR_NAME
    prediction_dir = predictor_output_dir / "prediction"
    model_dir = predictor_output_dir / "model"

    predictor_output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device()
    frames, dataset_table, model_names = load_data()

    all_frame, image_vectors, question_vectors, response_cache = extract_features(
        frames, dataset_table, device
    )

    n_train = len(frames["train"])
    n_validation = len(frames["validation"])
    validation_end = n_train + n_validation

    metric_rows = []
    coverage_rows = []

    for model_number, model_name in enumerate(model_names, start=1):
        print(
            f"\n[{model_number}/{len(model_names)}] "
            f"Training FT-Transformer for {model_name}",
            flush=True
        )

        raw_responses = all_frame[f"{model_name}_prediction"].astype(str).tolist()
        X_raw = feature_matrix(
            image_vectors,
            question_vectors,
            response_cache[model_name],
            raw_responses
        )

        X_reduced, pca_transforms = reduce_ft_features(
            X_raw,
            n_train=n_train,
            model_name=model_name,
            cache_dir=CACHE_DIR
        )

        X_train = X_reduced[:n_train]
        X_validation = X_reduced[n_train:validation_end]
        X_test = X_reduced[validation_end:]

        y_train = frames["train"][f"{model_name}_correct"].to_numpy(dtype=int)
        y_validation = frames["validation"][f"{model_name}_correct"].to_numpy(dtype=int)
        y_test = frames["test"][f"{model_name}_correct"].to_numpy(dtype=int)

        classifier = None

        model_metadata = {
            "predictor": PREDICTOR_NAME,
            "dataset": DATASET_NAME,
            "model_name": model_name,
            "input_feature_dimension": int(X_raw.shape[1]),
            "reduced_feature_dimension": int(X_reduced.shape[1]),
            "pca_components_per_embedding": FT_PCA_COMPONENTS,
            "pca_fit_sample_count": n_train,
            "training_sample_count": n_train,
            "image_model": IMAGE_MODEL,
            "text_model": TEXT_MODEL,
            "feature_order": [
                "clip_image_embedding_pca",
                "bge_question_embedding_pca",
                "bge_response_embedding_pca",
                "question_response_cosine",
                "log_response_characters",
                "log_response_words",
                "empty_response"
            ],
            "calibration": False
        }

        safe_name = re.sub(r"[^\w.-]+", "_", model_name)
        model_path = model_dir / f"{safe_name}.pt"
        preprocessing_path = model_dir / f"{safe_name}_preprocessing.joblib"

        if len(np.unique(y_train)) == 1:
            constant_probability = float(y_train.mean())
            p_validation = np.full(len(y_validation), constant_probability)
            p_test = np.full(len(y_test), constant_probability)
            model_metadata["constant_predictor"] = constant_probability
            import joblib
            joblib.dump(
                {
                    "metadata": model_metadata,
                    "pca_transforms": pca_transforms,
                    "constant_probability": constant_probability
                },
                preprocessing_path
            )
            print(
                f"Training labels contain one class; using constant probability "
                f"{constant_probability:.6f}.",
                flush=True
            )
        else:
            classifier = FTTransformerClassifier(device=device)
            classifier.fit(X_train, y_train)

            save_model(
                classifier,
                pca_transforms,
                model_path,
                preprocessing_path,
                model_metadata
            )

            p_validation = classifier.predict_proba(X_validation)[:, 1]
            p_test = classifier.predict_proba(X_test)[:, 1]

        evaluation_sets = [
            ("validation", frames["validation"], y_validation, p_validation),
            ("test", frames["test"], y_test, p_test)
        ]

        for split_name, split_frame, labels, probabilities in evaluation_sets:
            prediction_frame = pd.DataFrame({
                ID_COLUMN: split_frame[ID_COLUMN].astype(str).to_numpy(),
                "confidence": probabilities,
                "correct": labels,
                "predicted_correct_at_0.5": (probabilities >= 0.5).astype(int)
            })

            save_csv(
                prediction_frame,
                prediction_dir / f"{safe_name}_{split_name}.csv"
            )

            metric_values, threshold_values = evaluate(labels, probabilities)
            metric_rows.append({
                "predictor": PREDICTOR_NAME,
                "model": model_name,
                "split": split_name,
                **metric_values
            })

            for threshold_row in threshold_values:
                coverage_rows.append({
                    "predictor": PREDICTOR_NAME,
                    "model": model_name,
                    "split": split_name,
                    **threshold_row
                })

            print(
                f"{split_name}: AUROC={metric_values['AUROC']:.5f}, "
                f"AUPRC={metric_values['AUPRC']:.5f}, "
                f"Brier={metric_values['Brier_score']:.5f}, "
                f"ECE={metric_values['ECE']:.5f}",
                flush=True
            )

        save_csv(
            pd.DataFrame(metric_rows),
            predictor_output_dir / "evaluation_metrics.csv"
        )
        save_csv(
            pd.DataFrame(coverage_rows),
            predictor_output_dir / "coverage_risk_metrics.csv"
        )

        if classifier is not None:
            del classifier
        del X_raw, X_reduced, pca_transforms
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    run_config = {
        "predictor": PREDICTOR_NAME,
        "dataset": DATASET_NAME,
        "train_file": str(TRAIN_FILE),
        "validation_file": str(VALIDATION_FILE),
        "test_file": str(TEST_FILE),
        "dataset_tsv_file": str(DATASET_TSV_FILE),
        "image_model": IMAGE_MODEL,
        "text_model": TEXT_MODEL,
        "device": device,
        "random_seed": RANDOM_SEED,
        "pca_components_per_embedding": FT_PCA_COMPONENTS,
        "pca_fit_scope": "training_split_only",
        "calibration": False,
        "training_epochs": FT_EPOCHS,
        "training_batch_size": FT_BATCH_SIZE
    }

    (predictor_output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2),
        encoding="utf-8"
    )

    print(f"\nCompleted. Predictor outputs: {predictor_output_dir}")
    print(f"Shared feature cache: {CACHE_DIR}")


if __name__ == "__main__":
    main()
