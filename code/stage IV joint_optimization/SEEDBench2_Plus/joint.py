# -*- coding: ascii -*-
"""Joint order and threshold optimization for MM-LargeCascadeBench.

Python >= 3.10. Install dependencies with python -m pip install numpy pandas matplotlib
Random comparisons reuse the 150 Stage I groups and their saved Stage III policies.
Each plot contains 900 random cascades, six main cascades and two single models.
Run this file after editing the configuration below. No model training is needed.

Each predictor starts from its own Stage III policy, including its Stage II order.
The model set is fixed. Each search maximizes validation hits and breaks ties by
lower mean cost. All policies are retained without cross-predictor selection.
The search is heuristic. Neither a strict improvement nor global optimality is
guaranteed. Test data never enter the cascade search.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# ======================================================================
# 1. EDIT SEARCH LIMITS, INPUT PATHS AND OUTPUT PATHS HERE
# ======================================================================
RUN_RANDOM_GROUPS = True   # False skips all random-group inputs, searches and plots.
MAX_ROUNDS = 6             # Joint rounds PER START, shared by main and random runs.
EXTRA_STARTS = 4           # 0 searches only from each saved Stage III solution.
GATE_PASSES = 5            # Maximum coordinate passes for each fixed order.
PLOT_RANDOM_GROUPS = True  # Requires matplotlib only when both switches are True.
ANNOTATE_POINTS = True   # Show repository abbreviations and single-model labels.
SAVE_RANDOM_DETAILS = False  # True also saves per-sample CSVs for all random policies.

# Each comparison uses six predictors. Validation plots are always generated
# when both switches are True. Enable EVALUATE_TEST for the test figure as well.
# Optional: reuse a complete joint_<timestamp> directory from this or the previous
# script. Read both full before_after.csv files and bypass all joint searches.
PLOT_ONLY_RUN = r""  # e.g. r"D:\results\joint_20261227_120000_000000"
TRAIN_FILE = r"MM-LargeCascadeBench\dataset\cascade\SEEDBench2_Plus_train.csv"     # default: dataset/cascade/<dataset>_train.csv
# "train" follows the original evaluation protocol. "plotted_split" shows
# the two observed extremes on the displayed split as descriptive references.
BASELINE_SELECTION = "train"

# Optional overrides for existing random groups. Empty paths use PROJECT_ROOT.
# Set RANDOM_STAGE3_DIR to the random_150_groups folder or its parent run.
RANDOM_GROUPS_FILE = r"MM-LargeCascadeBench\code\stage I model_selection\SEEDBench2_Plus\random_model_combinations\random_group_members.csv"  # e.g. r"D:\data\random_model_combinations\random_group_members.csv"
RANDOM_STAGE3_DIR = r"MM-LargeCascadeBench\code\stage III threshold_optimization\SEEDBench2_Plus\threshold_results_xxxxx\random_150_groups"   # e.g. r"D:\results\threshold_results_xxxxx\random_150_groups"

PROJECT_ROOT = r"MM-LargeCascadeBench"
DATASET_NAME = "SEEDBench2_Plus"
METHOD = "method2"  # method1, method2, method3 or method4 in the original tree

# Original repository mode. Empty paths use the project structure above.
# If several runs exist, select the intended run explicitly.
STAGE3_DIR = r"MM-LargeCascadeBench\code\stage III threshold_optimization\SEEDBench2_Plus\threshold_results_xxxxx\method2"       # e.g. r"D:\runs\threshold_results_xxxxx\method2"
VALIDATION_FILE = r"MM-LargeCascadeBench\code\stage III preparation\SEEDBench2_Plus\validation_xxxxx\method2\method2_validation_data.csv"  # e.g. r"D:\runs\validation_xxxxx\method2\method2_validation_data.csv"
OUTPUT_ROOT = r"MM-LargeCascadeBench\code\stage IV joint_optimization\SEEDBench2_Plus"      # e.g. r"D:\results\joint". A new subdirectory is always created.

# Optional alternative for the previous method1_cascade_sweep.py.
# Point to ONE run with N01/stage3, ..., N11/stage3, or to a single Nxx folder.
# Leave STAGE3_DIR and VALIDATION_FILE empty in this mode.
SWEEP_RUN = r""

# The random groups use this raw validation CSV and all their model scores.
# These paths also support main sweeps with missing prepared data or scores.
RAW_VALIDATION_FILE = r"MM-LargeCascadeBench\dataset\cascade\SEEDBench2_Plus_val.csv"  # default: dataset/cascade/<dataset>_val.csv
VAL_SCORE_ROOT = r"MM-LargeCascadeBench\dataset\confidence\SEEDBench2_Plus"       # default: dataset/confidence/<dataset>
VAL_DIRS = {}              # e.g. {"mlp": r"D:\scores\mlp\prediction"}
VAL_OVERRIDES = {}         # e.g. {("mlp", "Ovis2-2B"): r"D:\data\ovis_validation.csv"}

# Optional test replay uses all frozen joint policies.
EVALUATE_TEST = True
TEST_FILE = r"MM-LargeCascadeBench\dataset\cascade\SEEDBench2_Plus_test.csv"         # default: dataset/cascade/<dataset>_test.csv
TEST_SCORE_ROOT = r"MM-LargeCascadeBench\dataset\confidence\SEEDBench2_Plus"   # default: dataset/confidence/<dataset>
TEST_DIRS = {}          # e.g. {"mlp": r"D:\scores\mlp\prediction"}
TEST_OVERRIDES = {}     # e.g. {("mlp", "Ovis2-2B"): r"D:\data\ovis_test.csv"}

PREDICTORS = (
    "lightgbm", "logistic_regression", "mlp",
    "catboost", "ft_transformer", "tabiclv2",
)
# These six predictors define the six main points and 150 x 6 random points.
ID_COLUMN = "dataset_idx"
SEED = 20261108
DP_LIMIT = 14          # above this size use local order moves to bound memory
LOCAL_MOVES = 12       # swap and insertion trials for larger chains
SAVE_DETAILS = True
MUST_MATCH_BASELINE = True   # check saved validation metrics and exits when available

# Shared scatter conventions from code/evaluation/<dataset>/test_set_cascade_evaluation_all.py.
DPI = 300
FIGURE_SIZE = (14, 10)
PREDICTOR_COLORS = {
    "lightgbm": "tab:blue",
    "logistic_regression": "tab:orange",
    "mlp": "tab:green",
    "catboost": "tab:red",
    "ft_transformer": "tab:purple",
    "tabiclv2": "tab:brown",
}
PREDICTOR_SHORT = {
    "lightgbm": "LGBM",
    "logistic_regression": "LR",
    "mlp": "MLP",
    "catboost": "CatBoost",
    "ft_transformer": "FT-Trans",
    "tabiclv2": "TabICLv2",
}
METHOD_MARKERS = {
    "method1": "o",
    "method2": "s",
    "method3": "^",
    "method4": "D",
}
METHOD_LABELS = {
    "method1": "Method 1",
    "method2": "Method 2",
    "method3": "Method 3",
    "method4": "Method 4",
}
BASELINE_STYLES = {
    "lowest_cost": ("X", "Lowest-cost single model"),
    "highest_accuracy": ("P", "Highest-accuracy single model"),
}

HERE = Path(__file__).resolve().parent
REJECT = float(np.nextafter(1.0, np.inf))
ARROW = " -> "


def path_of(s):
    p = Path(s).expanduser()
    return p if p.is_absolute() else HERE / p


def require(ok, message):
    if not ok:
        raise ValueError(message)


def display(value):
    return str(value).encode("ascii", "backslashreplace").decode("ascii")


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, allow_nan=False, indent=2),
                    encoding="ascii")


def save_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(path, index=False, encoding="ascii", errors="backslashreplace")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def exactly_one(paths, description):
    found = sorted(set(paths))
    if len(found) != 1:
        raise ValueError(f"Expected one {description}. Found {len(found)}. "
                         f"Set an explicit input path. Matches: {found[:6]}")
    return found[0]


@dataclass(frozen=True)
class Job:
    label: str
    method: str
    folder: Path
    table: Path
    expected_n: int | None = None
    members: tuple[str, ...] = ()  # Nonempty only for Stage I random groups.


def locate_jobs(root):
    if SWEEP_RUN:
        require(not STAGE3_DIR and not VALIDATION_FILE,
                "Use SWEEP_RUN alone or use STAGE3_DIR and VALIDATION_FILE.")
        run = path_of(SWEEP_RUN)
        folders = [run] if re.fullmatch(r"N\d+", run.name) else [
            p for p in run.glob("N*") if p.is_dir() and re.fullmatch(r"N\d+", p.name)]
        require(folders, f"No Nxx directories in {run}")
        return [Job(p.name, "method1", p / "stage3",
                    p / "stage3" / "method1_validation_data.csv", int(p.name[1:]))
                for p in sorted(folders, key=lambda x: int(x.name[1:]))]

    base = root / "code" / "stage III threshold_optimization" / DATASET_NAME
    if STAGE3_DIR:
        folder = path_of(STAGE3_DIR)
        if (folder / METHOD).is_dir():
            folder = folder / METHOD
    else:
        folder = exactly_one([p for p in base.glob(f"threshold_results_*/{METHOD}")
                              if all((p / name / "policy.json").is_file() for name in PREDICTORS)],
                             f"Stage III policy directory in {base}")
    if VALIDATION_FILE:
        table = path_of(VALIDATION_FILE)
    else:
        prep = root / "code" / "stage III preparation" / DATASET_NAME
        filename = METHOD + "_validation_data.csv"
        options = list(prep.glob(f"validation_*/{METHOD}/{filename}"))
        # Match the saved preparation run by name, not by an obsolete drive letter.
        if len(options) > 1:
            meta = read_json(folder / PREDICTORS[0] / "policy.json")
            source = str(meta.get("validation_input_file", "")).replace("\\", "/")
            options = [p for p in options if source.endswith("/" + p.parent.parent.name
                                                               + "/" + METHOD + "/" + filename)]
        table = exactly_one(options, f"prepared validation CSV in {prep}")
    return [Job(METHOD, METHOD, folder, table)]


def random_jobs(root, main_jobs):
    """Read only existing Stage I group IDs and members. Never sample replacements."""
    path = (path_of(RANDOM_GROUPS_FILE) if RANDOM_GROUPS_FILE else
            root / "code" / "stage I model_selection" / DATASET_NAME /
            "random_model_combinations" / "random_group_members.csv")
    if not path.is_file():
        raise FileNotFoundError(f"Set RANDOM_GROUPS_FILE to the Stage I membership CSV: {path}")
    members = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    members.columns = members.columns.str.strip()
    fields = {"group_id", "group_size", "model_name"}
    require(fields.issubset(members.columns), f"Missing columns in {path}: {fields - set(members)}")
    for key in fields:
        members[key] = members[key].str.strip()
        require(not members[key].eq("").any(), f"Empty {key} in {path}")

    if RANDOM_STAGE3_DIR:
        folder = path_of(RANDOM_STAGE3_DIR)
        if (folder / "random_150_groups").is_dir():
            folder = folder / "random_150_groups"
    elif SWEEP_RUN:
        base = root / "code" / "stage III threshold_optimization" / DATASET_NAME
        folder = exactly_one([p for p in base.glob("threshold_results_*/random_150_groups")
                              if p.is_dir()], "random policy folder. Set RANDOM_STAGE3_DIR")
    else:
        folder = main_jobs[0].folder.parent / "random_150_groups"
    require(folder.is_dir(), f"Set RANDOM_STAGE3_DIR to a Stage III random policy folder: {folder}")

    jobs = []
    counts = {k: 0 for k in range(8, 13)}
    for label, rows in members.groupby("group_id", sort=False):
        require(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", label) and not label.endswith("."),
                f"Invalid group ID: {label!r}")
        names = tuple(rows["model_name"])
        k = len(names)
        sizes = pd.to_numeric(rows["group_size"], errors="raise")
        require(k in counts and (sizes == k).all() and len(set(names)) == k,
                f"Invalid or duplicated membership in {label} from {path}")
        jobs.append(Job(label, "random", folder / label, raw_path(root, "validation"), k, names))
        counts[k] += 1
    require(len(jobs) == 150 and all(v == 30 for v in counts.values()),
            f"Expected 30 Stage I groups at each size from 8 through 12. Found {counts}.")
    require(len({j.label.casefold() for j in jobs}) == 150, "Case-insensitive group ID collision.")
    return jobs, path


def verify_random_policy(job, predictor, meta):
    """Check the original set, independent of the order in the membership CSV."""
    order = meta.get("model_order")
    gates = meta.get("thresholds")
    k = job.expected_n
    tag = f"{job.label}/{predictor}"
    require(meta.get("group_id") == job.label and meta.get("predictor") == predictor,
            f"Wrong group or predictor in Stage III policy: {tag}")
    require(meta.get("group_size", k) == k and isinstance(order, list) and len(order) == k
            and set(order) == set(job.members),
            f"Stage I members differ from the Stage III policy: {tag}")
    require(isinstance(gates, list) and len(gates) == k and gates[-1] is None and
            all(g is not None and 0.0 <= float(g) <= REJECT for g in gates[:-1]),
            f"Expected the original Stage III thresholds with a null last gate: {tag}")


def preflight_random(jobs, predictors):
    missing = []
    for job in jobs:
        for predictor in predictors:
            source = job.folder / predictor / "policy.json"
            if not source.is_file():
                missing.append(str(source))
            else:
                verify_random_policy(job, predictor, read_json(source))
    require(not missing, f"Missing {len(missing)} Stage III warm starts. "
            f"Check RANDOM_STAGE3_DIR or PREDICTORS. Examples: {missing[:4]}")


def read_table(path, precision=None, raw_split=False):
    if not path.is_file():
        raise FileNotFoundError(path)
    keep = None
    if raw_split:
        keep = lambda col: col.strip() == ID_COLUMN or col.strip().endswith(("_correct", "_cost"))
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={ID_COLUMN: str}, low_memory=False,
                     usecols=keep, float_precision=precision)
    df.columns = [str(c).strip() for c in df.columns]
    require(not df.empty and ID_COLUMN in df and df.columns.is_unique,
            f"Empty data, missing {ID_COLUMN}, or duplicate columns in {path}")
    ids = df[ID_COLUMN].astype("string").str.strip()
    require(not ids.isna().any() and not ids.eq("").any() and ids.is_unique,
            f"Invalid or duplicate sample IDs in {path}")
    df.index = pd.Index(ids.astype(str), name=ID_COLUMN)
    return df


def numeric(df, name, kind):
    require(name in df, f"Missing {kind} column {name}")
    series = df[name]
    if kind == "label":
        series = series.astype(str).str.strip().str.lower().replace({"true": "1", "false": "0"})
    v = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    require(np.isfinite(v).all() and (v >= 0).all(), f"Invalid {kind} in {name}")
    if kind == "label":
        require(np.isin(v, [0, 1]).all(), f"Nonbinary labels in {name}")
        return v.astype(np.int32)
    if kind == "score":
        require((v <= 1).all(), f"Score above one in {name}")
    return v


@dataclass
class Data:
    names: tuple[str, ...]
    ids: np.ndarray
    scores: np.ndarray
    y: np.ndarray
    costs: np.ndarray


def prepared_data(frame, predictor, root):
    # Model identity comes from the column name, never from a new trial position.
    stages = {}
    for col in frame.columns:
        match = re.fullmatch(r"A(\d+)__(.+)__correct", col)
        if match:
            pos, name = int(match.group(1)), match.group(2)
            require(pos not in stages, f"Duplicate validation position {pos}")
            stages[pos] = name
    k = len(stages)
    require(k > 0 and sorted(stages) == list(range(1, k+1)),
            "Expected Stage III columns such as A1__MODEL__correct.")
    names = tuple(stages[i] for i in range(1, k+1))
    require(len(set(names)) == k, "Duplicate model names in validation data.")
    scores, ys, costs = [], [], []
    for pos, name in enumerate(names, 1):
        prefix = f"A{pos}__{name}__"
        ys.append(numeric(frame, prefix+"correct", "label"))
        costs.append(numeric(frame, prefix+"cost", "cost"))
        key = prefix+predictor+"_confidence"
        if k == 1:
            scores.append(np.zeros(len(frame)))
        elif key in frame and not frame[key].isna().any():
            scores.append(numeric(frame, key, "score"))
        else:
            # Never invent zeros for a missing last-stage score vector.
            raw = read_scores(root, "validation", predictor, name, frame.index, ys[-1])
            if key in frame:
                valid = frame[key].notna().to_numpy()
                require(np.allclose(raw[valid], numeric(frame.loc[valid], key, "score"),
                                    rtol=1e-12, atol=1e-15), f"Conflicting scores for {name}")
            scores.append(raw)
    return Data(names, frame.index.to_numpy(), np.column_stack(scores),
                np.column_stack(ys), np.column_stack(costs))




# ======================================================================
# 2. Policy replay and validation of the warm start
# ======================================================================
@dataclass(frozen=True)
class Plan:
    # Both tuples refer to the fixed validation column indices.
    # gates[j] belongs to model j, irrespective of its current position.
    # The current last gate is dormant and is always exported as null.
    order: tuple[int, ...]
    gates: tuple[float, ...]
    hits: int
    cost: float

    @property
    def key(self):
        return -self.hits, self.cost

    def thresholds(self):
        return [self.gates[j] for j in self.order[:-1]] + [None]


def simulate(d, order, gates):
    count = len(d.ids)
    active = np.ones(count, dtype=bool)
    stop = np.full(count, -1, dtype=np.int32)
    paid = np.zeros(count)
    for j in order:
        paid[active] += d.costs[active, j]
        if j == order[-1]:
            stop[active] = j
            break
        take = active & (d.scores[:, j] >= gates[j])
        stop[take] = j
        active[take] = False
        if not active.any():
            break
    return stop, paid, d.y[np.arange(count), stop]


def evaluate(d, order, gates):
    _, costs, labels = simulate(d, order, gates)
    return Plan(tuple(order), tuple(gates), int(labels.sum()), float(costs.mean()))


def replay(d, plan):
    stop, paid, labels = simulate(d, plan.order, plan.gates)
    depth = np.argsort(plan.order)[stop] + 1
    return {
        ID_COLUMN: d.ids,
        "stop_stage": depth,
        "returned_model": np.asarray(d.names)[stop],
        "correct": labels,
        "cumulative_cost": paid,
        "model_call_count": depth,
    }


def metrics(details):
    paid = details["cumulative_cost"]
    correct = details["correct"]
    return {
        "sample_count": len(correct),
        "correct_count": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "mean_cost": float(paid.mean()),
        "total_cost": float(paid.sum()),
        "mean_model_calls": float(details["model_call_count"].mean()),
    }


def decode_policy(d, meta, job, predictor):
    k = len(d.names)
    models = meta.get("model_order")
    levels = meta.get("thresholds")
    require(isinstance(models, list) and len(models) == k and set(models) == set(d.names),
            "The policy and the validation table must have identical model sets.")
    require(job.expected_n in (None, k), f"{job.label} does not contain the expected model count.")
    for field, target in (("method", job.method), ("predictor", predictor), ("model_count", k)):
        if field in meta:
            require(meta[field] == target, f"Policy {field} mismatch: {meta[field]} vs {target}")
    require(isinstance(levels, list) and (len(levels) == k-1 or
            (len(levels) == k and levels[-1] is None)), "Invalid Stage III thresholds.")
    order = tuple(d.names.index(m) for m in models)
    gates = [REJECT] * k
    for j, value in zip(order[:-1], levels):
        require(value is not None and 0 <= float(value) <= REJECT,
                f"Invalid gate for {d.names[j]}: {value}")
        gates[j] = float(value)
    return evaluate(d, order, gates)


def check_baseline(d, plan, meta, details_path):
    actual = replay(d, plan)
    errors = []
    vals = metrics(actual)
    for field in ("sample_count", "correct_count", "accuracy", "mean_cost"):
        for key in (field, "validation_" + field):
            if key in meta and not math.isclose(float(meta[key]), vals[field],
                                                rel_tol=1e-9, abs_tol=1e-14):
                errors.append(f"{key}: saved {meta[key]}, replayed {vals[field]}")
    if details_path.is_file():
        ref = read_table(details_path)
        if len(ref) != len(d.ids) or not ref.index.isin(d.ids).all():
            errors.append("validation IDs differ")
        else:
            ref = ref.loc[d.ids]
            if "returned_model" in ref:
                count = int((ref["returned_model"].astype(str).to_numpy()
                             != actual["returned_model"]).sum())
                if count:
                    errors.append(f"{count} different returned models")
            if "correct" in ref and not np.array_equal(
                    numeric(ref, "correct", "label"), actual["correct"]):
                errors.append("per-sample correctness differs")
            if "cumulative_cost" in ref and not np.allclose(
                    numeric(ref, "cumulative_cost", "cost"), actual["cumulative_cost"],
                    rtol=1e-9, atol=1e-14):
                errors.append("per-sample costs differ")
    return errors


def warm_start(job, predictor, tables, root):
    source = job.folder / predictor / "policy.json"
    meta = read_json(source)
    if job.members:
        verify_random_policy(job, predictor, meta)
        # Use Stage I column indices and map the Stage III order and gates by name.
        d = raw_data(root, "validation", predictor, job.members,
                     frame=tables["frame"], cache=tables["cache"])
        start = decode_policy(d, meta, job, predictor)
        errors = check_baseline(d, start, meta, source.with_name("validation_details.csv"))
        if errors:
            message = f"Random policy replay mismatch in {source}: {errors}"
            require(not MUST_MATCH_BASELINE, message)
            print(display("Warning: " + message))
        return d, start, "raw"
    # Stage III reads its CSV with pandas defaults. A sweep may have exported
    # floating-point scores after computing its policy in memory.
    choices = (None, "round_trip") if job.expected_n is None else ("round_trip", None)
    issues = []
    if not job.table.is_file() and job.expected_n is not None:
        raw = raw_data(root, "validation", predictor, tuple(meta["model_order"]))
        start = decode_policy(raw, meta, job, predictor)
        errors = check_baseline(raw, start, meta, source.with_name("validation_details.csv"))
        if errors:
            require(not MUST_MATCH_BASELINE, f"Raw validation replay mismatch: {errors}")
            print(display(f"Warning: raw validation replay mismatch for {source}: {errors}"))
        return raw, start, "raw"
    for precision in choices:
        if precision not in tables:
            tables[precision] = read_table(job.table, precision=precision)
        d = prepared_data(tables[precision], predictor, root)
        start = decode_policy(d, meta, job, predictor)
        errors = check_baseline(d, start, meta, source.with_name("validation_details.csv"))
        if not errors:
            return d, start, precision or "default"
        if not MUST_MATCH_BASELINE:
            print(display(f"Warning: replay mismatch for {source}: {errors}"))
            return d, start, precision or "default"
        issues.append(f"{precision or 'default'}: {errors}")
    raise ValueError(f"Cannot reproduce the Stage III policy in {source} on {job.table}. "
                     f"Check the selected run and unrounded scores. {issues}")


# ======================================================================
# 3. Joint search
# ======================================================================
def submask_totals(masks, weights):
    """Return totals over all samples whose acceptance masks are subsets of R."""
    k = weights.shape[1]
    sums = np.empty((1 << k, k), dtype=np.float64)
    for j in range(k):
        sums[:, j] = np.bincount(masks, weights=weights[:, j], minlength=1 << k)
    # Subset zeta transform. Row R now includes every mask contained in R.
    for b in range(k):
        parts = sums.reshape(-1, 2, 1 << b, k)
        parts[:, 1] += parts[:, 0]
    return sums


class JointSearch:
    def __init__(self, d, seed):
        self.d = d
        self.k = len(d.names)
        self.rng = np.random.default_rng(seed)
        self.rows = np.arange(len(d.ids))
        self.grids, self.ranks = [], []
        self.history = []
        for j in range(self.k):
            scores = d.scores[:, j]
            grid = np.unique(np.r_[0.0, scores, REJECT])
            self.grids.append(grid)
            self.ranks.append(np.searchsorted(grid, scores))

    def best_gate(self, j, gain):
        # gain[i] is the change in hits if model j replaces the suffix for i.
        # All tied scores switch together. The first maximum is cheapest because
        # accepting more samples can only remove nonnegative downstream costs.
        bins = np.bincount(self.ranks[j], weights=gain, minlength=len(self.grids[j]))
        hits = bins[::-1].cumsum()[::-1]
        return float(self.grids[j][np.argmax(hits)])

    def refine(self, plan):
        """Maximize over one threshold at a time, including every breakpoint."""
        d = self.d
        position = np.argsort(plan.order)
        for _ in range(GATE_PASSES):
            changed = False
            for i in self.rng.permutation(self.k - 1):
                j = plan.order[i]
                gates = list(plan.gates)
                gates[j] = REJECT
                # With gate j disabled, an exit after position i indicates reach.
                fallback, _, _ = simulate(d, plan.order, gates)
                reached = position[fallback] > i
                delta = (d.y[:, j] - d.y[self.rows, fallback]) * reached
                gates[j] = self.best_gate(j, delta)
                if gates[j] == plan.gates[j]:
                    continue
                trial = evaluate(d, plan.order, gates)
                if trial.key < plan.key:
                    plan, changed = trial, True
            if not changed:
                break
        return plan

    def reorder_dp(self, plan):
        """Optimize the entire order AND the penultimate gate in one DP step.

        For remaining set R, a sample reaches R iff no model outside R would
        accept it at its current gate. For |R| >= 3, try every possible next
        model and add the best value for R without that model. For |R| = 2,
        jointly choose the penultimate model, its gate and the forced fallback.
        Gates before the last two positions stay attached to their models.
        This subproblem is exact, while the overall alternating search is not.
        """
        d, k = self.d, self.k
        if k == 1:
            return plan
        full = (1 << k) - 1
        accept = d.scores >= np.asarray(plan.gates)
        masks = accept.astype(np.int64) @ (1 << np.arange(k, dtype=np.int64))
        gains = submask_totals(masks, accept * d.y).astype(np.int64)
        charges = submask_totals(masks, d.costs)
        hits = [0] * (full + 1)
        costs = [0.0] * (full + 1)
        choice = [-1] * (full + 1)
        tail_gate = {}
        for r in range(1, full + 1):
            size = r.bit_count()
            if size < 2:
                continue
            if size == 2:
                reached = (masks & (full ^ r)) == 0
            best = None
            for j in plan.order:
                bit = 1 << j
                if not r & bit:
                    continue
                rest = r ^ bit
                if size == 2:
                    last = rest.bit_length() - 1
                    gain = (d.y[:, j] - d.y[:, last]) * reached
                    gate = self.best_gate(j, gain)
                    take = reached & (d.scores[:, j] >= gate)
                    go = reached & ~take
                    h = int(d.y[take, j].sum() + d.y[go, last].sum())
                    c = float(charges[r, j] + d.costs[go, last].sum())
                else:
                    h = int(gains[r, j]) + hits[rest]
                    c = float(charges[r, j]) + costs[rest]
                if best is None or (-h, c) < best:
                    best = (-h, c)
                    hits[r], costs[r], choice[r] = h, c, j
                    if size == 2:
                        tail_gate[r] = gate
        r = full
        order, gates = [], list(plan.gates)
        while r.bit_count() > 1:
            j = choice[r]
            order.append(j)
            if r.bit_count() == 2:
                gates[j] = tail_gate[r]
            r ^= 1 << j
        order.append(r.bit_length() - 1)
        trial = evaluate(d, order, gates)
        require(trial.hits == hits[full] and math.isclose(
            trial.cost, costs[full] / len(d.ids), rel_tol=1e-9, abs_tol=1e-14),
            "DP result does not match sample-level replay.")
        return trial


    def move(self, plan, change_gates):
        order = list(plan.order)
        a, b = map(int, self.rng.choice(self.k, 2, replace=False))
        if self.rng.integers(2):
            order[a], order[b] = order[b], order[a]
        else:
            order.insert(b, order.pop(a))
        gates = list(plan.gates)
        if change_gates:
            n = int(self.rng.integers(1, min(3, self.k - 1) + 1))
            for j in self.rng.choice(order[:-1], n, replace=False):
                gates[j] = float(self.rng.choice(self.grids[j]))
        return evaluate(self.d, order, gates)

    def improve(self, plan):
        # Retain the input even if the best reordering has an equal score.
        # Refine each proposed order before deciding whether to accept it.
        candidates = [plan, self.refine(plan)]
        if self.k <= DP_LIMIT:
            ranked = self.reorder_dp(plan)
            candidates.append(self.refine(ranked))
        else:
            for move_id in range(LOCAL_MOVES):
                candidates.append(self.refine(self.move(plan, move_id % 2 == 1)))
        return min(candidates, key=lambda p: p.key)

    def log(self, start, step, state, best):
        self.history.append({
            "start": start, "round": step, "correct_count": state.hits,
            "accuracy": state.hits / len(self.d.ids), "mean_cost": state.cost,
            "best_accuracy": best.hits / len(self.d.ids), "best_mean_cost": best.cost,
            "model_order": json.dumps([self.d.names[j] for j in state.order]),
            "thresholds": json.dumps(state.thresholds())
        })

    def run(self, initial):
        # The first evaluation is exactly the original Stage III policy.
        best = initial
        self.log(0, 0, initial, initial)
        if self.k == 1:
            return best
        for start in range(EXTRA_STARTS + 1):
            state = initial if start == 0 else self.move(best, True)
            if start:
                best = min(best, state, key=lambda p: p.key)
                self.log(start, 0, state, best)
            for step in range(1, MAX_ROUNDS + 1):
                trial = self.improve(state)
                best = min(best, trial, key=lambda p: p.key)
                self.log(start, step, trial, best)
                if trial.key >= state.key:
                    break
                state = trial
        require(best.key <= initial.key, "Warm-start protection failed.")
        return best


# ======================================================================
# 4. Export the fixed validation decisions and changes in cascade structure
# ======================================================================
@dataclass
class Result:
    job: Job
    predictor: str
    names: tuple[str, ...]
    initial: Plan
    joint: Plan
    policy: dict
    directory: Path
    validation: dict


def compare(d, initial, joint, directory, split, save_details=SAVE_DETAILS):
    old, new = replay(d, initial), replay(d, joint)
    a, b = metrics(old), metrics(new)
    changed_model = old["returned_model"] != new["returned_model"]
    old_depth, new_depth = old["stop_stage"], new["stop_stage"]
    prefix = 0
    for i, j in zip(initial.order, joint.order):
        if i != j:
            break
        prefix += 1
    same_path = (old_depth == new_depth) & (old_depth <= prefix)
    row = {"sample_count": len(d.ids)}
    for key in ("correct_count", "accuracy", "mean_cost", "mean_model_calls"):
        row["initial_" + key] = a[key]
        row["joint_" + key] = b[key]
        row["delta_" + key] = b[key] - a[key]
    row["changed_returned_model_fraction"] = float(changed_model.mean())
    row["changed_call_path_fraction"] = float((~same_path).mean())
    row["wrong_to_correct"] = int((new["correct"] > old["correct"]).sum())
    row["correct_to_wrong"] = int((new["correct"] < old["correct"]).sum())
    if save_details:
        detail = dict(new)
        detail.update({"initial_" + k: v for k, v in old.items() if k != ID_COLUMN})
        detail["returned_model_changed"] = changed_model
        detail["call_path_changed"] = ~same_path
        save_csv(directory / f"{split}_details.csv", detail)
    return row, b, new


def structure(d, initial, joint, details, folder):
    table, levels = [], []
    for pos, j in enumerate(joint.order, 1):
        prev = initial.order.index(j) + 1
        before = initial.thresholds()[prev - 1]
        after = joint.thresholds()[pos - 1]
        table.append({
            "model": d.names[j], "initial_position": prev, "joint_position": pos,
            "position_change": pos - prev,
            "initial_threshold": before, "joint_threshold": after,
            "threshold_change": None if before is None or after is None else after - before,
            "initial_forced": before is None, "joint_forced": after is None,
        })
        levels.append({
            "stage": pos, "model": d.names[j], "threshold": after,
            "stopping_rule": "forced_return" if after is None else "confidence >= threshold",
            "reached_sample_count": int((details["stop_stage"] >= pos).sum()),
            "stopped_sample_count": int((details["stop_stage"] == pos).sum()),
        })
    save_csv(folder / "model_changes.csv", table)
    save_csv(folder / "thresholds.csv", levels)


def optimize(job, predictor, tables, out, root, reference_ids):
    d, initial, precision = warm_start(job, predictor, tables, root)
    ids = frozenset(normalized(d.ids))
    require(reference_ids is None or ids == reference_ids,
            f"Different validation IDs in {job.label}/{predictor}.")
    folder = out / job.label / predictor
    source = job.folder / predictor / "policy.json"
    identity = {"dataset": DATASET_NAME, "case": job.label, "method": job.method,
                "predictor": predictor, "model_count": len(d.names)}
    if job.members:
        identity.update(group_id=job.label, group_size=len(job.members))
    key = f"{SEED}/{DATASET_NAME}/{job.label}/{predictor}"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
    t0 = time.perf_counter()
    search = JointSearch(d, seed)
    joint = search.run(initial)
    seconds = time.perf_counter() - t0
    row, vals, details = compare(d, initial, joint, folder, "validation",
                                 SAVE_RANDOM_DETAILS if job.members else SAVE_DETAILS)
    require(vals["correct_count"] == joint.hits and vals["mean_cost"] == joint.cost,
            "Inconsistent validation replay.")
    structure(d, initial, joint, details, folder)
    save_csv(folder / "search_history.csv", search.history)
    order = [d.names[j] for j in joint.order]
    original = [d.names[j] for j in initial.order]
    policy = {
        **identity, **vals, "model_order": order, "thresholds": joint.thresholds(),
        "validation_input_file": str(raw_path(root, "validation") if precision == "raw" else job.table),
        "validation_float_precision": precision,
        "warm_start_file": str(source), "random_seed": seed,
        "stopping_rule": "Return at confidence >= threshold. Always return the last answer.",
        "objective": "Maximize validation accuracy, then minimize mean cumulative cost.",
        "search_algorithm": ("Single model" if len(order) == 1 else
                             "Subset DP with tail gate search and coordinate refinement"
                             if len(order) <= DP_LIMIT else
                             "Swaps and insertions with coordinate refinement"),
        "exact_global_optimum_guaranteed": len(order) <= 2,
        "confidence_type": "raw uncalibrated confidence",
        "confidence_predictor_cost_included": False,
        "extra_starts": EXTRA_STARTS, "max_rounds": MAX_ROUNDS,
        "gate_passes": GATE_PASSES, "dp_limit": DP_LIMIT, "local_moves": LOCAL_MOVES,
    }
    save_json(folder / "policy.json", policy)
    save_json(folder / "initial_policy.json", read_json(source))
    summary = {
        **identity, **row, "order_changed": joint.order != initial.order,
        "initial_order": ARROW.join(original), "joint_order": ARROW.join(order),
        "initial_thresholds": json.dumps(initial.thresholds()),
        "joint_thresholds": json.dumps(joint.thresholds()), "search_seconds": seconds,
        "policy_path": str(folder / "policy.json"), "warm_start_file": str(source),
    }
    print(display(f"[{job.label}/{predictor}] validation accuracy "
                  f"{row['initial_accuracy']:.6f} -> {joint.hits / len(d.ids):.6f}, "
                  f"mean cost {initial.cost:.12g} -> {joint.cost:.12g}, "
                  f"search {seconds:.2f}s"), flush=True)
    return Result(job, predictor, d.names, initial, joint, policy, folder, summary), ids


# ======================================================================
# 5. Optional raw data loading and test replay
# ======================================================================
def normalized(ids):
    values = pd.Index([re.sub(r"^(-?\d+)\.0+$", r"\1", str(s).strip()) for s in ids])
    require(values.is_unique, "Sample IDs collide after normalization.")
    return values


def raw_path(root, split):
    filename = RAW_VALIDATION_FILE if split == "validation" else TEST_FILE
    suffix = "val" if split == "validation" else "test"
    return (path_of(filename) if filename else
            root / "dataset" / "cascade" / f"{DATASET_NAME}_{suffix}.csv")


def prediction_path(root, split, predictor, model):
    if split == "validation":
        base, folders, overrides = VAL_SCORE_ROOT, VAL_DIRS, VAL_OVERRIDES
    else:
        base, folders, overrides = TEST_SCORE_ROOT, TEST_DIRS, TEST_OVERRIDES
    if (predictor, model) in overrides:
        return path_of(overrides[predictor, model])
    base = path_of(base) if base else root / "dataset" / "confidence" / DATASET_NAME
    if folders.get(predictor):
        paths = [path_of(folders[predictor])]
    else:
        # Fixed priority avoids ambiguity with duplicate prediction_<name> exports.
        paths = [base / predictor / "prediction", base / ("prediction_" + predictor),
                 base / predictor, base]
    safe = re.sub(r"[^\w.-]+", "_", model)
    digest = hashlib.sha256(model.encode("utf-8")).hexdigest()[:8]
    suffixes = ["validation", "val"] if split == "validation" else ["test"]
    for folder in paths:
        for suffix in suffixes:
            for stem in (safe + "_" + digest, safe):
                path = folder / f"{stem}_{suffix}.csv"
                if path.is_file():
                    return path
        # Original random runs can also use 8-hex suffixes from prior exports.
        if split == "validation" and folder != base and folder.is_dir():
            pattern = re.compile(re.escape(safe) + r"_[0-9a-f]{8}(?:_validation)?\.csv", re.I)
            hits = [p for p in folder.glob("*.csv") if pattern.fullmatch(p.name)]
            if hits:
                return exactly_one(hits, f"validation score for {model}. Set VAL_OVERRIDES")
    # Only allow a split-free name in an explicitly configured single-split folder.
    if folders.get(predictor):
        for stem in (safe + "_" + digest, safe):
            path = paths[0] / (stem + ".csv")
            if path.is_file():
                return path
    flag = "VAL_OVERRIDES" if split == "validation" else "TEST_OVERRIDES"
    raise FileNotFoundError(f"No {split} scores for {predictor}/{model} in {paths}. "
                            f"Set {flag} for this model.")


def read_scores(root, split, predictor, model, ids, expected):
    path = prediction_path(root, split, predictor, model)
    scores = read_table(path)
    scores.index = normalized(scores.index)
    requested = normalized(ids)
    require(len(scores) == len(ids) and requested.isin(scores.index).all(),
            f"Sample IDs differ for {path}")
    scores = scores.loc[requested]
    require(np.array_equal(numeric(scores, "correct", "label"), expected),
            f"Correctness mismatch in {path}")
    col = next((name for name in ("confidence", "confidence_raw", "predicted_confidence")
                if name in scores), None)
    require(col is not None, f"Missing raw confidence in {path}")
    return numeric(scores, col, "score")


def raw_data(root, split, predictor, names, frame=None, needed=None, cache=None):
    if frame is None:
        frame = read_table(raw_path(root, split), raw_split=True)
    if needed is None:
        needed = set(range(len(names))) if len(names) > 1 else set()
    # One cache per raw frame and split, shared by all 150 groups.
    if cache is None:
        cache = {}
    y, c, s = [], [], []
    for j, model in enumerate(names):
        key = (split, model)
        if key not in cache:
            cache[key] = (numeric(frame, model + "_correct", "label"),
                          numeric(frame, model + "_cost", "cost"))
        labels, costs = cache[key]
        y.append(labels)
        c.append(costs)
        if j in needed:
            score_key = (split, predictor, model)
            if score_key not in cache:
                cache[score_key] = read_scores(root, split, predictor, model, frame.index, labels)
            s.append(cache[score_key])
        else:
            # Used only if model j is the forced last model in every replay.
            s.append(np.zeros(len(frame)))
    return Data(names, frame.index.to_numpy(), np.column_stack(s),
                np.column_stack(y), np.column_stack(c))


def run_random_groups(root, jobs, members_file, predictors, reference_ids, out):
    """Keep every group and predictor pair as a separate joint cascade."""
    frame = read_table(raw_path(root, "validation"), raw_split=True)
    require(frozenset(normalized(frame.index)) == reference_ids,
            "Random and main validation splits have different sample IDs.")
    tables = {"frame": frame, "cache": {}}
    results = []
    save_json(out / "inputs.json", {
        "stage1_members_file": str(members_file),
        "stage3_random_directory": str(jobs[0].folder.parent),
        "raw_validation_file": str(raw_path(root, "validation")),
        "groups": len(jobs), "predictors": list(predictors),
        "expected_policies": len(jobs) * len(predictors),
        "cross_predictor_selection": False, "include_all_joint_results": True,
        "max_rounds_per_start": MAX_ROUNDS, "extra_starts": EXTRA_STARTS,
    })
    for i, job in enumerate(jobs, 1):
        print(display(f"Random group {i}/{len(jobs)}: {job.label}"), flush=True)
        items = []
        for predictor in predictors:
            item, _ = optimize(job, predictor, tables, out, root, reference_ids)
            items.append(item)
        results.extend(items)
        save_csv(out / job.label / "summary.csv", [r.validation for r in items])
    require(len(results) == 150 * len(predictors),
            "Incomplete random results.")
    save_csv(out / "before_after.csv", [r.validation for r in results])
    return results


def test_replay(root, results, out):
    frame = read_table(raw_path(root, "test"), raw_split=True)
    rows, cache = [], {}
    for item in results:
        is_random = bool(item.job.members)
        needed = set(item.initial.order[:-1]) | set(item.joint.order[:-1])
        d = raw_data(root, "test", item.predictor, item.names, frame, needed, cache)
        row, _, _ = compare(d, item.initial, item.joint, item.directory, "test",
                            SAVE_RANDOM_DETAILS if is_random else SAVE_DETAILS)
        entry = {
            "case": item.job.label, "method": item.job.method, "predictor": item.predictor,
            "model_count": len(item.names), "dataset": DATASET_NAME, **row,
        }
        if is_random:
            entry.update(group_id=item.job.label, group_size=len(item.names))
        rows.append(entry)
    save_csv(out / "test_before_after.csv", rows)
    return rows


# ======================================================================
# 6. Single-model references and complete scatter data
# ======================================================================
def single_model_stats(frame):
    # Use the entire candidate pool in the raw file, including models outside
    # the chosen Stage I combination and outside the 150 random combinations.
    models = [name[:-8] for name in frame.columns
              if name.endswith("_correct") and name[:-8] + "_cost" in frame]
    require(models and len(models) == len(set(models)),
            "Expected unique <model>_correct and <model>_cost column pairs.")
    return [{
        "model": m,
        "accuracy": float(numeric(frame, m + "_correct", "label").mean()),
        "mean_cost": float(numeric(frame, m + "_cost", "cost").mean()),
    } for m in models]


def select_references(frame):
    stats = single_model_stats(frame)
    # The original evaluation code resolves any remaining ties by column order.
    accurate = min(stats, key=lambda r: (-r["accuracy"], r["mean_cost"]))
    cheap = min(stats, key=lambda r: (r["mean_cost"], -r["accuracy"]))
    return [("highest_accuracy", accurate), ("lowest_cost", cheap)]


def prepare_references(root):
    if BASELINE_SELECTION == "plotted_split":
        return None
    train = (path_of(TRAIN_FILE) if TRAIN_FILE else
             root / "dataset" / "cascade" / f"{DATASET_NAME}_train.csv")
    require(train.is_file(), f"Set TRAIN_FILE to the full training CSV. Missing: {train}")
    return select_references(read_table(train, raw_split=True))


def baseline_points(frame, split, references):
    selected_on = "train" if references is not None else split
    selected = references if references is not None else select_references(frame)
    points = []
    for role, stats in selected:
        m = stats["model"]
        # Report metrics on exactly the same split as the cascades.
        points.append({
            "system_type": "single_model", "role": role, "model": m,
            "model_count": 1, "sample_count": len(frame),
            "accuracy": float(numeric(frame, m + "_correct", "label").mean()),
            "mean_cost": float(numeric(frame, m + "_cost", "cost").mean()),
            "reference_selected_on": selected_on,
            "reference_accuracy": stats["accuracy"], "reference_mean_cost": stats["mean_cost"],
        })
    return points


def cascade_point(row, kind):
    return {
        "system_type": kind, "method": row["method"], "case": str(row["case"]),
        "group_id": str(row.get("group_id", "")), "predictor": row["predictor"],
        "model_count": int(row["model_count"]), "sample_count": int(row["sample_count"]),
        "accuracy": float(row["joint_accuracy"]), "mean_cost": float(row["joint_mean_cost"]),
    }


def indexed_rows(rows, random):
    # Old files may also contain a seventh predictor. Only the requested six
    # participate in this figure. Old selection flags are intentionally ignored.
    index = {}
    for r in rows:
        p = r["predictor"]
        if p not in PREDICTORS:
            continue
        require(r.get("dataset", DATASET_NAME) == DATASET_NAME,
                f"Dataset mismatch: expected {DATASET_NAME}, got {r.get('dataset')}.")
        key = str(r["group_id"] if random else r["case"])
        require(key and key not in (".", "..") and "/" not in key and "\\" not in key,
                f"Invalid group or case identifier: {key!r}")
        by_predictor = index.setdefault(key, {})
        require(p not in by_predictor, f"Duplicate entry: {key}/{p}")
        by_predictor[p] = r
    require(index and (not random or len(index) == 150),
            f"Expected 150 random groups and at least one main case. Found {len(index)} cases.")
    for key, records in index.items():
        require(set(records) == set(PREDICTORS),
                f"Missing predictors for {key}: {sorted(set(PREDICTORS) - set(records))}")
    return index


def export_scatter(root, out, split, main_rows, random_rows, references):
    main = indexed_rows(main_rows, False)
    groups = indexed_rows(random_rows, True)
    random_points = [cascade_point(group[p], "random_cascade")
                     for group in groups.values() for p in PREDICTORS]
    frame = read_table(raw_path(root, split), raw_split=True)
    baselines = baseline_points(frame, split, references)
    require(len(random_points) == 900, "Expected exactly 900 random cascade points.")
    for case, case_rows in main.items():
        # In sweep mode, each N gets its own figure with the same 900 controls.
        folder = out if len(main) == 1 else out / case
        main_points = [cascade_point(case_rows[p], "main_cascade") for p in PREDICTORS]
        points = random_points + main_points + baselines
        require(len(main_points) == 6 and len(points) == 908, "Expected 900 + 6 + 2 rows.")
        require(all(r["sample_count"] == len(frame) for r in points),
                f"Mismatched sample counts in {split}. Check the dataset and split paths.")
        target = folder / f"joint_scatter_{split}"
        save_csv(target.with_suffix(".csv"), [
            {"dataset": DATASET_NAME, "split": split, "main_case": case, **row} for row in points
        ])
        invalid = [r for r in points if not (0 <= r["accuracy"] <= 1 and
                   math.isfinite(r["mean_cost"]) and r["mean_cost"] > 0)]
        require(not invalid, f"Log plots require positive finite costs and valid accuracy. "
                f"Found {len(invalid)} invalid points. Check {target}.csv. Examples: {invalid[:2]}")
        draw_scatter(target, split, case, random_points, main_points, baselines)
        print(display(f"Saved {target}.png, .pdf and .csv (900 random, 6 main, 2 single)."))


def replot(root, out, references):
    previous = path_of(PLOT_ONLY_RUN)
    require(previous.is_dir(), f"Missing previous joint output directory: {previous}")
    for split in (("validation", "test") if EVALUATE_TEST else ("validation",)):
        filename = "test_before_after.csv" if split == "test" else "before_after.csv"
        tables = []
        for folder in (previous, previous / "random_150_groups"):
            path = folder / filename
            require(path.is_file(), f"Missing full {split} results: {path}. "
                    "Use the joint run root and a split that was already evaluated.")
            df = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip",
                             dtype={"case": str, "group_id": str}, keep_default_na=False)
            tables.append(df.to_dict("records"))
        export_scatter(root, out, split, tables[0], tables[1], references)


def annotate_scatter(ax, labels):
    """Use the repository offsets when possible. Move only text in dense areas."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.transforms import Bbox

    canvas = ax.figure.canvas
    canvas.draw()
    renderer = canvas.get_renderer()
    scale = renderer.points_to_pixels(1)
    bounds = ax.get_window_extent().extents / scale
    locations = [ax.transData.transform(xy) / scale for xy, _, _ in labels]
    markers = [Bbox.from_bounds(x - 7, y - 7, 14, 14) for x, y in locations]
    occupied = []
    for i, (xy, text, baseline) in enumerate(labels):
        x, y = locations[i]
        size, weight = (8, "bold") if baseline else (7, "normal")
        font = FontProperties(size=size, weight=weight)
        width, height, descent = renderer.get_text_width_height_descent(text, font, False)
        width, height, descent = width / scale, height / scale, descent / scale
        default = (8, -15) if baseline else (5, 5)
        candidates = [default]
        for gap in (9, 19, 31, 46, 62, 82):
            for dx in (gap, -gap - width, -width / 2):
                candidates.extend([(dx, gap), (dx, -gap - height)])
        for dx, dy in candidates:
            box = Bbox.from_bounds(x + dx, y + dy - descent, width, height).padded(2)
            if not (bounds[0] <= box.x0 and box.x1 <= bounds[2] and
                    bounds[1] <= box.y0 and box.y1 <= bounds[3]):
                continue
            if any(box.overlaps(other) for other in occupied):
                continue
            if any(j != i and box.overlaps(other) for j, other in enumerate(markers)):
                continue
            break
        else:
            dx, dy = default
            box = Bbox.from_bounds(x + dx, y + dy - descent, width, height).padded(2)
        occupied.append(box)
        leader = None
        if abs(dy) > 18 or dx > 18 or dx + width < -18:
            leader = dict(arrowstyle="-", color="0.45", lw=0.55, shrinkA=1, shrinkB=7)
        ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points",
                    fontsize=size, fontweight=weight, alpha=1.0 if baseline else 0.85,
                    arrowprops=leader, zorder=10)


def draw_scatter(target, split, case, random_points, main_points, baselines):
    """Match the eight repository evaluation plots, with no title or subtitle."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter, PercentFormatter

    fig = Figure(figsize=FIGURE_SIZE, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    fig.subplots_adjust(right=0.76)
    ax.set_axisbelow(True)
    ax.set_yscale("log", base=10)
    ax.grid(True, which="both", linestyle="--", alpha=0.25)
    ax.set_xlabel("Test Accuracy" if split == "test" else "Validation Accuracy", fontsize=12)
    ax.set_ylabel("Mean Cumulative Cost (log scale)", fontsize=12)

    ax.scatter([r["accuracy"] for r in random_points], [r["mean_cost"] for r in random_points],
               marker="o", s=22, color="grey", alpha=0.28, edgecolors="none",
               zorder=1, label="Random combinations")
    methods = {row["method"] for row in main_points}
    require(methods.issubset(METHOD_MARKERS), f"Unrecognized method in {case}: {methods}")
    point_labels = []
    for row in main_points:
        predictor = row["predictor"]
        xy = (row["accuracy"], row["mean_cost"])
        ax.scatter(*xy, marker=METHOD_MARKERS[row["method"]], s=145,
                   facecolors=PREDICTOR_COLORS[predictor], edgecolors="black",
                   linewidths=0.75, zorder=4)
        point_labels.append((xy, PREDICTOR_SHORT[predictor], False))
    for row in baselines:
        marker, label = BASELINE_STYLES[row["role"]]
        xy = (row["accuracy"], row["mean_cost"])
        ax.scatter(*xy, marker=marker, s=260, color="black", edgecolors="white",
                   linewidths=0.8, zorder=9)
        point_labels.insert(0, (xy, label, True))

    points = random_points + main_points + baselines
    x = [r["accuracy"] for r in points]
    pad = max(0.004, 0.06 * (max(x) - min(x)))
    ax.set_xlim(min(x) - pad, max(x) + pad)
    ticks = MaxNLocator(nbins=6).tick_values(*ax.get_xlim())
    ax.xaxis.set_major_locator(FixedLocator([t for t in ticks if 0 <= t <= 1]))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    costs = [r["mean_cost"] for r in points]
    lower, upper = math.log10(min(costs)), math.log10(max(costs))
    margin = max(0.08, (upper - lower) * 0.07)
    low, high = 10 ** (lower - margin), 10 ** (upper + margin)
    ax.set_ylim(low, high)
    # Provide labeled ticks even when costs span less than one order of magnitude.
    ticks = [factor * 10.0 ** power
             for power in range(math.floor(lower - margin), math.ceil(upper + margin) + 1)
             for factor in (1, 2, 5) if low <= factor * 10.0 ** power <= high]
    if len(ticks) < 4:
        ticks = [t for t in MaxNLocator(nbins=6).tick_values(low, high) if low <= t <= high]
    if len(ticks) > 9:
        ticks = ticks[::math.ceil(len(ticks) / 9)]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.4g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    # Include only the methods and systems actually plotted.
    handles = [  ]
    handles.extend(
        Line2D([0], [0], marker="o", color=color, linestyle="None",
               markersize=8, label=predictor)
        for predictor, color in PREDICTOR_COLORS.items()
    )
    handles.extend(
        Line2D([0], [0], marker=marker, color="black", linestyle="None",
               markersize=9, label=label)
        for marker, label in BASELINE_STYLES.values()
    )
    handles.append(Line2D([0], [0], marker="o", color="grey", alpha=0.55,
                          linestyle="None", markersize=6, label="Random combinations"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    if ANNOTATE_POINTS:
        annotate_scatter(ax, point_labels)
    with rc_context({"pdf.fonttype": 42, "axes.unicode_minus": False}):
        for ext in (".png", ".pdf"):
            fig.savefig(target.with_suffix(ext), dpi=DPI, bbox_inches="tight", pad_inches=0.12)
    fig.clear()


def main():
    require(PREDICTORS and len(set(PREDICTORS)) == len(PREDICTORS),
            "Specify at least one unique predictor.")
    require(type(RUN_RANDOM_GROUPS) is bool, "RUN_RANDOM_GROUPS must be True or False.")
    require(all(type(n) is int for n in (EXTRA_STARTS, MAX_ROUNDS, GATE_PASSES, LOCAL_MOVES)),
            "Search limits must be integers.")
    require(EXTRA_STARTS >= 0 and MAX_ROUNDS >= 1 and GATE_PASSES >= 1 and LOCAL_MOVES >= 1,
            "Invalid search settings.")
    require(2 <= DP_LIMIT <= 16, "DP_LIMIT must be between 2 and 16.")
    require(BASELINE_SELECTION in {"train", "plotted_split"}, "Invalid BASELINE_SELECTION.")
    root = path_of(PROJECT_ROOT)
    plotting = bool(PLOT_ONLY_RUN) or (RUN_RANDOM_GROUPS and PLOT_RANDOM_GROUPS)
    references = None
    if plotting:
        require(len(PREDICTORS) == 6, "The 908-point figure requires exactly six predictors.")
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
        except ImportError as exc:
            raise ImportError("Install matplotlib with python -m pip install matplotlib.") from exc
        references = prepare_references(root)
    parent = (path_of(OUTPUT_ROOT) if OUTPUT_ROOT else
              root / "code" / "joint_optimization" / DATASET_NAME)
    out = parent / datetime.now().strftime("joint_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(display(f"Output directory: {out}"), flush=True)
    if PLOT_ONLY_RUN:
        replot(root, out, references)
        return
    jobs = locate_jobs(root)
    predictors = PREDICTORS
    print(f"Maximum joint rounds per start: {MAX_ROUNDS}. Starts: {1 + EXTRA_STARTS}.")
    print(f"Optimize random groups: {RUN_RANDOM_GROUPS}")
    if RUN_RANDOM_GROUPS:
        groups, members_file = random_jobs(root, jobs)
        preflight_random(groups, predictors)
        print(f"Verified {len(groups)} Stage I groups and "
              f"{len(groups) * len(predictors)} Stage III warm starts.", flush=True)
    results = []
    reference_ids = None
    for job in jobs:
        tables = {}
        for predictor in predictors:
            result, reference_ids = optimize(job, predictor, tables, out, root, reference_ids)
            results.append(result)
        save_csv(out / "before_after.csv", [r.validation for r in results])
    if RUN_RANDOM_GROUPS:
        random_out = out / "random_150_groups"
        controls = run_random_groups(root, groups, members_file, predictors, reference_ids, random_out)
        if plotting:
            export_scatter(root, out, "validation", [r.validation for r in results],
                           [r.validation for r in controls], references)
    if EVALUATE_TEST:
        print("Validation searches complete. Replaying every frozen policy on test data.")
        main_test = test_replay(root, results, out)
        if RUN_RANDOM_GROUPS:
            random_test = test_replay(root, controls, random_out)
            if plotting:
                export_scatter(root, out, "test", main_test, random_test, references)
    print(display(f"Done. All results saved in {out}"))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(display(f"{type(exc).__name__}: {exc}")) from None
