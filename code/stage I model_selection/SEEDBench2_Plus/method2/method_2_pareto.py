"""Method 2: Pareto-based model screening and minimum-cost redundancy removal.

Dependencies: pip install pandas numpy matplotlib scipy openpyxl
Run: python method_2_pareto.py
Run: python method_2_pareto.py --input "your_input_file.csv" --output "output_directory"

Only the specified input file is used. No data cache is created. For Excel input, only the configured worksheet is read.
Strict dominance: accuracy_A > accuracy_B and cost_A < cost_B.
Coverage: a sample is covered when at least one model has correct == 1. Fractional scores are retained for mean accuracy,
but only a score of 1 counts as fully correct. Missing or invalid scores/costs raise errors and are never treated as zero.

Stage 2:
A mixed-integer linear program (MILP) finds the minimum-cost subset among Pareto-retained models;
every sample covered by the original Pareto candidate set must remain covered by at least one selected model.
Therefore, the sample-level coverage sets before and after optimization are identical, not merely equal in aggregate coverage rate.
"""
from pathlib import Path
import argparse
import colorsys
import json
import math

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix, vstack

# ================== EDIT CONFIGURATION HERE ==================
INPUT_FILE = Path(r"MM-LargeCascadeBench\dataset\cascade\SEEDBench2_Plus_train.csv")
SHEET_NAME = "Sheet1"
OUTPUT_DIR = Path(r"MM-LargeCascadeBench\code\stage I model_selection\SEEDBench2_Plus\method2")

# MILP solver settings
MIP_TIME_LIMIT = 600
MIP_REL_GAP = 0.0  # 0.0 requests a proof of global optimality
# =================================================

# Fixed model styles are initialized at the end of this file from the previous model color mapping.
MODEL_STYLE = {}


def numeric_column(series, name):
    def convert(value):
        if isinstance(value, str):
            value = value.strip()
            if value.lower() == "true":
                return 1.0
            if value.lower() == "false":
                return 0.0
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")

    result = series.map(convert).to_numpy(dtype=float)
    bad = ~np.isfinite(result)
    if bad.any():
        rows = (np.flatnonzero(bad)[:10] + 2).tolist()
        raise ValueError(f"{name} contains missing or invalid values. Example source row numbers: {rows}")
    return result


def get_style(model):
    if model in MODEL_STYLE:
        return MODEL_STYLE[model]
    # New models receive deterministic colors based on their names; existing model colors remain unchanged.
    import hashlib
    hue = int(hashlib.sha256(model.encode()).hexdigest()[:8], 16) / 2**32
    color = matplotlib.colors.to_hex(colorsys.hsv_to_rgb(hue, 0.75, 0.8))
    return {"color_hex": color, "marker": "o"}


def plot_models(stats, selected, output, scale, selection_label):
    subset = stats.loc[selected].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(16, 8.5))
    fig.subplots_adjust(left=.07, right=.52, bottom=.13, top=.88)
    handles = []

    for _, row in subset.iterrows():
        style = get_style(row["model"])
        ax.scatter(
            row["mean_accuracy"], row["mean_cost"], s=75,
            c=style["color_hex"], marker=style["marker"],
            edgecolors="white", linewidth=.65, zorder=3
        )
        handles.append(
            Line2D(
                [], [], marker=style["marker"],
                color=style["color_hex"], linestyle="",
                markersize=7, label=row["model"]
            )
        )

    ax.set_title(
        f"{output['dataset']} | Training set",
        loc="left", fontsize=17, fontweight="bold", pad=20
    )
    ax.set_xlabel("Mean accuracy", labelpad=12)
    ax.set_ylabel(
        "Mean cost" + (" (log scale)" if scale == "log" else ""),
        labelpad=10
    )
    ax.set_xlim(0, 1.025)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_yscale(scale)

    maximum = stats["mean_cost"].max()
    if scale == "linear":
        ax.set_ylim(0, maximum * 1.08 if maximum > 0 else 1)
        ax.ticklabel_format(
            axis="y", style="sci", scilimits=(-3, 3), useMathText=True
        )
    else:
        ax.set_ylim(stats["mean_cost"].min() / 1.5, maximum * 1.5)

    ax.grid(True, alpha=.18, zorder=0)
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(.55, .5),
        frameon=False,
        ncol=2 if len(subset) > 22 else 1,
        fontsize=8.8 if len(subset) > 22 else 10,
        title="Model | fixed colors across figures"
    )
    fig.text(
        .07, .035,
        f"{output['n']:,} questions | {len(subset)} models | {selection_label}",
        fontsize=10, color="#555555"
    )

    name = output["name"] + ("_log" if scale == "log" else "")
    for extension in ("png", "svg"):
        fig.savefig(
            output["dir"] / f"{name}.{extension}",
            dpi=220, facecolor="white"
        )
    plt.close(fig)


def optimize_min_cost_subset(score_matrix, pareto_indices, average_costs):
    """
    Find the minimum-cost subset among the Pareto candidate models.

    Constraints:
      Every sample covered by the Pareto candidate set must remain covered by at least one selected model.

    Objective:
      Minimize the sum of selected models average per-sample costs.

    Coverage definition:
      correct == 1. Partial scores do not count as fully correct.
    """
    pareto_scores = score_matrix[:, pareto_indices]
    pareto_costs = average_costs[pareto_indices]
    n_questions, n_pareto = pareto_scores.shape

    if n_pareto == 0:
        raise ValueError("No Pareto candidate models remain; second-stage optimization cannot proceed.")

    # Implementation detail.
    baseline_covered = (pareto_scores == 1.0).any(axis=1)
    covered_rows = np.flatnonzero(baseline_covered)

    # Implementation detail.
    # A_cover @ x >= 1
    if len(covered_rows) > 0:
        A_cover = csr_matrix(
            (pareto_scores[covered_rows] == 1.0).astype(np.float64)
        )
        lb_cover = np.ones(len(covered_rows), dtype=float)
        ub_cover = np.full(len(covered_rows), np.inf, dtype=float)
    else:
        A_cover = csr_matrix((0, n_pareto), dtype=float)
        lb_cover = np.array([], dtype=float)
        ub_cover = np.array([], dtype=float)

    # Implementation detail.
    A_count = csr_matrix(np.ones((1, n_pareto), dtype=float))
    A = vstack([A_cover, A_count], format="csr")

    lb = np.concatenate([lb_cover, [1.0]])
    ub = np.concatenate([ub_cover, [float(n_pareto)]])

    # Implementation detail.
    max_cost = float(np.max(pareto_costs))
    if max_cost > 0:
        objective = pareto_costs / max_cost
    else:
        objective = pareto_costs.copy()

    result = milp(
        c=objective,
        integrality=np.ones(n_pareto, dtype=int),
        bounds=Bounds(
            np.zeros(n_pareto, dtype=float),
            np.ones(n_pareto, dtype=float)
        ),
        constraints=LinearConstraint(A, lb, ub),
        options={
            "time_limit": MIP_TIME_LIMIT,
            "mip_rel_gap": MIP_REL_GAP
        }
    )

    if result.x is None:
        raise RuntimeError(
            "The second-stage optimization found no feasible solution. Solver message: " + str(result.message)
        )

    # Implementation detail.
    local_selected = np.flatnonzero(result.x > 0.5)
    final_indices = pareto_indices[local_selected]

    final_covered = (score_matrix[:, final_indices] == 1.0).any(axis=1)

    # Implementation detail.
    if not np.array_equal(final_covered, baseline_covered):
        raise RuntimeError(
            "The optimized subset failed to preserve the Pareto candidate set sample-level coverage. Results will not be saved."
        )

    return {
        "baseline_covered": baseline_covered,
        "final_covered": final_covered,
        "final_indices": final_indices,
        "result": result,
        "baseline_cost": float(pareto_costs.sum()),
        "final_cost": float(average_costs[final_indices].sum()),
    }


def analyze(input_file, sheet_name, output_dir):
    input_file = Path(input_file).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()

    if not input_file.is_file():
        raise FileNotFoundError(
            f"Input file not found. Please update INPUT_FILE: {input_file}"
        )

    print(f"Reading input file: {input_file}", flush=True)

    suffix = input_file.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(
            input_file,
            encoding="utf-8-sig",
            low_memory=False
        )
    elif suffix in {".xlsx", ".xlsm"}:
        df = pd.read_excel(
            input_file,
            sheet_name=sheet_name,
            engine="openpyxl"
        )
    elif suffix == ".xls":
        df = pd.read_excel(
            input_file,
            sheet_name=sheet_name
        )
    else:
        raise ValueError(
            f"Unsupported input format '{suffix}'. "
            "Use .csv, .xlsx, .xlsm, or .xls."
        )

    if df.empty:
        raise ValueError("The selected worksheet contains no samples.")

    models = sorted(
        str(c)[:-8] for c in df.columns if str(c).endswith("_correct")
    )
    if not models:
        raise ValueError("No columns ending in '_correct' were found.")

    scores, records = [], []
    costs = []

    for model in models:
        cost_name = model + "_cost"
        if cost_name not in df:
            raise ValueError(f"Missing corresponding cost column: {cost_name}")

        a = numeric_column(
            df[model + "_correct"], model + "_correct"
        )
        c = numeric_column(df[cost_name], cost_name)

        if ((a < 0) | (a > 1)).any() or (c < 0).any():
            raise ValueError(
                f"{model}: correct values must be in [0, 1] and cost values must be non-negative."
            )

        scores.append(a)
        costs.append(c)

        records.append({
            "model": model,
            "mean_accuracy": math.fsum(a) / len(df),
            "mean_cost": math.fsum(c) / len(df),
            "sample_count": len(df),
            "fully_correct_count": int((a == 1).sum()),
            "partially_correct_count": int(((a > 0) & (a < 1)).sum()),
        })

    stats = pd.DataFrame(records)
    accuracy = stats["mean_accuracy"].to_numpy(dtype=float)
    average_cost = stats["mean_cost"].to_numpy(dtype=float)

    # =================================================
    # Implementation detail.
    # Implementation detail.
    # =================================================

    dominance = (
        (accuracy[:, None] > accuracy[None, :])
        & (average_cost[:, None] < average_cost[None, :])
    )
    retained = ~dominance.any(axis=0)
    pareto_indices = np.flatnonzero(retained)

    stats["pareto_status"] = np.where(retained, "retained", "removed")
    stats["dominating_models"] = [
        "; ".join(
            models[i] for i in np.flatnonzero(dominance[:, j])
        )
        for j in range(len(models))
    ]

    score_matrix = np.column_stack(scores)

    # Implementation detail.
    all_covered = (score_matrix == 1.0).any(axis=1)
    pareto_covered = (score_matrix[:, retained] == 1.0).any(axis=1)

    # =================================================
    # Implementation detail.
    # =================================================

    print(
        "\nStarting Stage 2: preserve the Pareto set's sample-level coverage and"
        "minimize the total cost of the selected model set..."
    )

    optimization = optimize_min_cost_subset(
        score_matrix=score_matrix,
        pareto_indices=pareto_indices,
        average_costs=average_cost
    )

    final_indices = optimization["final_indices"]
    final_names = [models[i] for i in final_indices]
    pareto_names = [models[i] for i in pareto_indices]
    final_covered = optimization["final_covered"]

    final_index_set = set(final_indices.tolist())

    stats["second_stage_status"] = [
        "not_in_pareto_set" if not retained[i]
        else ("final_selected" if i in final_index_set else "removed_as_redundant")
        for i in range(len(models))
    ]

    pareto_df = stats.loc[retained].copy()
    pareto_df = pareto_df.sort_values(
        "mean_cost"
    ).reset_index(drop=True)

    final_df = stats.iloc[final_indices].copy()
    final_df = final_df.sort_values(
        "mean_cost"
    ).reset_index(drop=True)

    removed_redundant_df = stats[
        stats["second_stage_status"] == "removed_as_redundant"
    ].copy()
    removed_redundant_df = removed_redundant_df.sort_values(
        "mean_cost"
    ).reset_index(drop=True)

    # =================================================
    # Implementation detail.
    # =================================================

    all_cost = float(average_cost.sum())
    pareto_cost = float(average_cost[retained].sum())
    final_cost = float(average_cost[final_indices].sum())

    summary = pd.DataFrame([
        {
            "model_group": "all_models",
            "model_count": len(models),
            "sample_count": len(df),
            "covered_count": int(all_covered.sum()),
            "uncovered_count": int((~all_covered).sum()),
            "joint_answer_coverage": float(all_covered.mean()),
            "sum_of_mean_costs": all_cost,
        },
        {
            "model_group": "after_pareto_screening",
            "model_count": len(pareto_names),
            "sample_count": len(df),
            "covered_count": int(pareto_covered.sum()),
            "uncovered_count": int((~pareto_covered).sum()),
            "joint_answer_coverage": float(pareto_covered.mean()),
            "sum_of_mean_costs": pareto_cost,
        },
        {
            "model_group": "after_minimum_cost_optimization",
            "model_count": len(final_names),
            "sample_count": len(df),
            "covered_count": int(final_covered.sum()),
            "uncovered_count": int((~final_covered).sum()),
            "joint_answer_coverage": float(final_covered.mean()),
            "sum_of_mean_costs": final_cost,
        },
    ])

    cost_saving = pareto_cost - final_cost
    saving_rate = (
        cost_saving / pareto_cost if pareto_cost > 0 else 0.0
    )

    optimization_summary = pd.DataFrame([
        {"metric": "pareto_candidate_model_count", "value": len(pareto_names)},
        {"metric": "final_model_count", "value": len(final_names)},
        {"metric": "redundant_models_removed",
         "value": len(pareto_names) - len(final_names)},
        {"metric": "pareto_set_covered_count",
         "value": int(pareto_covered.sum())},
        {"metric": "final_set_covered_count",
         "value": int(final_covered.sum())},
        {"metric": "pareto_set_coverage",
         "value": float(pareto_covered.mean())},
        {"metric": "final_set_coverage",
         "value": float(final_covered.mean())},
        {"metric": "pareto_set_total_mean_cost",
         "value": pareto_cost},
        {"metric": "final_set_total_mean_cost",
         "value": final_cost},
        {"metric": "cost_savings", "value": cost_saving},
        {"metric": "cost_savings_rate", "value": saving_rate},
        {"metric": "MILP solver status",
         "value": str(optimization["result"].message)},
        {"metric": "Proven optimal",
         "value": bool(optimization["result"].success)},
        {"metric": "MIP Gap",
         "value": getattr(optimization["result"], "mip_gap", np.nan)},
    ])

    # =================================================
    # sample_level_coverage
    # =================================================

    ids = (
        df["dataset_idx"]
        if "dataset_idx" in df
        else pd.Series(range(1, len(df) + 1))
    )

    detail = pd.DataFrame({
        "sample_id": ids,
        "covered_by_any_model": all_covered.astype(int),
        "covered_by_pareto_set": pareto_covered.astype(int),
        "covered_by_final_set": final_covered.astype(int),
        "pareto_models_correct_count":
            (score_matrix[:, retained] == 1.0).sum(axis=1),
        "final_models_correct_count":
            (score_matrix[:, final_indices] == 1.0).sum(axis=1),
    })

    # Implementation detail.
    if not np.array_equal(pareto_covered, final_covered):
        raise RuntimeError(
            "Sample-level coverage differs before and after second-stage optimization."
        )

    # =================================================
    # Implementation detail.
    # =================================================

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_tables = [
        ("all_model_statistics", stats),
        ("pareto_selected_models", pareto_df),
        ("final_selected_models", final_df),
        ("removed_redundant_models", removed_redundant_df),
        ("coverage_summary", summary),
        ("minimum_cost_optimization_summary", optimization_summary),
        ("sample_level_coverage", detail),
    ]

    for filename, table in csv_tables:
        table.to_csv(
            output_dir / f"{filename}.csv",
            index=False,
            encoding="utf-8-sig"
        )

    # Implementation detail.
    (output_dir / "selected_models.json").write_text(
        json.dumps(final_names, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    (output_dir / "selected_models.txt").write_text(
        "\n".join(final_names),
        encoding="utf-8"
    )
    (output_dir / "pareto_models.json").write_text(
        json.dumps(pareto_names, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    # The workbook export has been replaced by the CSV tables above.

    # =================================================
    # Implementation detail.
    # =================================================

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False
    })

    plot_configs = [
        (
            "all_models",
            np.ones(len(models), dtype=bool),
            "All candidate models"
        ),
        (
            "nondominated_models",
            retained,
            "Strict two-metric screening"
        ),
        (
            "minimum_cost_subset",
            np.isin(np.arange(len(models)), final_indices),
            "Minimum-cost subset preserving Pareto coverage"
        ),
    ]

    for name, mask, label in plot_configs:
        config = {
            "dataset": input_file.stem,
            "n": len(df),
            "name": name,
            "dir": output_dir
        }
        plot_models(stats, mask, config, "linear", label)

        if (average_cost > 0).all():
            plot_models(stats, mask, config, "log", label)
        else:
            print(
                "At least one model has zero mean cost. Log-scale plots are skipped; linear plots are retained."
            )

    pd.DataFrame([
        {"model": m, **get_style(m)} for m in models
    ]).to_csv(
        output_dir / "model_colors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # =================================================
    # Implementation detail.
    # =================================================

    print("\n" + "=" * 65)
    print("Stage 1: Strict Two-Metric Pareto Screening")
    print("=" * 65)
    print(f"Original model count: {len(models)}")
    print(f"Pareto candidate model count: {len(pareto_names)}")
    print("Pareto candidate models:")
    for i, model in enumerate(pareto_names, 1):
        print(f"{i}. {model}")

    print("\n" + "=" * 65)
    print("Stage 2: Minimum-Cost Optimization with Preserved Coverage")
    print("=" * 65)
    print(f"Pareto candidate model count: {len(pareto_names)}")
    print(f"Final selected model count: {len(final_names)}")
    print(
        f"Redundant models removed: {len(pareto_names) - len(final_names)}"
    )

    print("\nFinal selected models:")
    for i, model in enumerate(final_names, 1):
        row = stats.loc[stats["model"] == model].iloc[0]
        print(
            f"{i}. {model} | "
            f"Accuracy={row['mean_accuracy']:.4%} | "
            f"Average cost={row['mean_cost']:.10g}"
        )

    print("\nCoverage preservation:")
    print(
        f"After Pareto screening:{int(pareto_covered.sum())}/{len(df)} "
        f"= {pareto_covered.mean():.6%}"
    )
    print(
        f"After second-stage optimization:  {int(final_covered.sum())}/{len(df)} "
        f"= {final_covered.mean():.6%}"
    )

    print("\nCost comparison:")
    print(f"Pareto candidate set cost:{pareto_cost:.12g}")
    print(f"Final model set cost: {final_cost:.12g}")
    print(f"Cost savings:        {cost_saving:.12g}")
    print(f"Cost savings rate: {saving_rate:.4%}")

    print("\nMILP solver status:", optimization["result"].message)
    print(
        "Proven optimal:",
        optimization["result"].success
    )
    print(
        "MIP Gap:",
        getattr(optimization["result"], "mip_gap", np.nan)
    )

    if not optimization["result"].success:
        print(
            "Warning: The solver returned a feasible solution but did not prove global minimum cost."
            "Increase MIP_TIME_LIMIT and run again."
        )

    print(f"Output directory:{output_dir}")
    print(
        "Note: Joint coverage is an upper bound assuming perfect selection among existing model answers;"
        "it is not the same as actual cascade accuracy."
    )

    return stats, summary, final_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_FILE)
    parser.add_argument("--sheet", default=SHEET_NAME)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    analyze(args.input, args.sheet, args.output)


MODEL_STYLE = {
    "GLM-4.1V-9B-Thinking": {
        "color_hex": "#b82e2e",
        "marker": "o"
    },
    "GeminiFlash2-5": {
        "color_hex": "#1753e6",
        "marker": "s"
    },
    "GeminiPro2-5": {
        "color_hex": "#6f943b",
        "marker": "^"
    },
    "Gemma3-4B": {
        "color_hex": "#b82ea6",
        "marker": "D"
    },
    "Gemma4-12B-it": {
        "color_hex": "#17e6c3",
        "marker": "o"
    },
    "InternVL3-14B-Instruct": {
        "color_hex": "#946b3b",
        "marker": "s"
    },
    "InternVL3-2B-Instruct": {
        "color_hex": "#502eb8",
        "marker": "^"
    },
    "InternVL3-78B": {
        "color_hex": "#20e617",
        "marker": "D"
    },
    "InternVL3-8B-Instruct": {
        "color_hex": "#943b59",
        "marker": "o"
    },
    "InternVL3_5-14B-Instruct": {
        "color_hex": "#2e84b8",
        "marker": "s"
    },
    "InternVL3_5-2B-Instruct": {
        "color_hex": "#d5e617",
        "marker": "^"
    },
    "InternVL3_5-30B-A3B": {
        "color_hex": "#813b94",
        "marker": "D"
    },
    "InternVL3_5-4B-Instruct": {
        "color_hex": "#2eb873",
        "marker": "o"
    },
    "InternVL3_5-8B-Instruct": {
        "color_hex": "#e64217",
        "marker": "s"
    },
    "InternVL3_5-GPT-OSS-20B-A4B-Preview": {
        "color_hex": "#3b4394",
        "marker": "^"
    },
    "Keye-VL-2.0-30B-A3B": {
        "color_hex": "#62b82e",
        "marker": "D"
    },
    "MiMo-VL-7B-RL": {
        "color_hex": "#e617a1",
        "marker": "o"
    },
    "MiniCPM-V-4.6": {
        "color_hex": "#3b9094",
        "marker": "s"
    },
    "Ovis2-16B": {
        "color_hex": "#b8952e",
        "marker": "^"
    },
    "Ovis2-1B": {
        "color_hex": "#7517e6",
        "marker": "D"
    },
    "Ovis2-2B": {
        "color_hex": "#3b944a",
        "marker": "o"
    },
    "Ovis2-34B": {
        "color_hex": "#b82e3f",
        "marker": "s"
    },
    "Ovis2-4B": {
        "color_hex": "#176ee6",
        "marker": "^"
    },
    "Ovis2-8B": {
        "color_hex": "#7a943b",
        "marker": "D"
    },
    "Ovis2.5-2B": {
        "color_hex": "#b72eb8",
        "marker": "o"
    },
    "Ovis2.5-9B": {
        "color_hex": "#17e6a9",
        "marker": "s"
    },
    "Ovis2.6-30B-A3B": {
        "color_hex": "#94603b",
        "marker": "^"
    },
    "Qwen2.5-VL-32B-Instruct": {
        "color_hex": "#3f2eb8",
        "marker": "D"
    },
    "Qwen2.5-VL-3B-Instruct": {
        "color_hex": "#3ae617",
        "marker": "o"
    },
    "Qwen2.5-VL-72B-Instruct": {
        "color_hex": "#943b64",
        "marker": "s"
    },
    "Qwen2.5-VL-7B-Instruct": {
        "color_hex": "#2e96b8",
        "marker": "^"
    },
    "Qwen3-VL-2B-Instruct": {
        "color_hex": "#e6dc17",
        "marker": "D"
    },
    "Qwen3-VL-30B-A3B-Instruct": {
        "color_hex": "#763b94",
        "marker": "o"
    },
    "Qwen3-VL-32B-Instruct": {
        "color_hex": "#2eb861",
        "marker": "s"
    },
    "Qwen3-VL-4B-Instruct": {
        "color_hex": "#e62717",
        "marker": "^"
    },
    "Qwen3-VL-8B-Instruct": {
        "color_hex": "#3b4e94",
        "marker": "D"
    },
    "Qwen3.5-27B": {
        "color_hex": "#73b82e",
        "marker": "o"
    },
    "Qwen3.5-9B": {
        "color_hex": "#e617bb",
        "marker": "s"
    },
    "Qwen3.6-27B": {
        "color_hex": "#3b948c",
        "marker": "^"
    },
    "Qwen3.6-35B-A3B": {
        "color_hex": "#b8832e",
        "marker": "D"
    },
    "claude-opus-4-7": {
        "color_hex": "#5b17e6",
        "marker": "o"
    },
    "gpt-5-2025-08-07": {
        "color_hex": "#3b943e",
        "marker": "s"
    },
    "gpt-5.5-0424-global": {
        "color_hex": "#b82e51",
        "marker": "^"
    },
    "qwen3.8-max-preview": {
        "color_hex": "#1788e6",
        "marker": "D"
    }
}


if __name__ == "__main__":
    main()
