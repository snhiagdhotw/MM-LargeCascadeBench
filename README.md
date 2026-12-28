# MM-LargeCascadeBench

*A Benchmark and Experimental Framework for Large-Scale Multimodal Model Cascades*

**MM-LargeCascadeBench** evaluates how the order of vision-language models and the decision to stop affect answer accuracy and output cost. It replays recorded answers from **44 candidate models** on **15,213 questions across eight benchmarks**. After each call, the cascade uses predicted confidence to decide whether to return the answer or try another model.

[Quick start](#quick-start) · [Experimental data](https://huggingface.co/datasets/snhiagdhotw/MM-LargeCascadeBench-Data) · [Four-stage framework](#6-experimental-framework) · [Run Stage IV](#72-run-stage-iv) · [License](LICENSE)

**Release scope.** [GitHub revision `97aac98`](https://github.com/snhiagdhotw/MM-LargeCascadeBench/tree/97aac98575b86f021e472e0c59f34aaa8f4f09a5) contains the code for Stages I–III and evaluation. The four-stage workflow adds joint optimization of model order and confidence thresholds. Stage IV requires the separate `joint_stage2_stage3.py` script. The quick start works with the published files alone.

## Quick start

Replay the archived **BLINK_val · Method 2 · LightGBM** cascade on the validation split. This example uses eight models and requires only pandas and two files. You can run it on a CPU without training predictors or calling model APIs.

1. Install pandas with `python -m pip install pandas`.
2. Download [method2_validation_data.csv](https://huggingface.co/datasets/snhiagdhotw/MM-LargeCascadeBench-Data/blob/main/code/stage%20III%20preparation/BLINK_val/validation_xxxxx/method2/method2_validation_data.csv) and [policy.json](https://huggingface.co/datasets/snhiagdhotw/MM-LargeCascadeBench-Data/blob/main/code/stage%20III%20threshold_optimization/BLINK_val/threshold_results_xxxxx/method2/lightgbm/policy.json) from Hugging Face.
3. Run the following Python code in the directory containing both files.

```python
import json
from pathlib import Path

import pandas as pd

policy = json.loads(Path("policy.json").read_text(encoding="utf-8-sig"))
data = pd.read_csv("method2_validation_data.csv")
active = pd.Series(True, index=data.index)
correct = 0
total_cost = 0.0

for k, (model, threshold) in enumerate(
    zip(policy["model_order"], policy["thresholds"]), start=1
):
    prefix = f"A{k}__{model}__"
    total_cost += data.loc[active, prefix + "cost"].sum()
    if threshold is None:
        stop = active.copy()
    else:
        scores = data[prefix + policy["predictor"] + "_confidence"]
        stop = active & (scores >= threshold)
    correct += int(data.loc[stop, prefix + "correct"].sum())
    active &= ~stop

assert not active.any()
assert correct == policy["correct_count"]
print(f"{correct}/{len(data)} correct ({correct / len(data):.2%})")
print(f"Mean output cost: {total_cost / len(data):.9f} USD")
```

**Expected output for the archived Stage III validation policy**

```text
311/380 correct (81.84%)
Mean output cost: 0.000221011 USD
```

The loop adds the cost of every call before checking the threshold. Only the returned answer contributes to accuracy. The last model has a `null` threshold and answers every question that reaches it.

## 1. Key Features

- **Four model-selection methods** use training-set coverage and cost to form candidate cascades.
- **Six confidence predictors** estimate answer correctness from multimodal features and model output.
- **Four optimization stages** select a group, find an initial order, fit stopping thresholds, and jointly refine the order and thresholds.
- **150 random groups** provide controls, with 30 groups at each size from 8 through 12 models.
- **Offline evaluation** compares accuracy, output cost, and model calls against single-model baselines and an oracle reference.

## 2. Repository Structure

The links below open the implementation or the corresponding stage documentation.

| Directory | Purpose |
|---|---|
| [`code/data_processing/`](code/data_processing/README_data_processing.md) | Separate benchmark records and apply the published split IDs |
| [`code/stage I model_selection/`](code/stage%20I%20model_selection/README_stageI_method.md) | Select models and construct random groups |
| [`code/stage II ordering_optimization/`](code/stage%20II%20ordering_optimization/README_stageII_code_explanation.md) | Optimize the initial order and export [permutation records](code/stage%20II%20ordering_optimization/README_stageII_file_explanation.md) |
| [`code/confidence_predictors/`](code/confidence_predictors/) | Train predictors and generate validation and test scores |
| [`code/stage III preparation/`](code/stage%20III%20preparation/README_stageIII_preparation.md) | Align scores, correctness labels, and costs by question and model |
| [`code/stage III threshold_optimization/`](code/stage%20III%20threshold_optimization/README_stageIII_threshold_optimization.md) | Fit thresholds for the initial order and save policies |
| [`code/stage IV joint_optimization/`](#72-run-stage-iv) | Local directory for the separate joint optimization script |
| [`code/evaluation/`](code/evaluation/README_evaluation.md) | Evaluate fixed-order cascades, compare routers, and run multi-dataset experiments |
| [`code/experiment cascade_system_with_different_quantity/`](code/experiment%20cascade_system_with_different_quantity/) | Analyze how coverage varies with the number of models |
| [`dataset/splits/`](dataset/splits/) | Look up training, validation, and test IDs for all eight datasets |

Stage IV writes results to `code/joint_optimization/<dataset>/joint_<timestamp>/` by default.

## 3. Experimental Data Repository

[MM-LargeCascadeBench-Data on Hugging Face](https://huggingface.co/datasets/snhiagdhotw/MM-LargeCascadeBench-Data) hosts the experiment files separately from this code repository. Download only the inputs needed for the experiment you want to reproduce.

| Goal | Files to use |
|---|---|
| Review archived results | [BLINK_val validation summary](https://huggingface.co/datasets/snhiagdhotw/MM-LargeCascadeBench-Data/blob/main/code/stage%20III%20threshold_optimization/BLINK_val/threshold_results_xxxxx/summary_all_methods.csv) and [test summary](https://huggingface.co/datasets/snhiagdhotw/MM-LargeCascadeBench-Data/blob/main/code/evaluation/BLINK_val/test_evaluation_xxxxx/test_summary.csv) |
| Run Stage IV on one group | The matching Stage III validation table and a saved policy for each predictor. See [Section 7.2](#72-run-stage-iv). |
| Reuse predictor outputs | Extract `confidence.zip` from the [confidence directory](https://huggingface.co/datasets/snhiagdhotw/MM-LargeCascadeBench-Data/tree/main/dataset/confidence) and configure the prediction paths |
| Rebuild the pipeline | Obtain MMR-Bench V2 and the required benchmark resources, then use the split files in this repository |

The [archived Hugging Face revision](https://huggingface.co/datasets/snhiagdhotw/MM-LargeCascadeBench-Data/commit/8ed904206b644bb8f53354509c4b3a19909ed2ee) contains Stage III policies and their evaluations. Generate the Stage IV comparison tables locally. The source, image, and processed cascade directories are locations for your own inputs and generated files.

## 4. Datasets and Data Sources

### 4.1 MMR-Bench

The benchmark uses recorded model answers, correctness labels, and output costs from [MMR-Bench V2](https://huggingface.co/datasets/gh0stHunter/MMR-Bench-V2). For a full rerun, place the original table at `dataset/source/MMR-Bench.csv`. If you regenerate features, obtain the corresponding benchmark files from the sources below and prepare the TSV inputs under `dataset/pictures/`.

### 4.2 Multimodal Evaluation Datasets

Each dataset name links to the corresponding split file. Counts are the numbers of nonempty IDs in its three columns.

| Dataset | Train | Validation | Test | Total | Task and source |
|---|---:|---:|---:|---:|---|
| [MathVision](dataset/splits/MathVision_id.csv) | 1,824 | 608 | 608 | 3,040 | Visual mathematical reasoning · [MathVision](https://huggingface.co/datasets/MathLLMs/MathVision) |
| [SEEDBench2_Plus](dataset/splits/SEEDBench2_plus_id.csv) | 1,366 | 455 | 456 | 2,277 | General multimodal understanding · [SEED-Bench-2-Plus](https://huggingface.co/datasets/AILab-CVC/SEED-Bench-2-plus) |
| [BLINK_val](dataset/splits/BLINK_val_id.csv) | 1,140 | 380 | 381 | 1,901 | Visual perception and understanding · [BLINK](https://huggingface.co/datasets/BLINK-Benchmark/BLINK) |
| [WeMath](dataset/splits/WeMath_id.csv) | 1,044 | 348 | 348 | 1,740 | Multimodal mathematical reasoning · [WeMath](https://huggingface.co/datasets/We-Math/We-Math) |
| [MMStar](dataset/splits/MMStar_id.csv) | 900 | 300 | 300 | 1,500 | General multimodal evaluation · [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar) |
| [OCRBench](dataset/splits/OCRBench_id.csv) | 600 | 200 | 200 | 1,000 | Optical character recognition · [OCRBench](https://huggingface.co/datasets/echo840/OCRBench) |
| [SimpleVQA](dataset/splits/SimpleVQA_id.csv) | 1,215 | 405 | 405 | 2,025 | Visual question answering · [SimpleVQA](https://huggingface.co/datasets/m-a-p/SimpleVQA) |
| [MMMU_Pro_10c](dataset/splits/MMMU_Pro_10c_id.csv) | 1,038 | 346 | 346 | 1,730 | Multidisciplinary reasoning · [MMMU-Pro](https://huggingface.co/datasets/MMMU/MMMU_Pro) |
| **Total** | **9,127** | **3,042** | **3,044** | **15,213** | |

`MMMU_Pro_10c` is the 10-choice configuration. The split filename for `SEEDBench2_Plus` uses a lowercase `p` in `SEEDBench2_plus_id.csv`. For `BLINK_val`, the processed validation file is named `BLINK_val_val.csv`.

### 4.3 Dataset Splits

The target split is **60% training, 20% validation, and 20% test**. Use the published IDs and match rows by `dataset_idx`. Rounding accounts for the small differences in split sizes.

| Split | Role |
|---|---|
| Training | Select groups, find initial orders, train predictors, and choose single-model baselines |
| Validation | Fit thresholds, refine orders, and make any comparison-specific choice among predictors |
| Test | Evaluate the frozen policies and baselines |

## 5. Installation and Requirements

### 5.1 Full environment

The project targets Python 3.13. Clone the repository and install the [dependencies](requirements.txt) in a virtual environment.

```bash
git clone https://github.com/snhiagdhotw/MM-LargeCascadeBench.git
cd MM-LargeCascadeBench
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Install the full dependency list in the active environment.

```bash
python -m pip install -r requirements.txt
```

Feature extraction and predictor training may use a GPU. For the Stage IV validation example alone, Python 3.10 or later with NumPy and pandas is sufficient. Scatter plots also require Matplotlib.

### 5.2 Local paths

Several scripts use Windows-style paths beginning with `MM-LargeCascadeBench`. Before running them, configure the input and output paths for your checkout. Absolute paths avoid duplicating the repository name when you launch a script from the repository root. On Linux, use forward slashes or `pathlib.Path` components.

## 6. Experimental Framework

### 6.1 Stage I: Model Selection

A group **covers** a question if at least one member answers it correctly. Oracle coverage measures the fraction of questions covered. A cascade using predicted confidence can still accept an incorrect answer to a covered question.

| Method | Objective |
|---|---|
| Method 1 | Maximize coverage with a fixed group size of eight |
| Method 2 | Screen by accuracy and cost, then minimize the sum of mean model costs while preserving the screened group's coverage |
| Method 3 | Maximize coverage under a cost constraint |
| Method 4 | Minimize cost under a coverage constraint |

In the [Method 2 implementation](code/stage%20I%20model_selection/BLINK_val/method2/method_2_pareto.py), a model is removed during screening only if another has **both higher training accuracy and lower mean output cost**. Screening can remove complementary models. The coverage constraint applies to the remaining pool.

### 6.2 Stage II: Ordering Optimization

For a fixed group, an oracle stops at the first correct answer. If all answers are incorrect, it invokes every model. The group's coverage stays fixed across orders. Dynamic programming finds an order that minimizes mean cumulative output cost under this training-set rule.

The script separately exports all permutations for fewer than 9 models, 100,000 for 9 or 10 models, and 200,000 for 11 or more. These records support analysis and do not limit the dynamic programming search.

### 6.3 Confidence Predictors

The project trains **LightGBM, Logistic Regression, MLP, CatBoost, FT-Transformer, and TabICL v2** to predict answer correctness. Inputs include image and text features extracted with CLIP and BGE and information from model outputs. Each predictor is trained on the training split and generates validation and test scores.

### 6.4 Stage III Preparation

For each method, prepare one validation table with a row per question. Each model contributes its correctness label, output cost, and six confidence scores. Model names in the column headers keep scores aligned with the correct model when the order changes.

### 6.5 Stage III: Threshold Optimization

Stage III keeps the Stage II order fixed. For each predictor, coordinate search fits one threshold per non-final model. The cascade accepts the first answer whose confidence meets or exceeds its model's threshold. If no earlier answer qualifies, the last model always returns its answer.

The search maximizes validation accuracy. Among policies with equal accuracy, it prefers the lower mean cumulative output cost.

### 6.6 Stage IV: Joint Optimization of Model Order and Confidence Thresholds

An early model can be confidently wrong. Moving it later changes which questions reach the other models and can change their best thresholds. Stage IV therefore keeps the selected models fixed and revisits the order and thresholds together.

Each predictor starts from its own saved Stage III policy. The search alternates between two updates.

1. **Order update.** For groups of up to 14 models by default, subset dynamic programming optimizes the order and the penultimate threshold while keeping earlier thresholds attached to their models. Larger groups use swaps and insertions.
2. **Threshold update.** For each candidate order, coordinate search refines the non-final thresholds using observed validation scores. The original final model may move earlier, so every model needs validation scores.

The search uses the same accuracy-first objective as Stage III. It retains the starting policy if no candidate improves it. The dynamic programming step is exact for its restricted subproblem. The overall search is heuristic and can increase cost when accuracy improves.

### 6.7 Final Evaluation

Evaluate frozen policies on the test split. Compare them with the highest-accuracy and lowest-cost single models selected on the training split, the random groups, and the oracle reference.

- **Accuracy** is the fraction of questions for which the returned answer is correct.
- **Mean output cost** is the average cost per question of all output tokens generated by the models called, including those whose answers the cascade rejects. It excludes input tokens, feature extraction, and predictor training and inference. This metric alone cannot establish total deployment savings.
- **Mean model calls** is the average number of models invoked per question, including the model that returns the answer.

## 7. Execution Pipeline

### 7.1 Rebuild the initial policies

The links use `BLINK_val` as an example. Choose the matching dataset directory for each stage and set the paths in the scripts before running them.

| Step | Entry point | Output |
|---:|---|---|
| 1 | [Separate benchmarks](code/data_processing/split_mmrbench_datasets.py), then [apply split IDs](code/data_processing/build_all_dataset_splits.py) | Per-dataset CSVs in `dataset/cascade/` |
| 2 | [Model selection and random groups](code/stage%20I%20model_selection/BLINK_val/) | Model lists for each method and the random controls |
| 3 | [stage2_order_search.py](code/stage%20II%20ordering_optimization/BLINK_val/stage2_order_search.py) | Initial orders and permutation records |
| 4 | [Confidence predictors](code/confidence_predictors/BLINK_val/) | Validation and test predictions for each model |
| 5 | [prepare_stage3_validation_data.py](code/stage%20III%20preparation/BLINK_val/prepare_stage3_validation_data.py) | A validation table per method |
| 6 | [stageIII_threshold_optimization.py](code/stage%20III%20threshold_optimization/BLINK_val/stageIII_threshold_optimization.py) | Fixed-order policies and validation summaries |

Use [test_set_cascade_evaluation_all.py](code/evaluation/BLINK_val/test_set_cascade_evaluation_all.py) to reproduce the archived fixed-order evaluation. Use the following steps for a paired Stage III and Stage IV comparison.

### 7.2 Run Stage IV

You can skip the preceding training steps if you have the prepared table and saved policies. For the BLINK_val Method 2 example, copy the [validation table directory](https://huggingface.co/datasets/snhiagdhotw/MM-LargeCascadeBench-Data/tree/main/code/stage%20III%20preparation/BLINK_val/validation_xxxxx/method2) and [six predictor directories](https://huggingface.co/datasets/snhiagdhotw/MM-LargeCascadeBench-Data/tree/main/code/stage%20III%20threshold_optimization/BLINK_val/threshold_results_xxxxx/method2) into the matching local paths.

| Input | Path relative to the repository root |
|---|---|
| Validation table | `code/stage III preparation/BLINK_val/validation_xxxxx/method2/method2_validation_data.csv` |
| One policy per predictor | `code/stage III threshold_optimization/BLINK_val/threshold_results_xxxxx/method2/<predictor>/policy.json` |

Place the joint script in `code/stage IV joint_optimization/` and edit its configuration. `PROJECT_ROOT` is resolved relative to the script's directory.

```python
PROJECT_ROOT = "../.."
DATASET_NAME = "BLINK_val"
METHOD = "method2"
RUN_RANDOM_GROUPS = False
EVALUATE_TEST = False
```

If multiple runs exist, specify `STAGE3_DIR` and `VALIDATION_FILE` explicitly. From the repository root, run

```bash
python "code/stage IV joint_optimization/joint_stage2_stage3.py"
```

This configuration produces six rows in `before_after.csv`, one per predictor. For the LightGBM row, `initial_correct_count` should match the quick start's 311 correct answers.

### 7.3 Compare policies and evaluate on test data

The default output directory is `code/joint_optimization/BLINK_val/joint_<timestamp>/`. Set `OUTPUT_ROOT` to change the parent directory.

| Output | Contents |
|---|---|
| `before_after.csv` | Stage III and Stage IV validation metrics and changes |
| `<method>/<predictor>/initial_policy.json` and `policy.json` | Original and jointly optimized orders and thresholds |
| `model_changes.csv` and `thresholds.csv` | Changes in positions and thresholds, plus validation counts at each stage |
| `search_history.csv` | Current and best validation results by start and round |
| `test_before_after.csv` | Paired test metrics when test replay is enabled |

Each `delta_` column equals Stage IV minus Stage III. A `delta_accuracy` of `0.01` means a gain of one percentage point. A negative `delta_mean_cost` means lower mean output cost.

- To compare all 150 random groups, set `RUN_RANDOM_GROUPS = True`. Supply the membership CSV, the Stage III `random_150_groups/` policies, the raw validation split, and prediction files. Six predictors produce 900 random cascades. The default plots also use the training split to choose single-model baselines.
- To replay frozen policies after validation search, set `EVALUATE_TEST = True` and supply the test CSV and test predictions. The joint script retains every predictor's policy. Select any single configuration for reporting using validation data only.

## 8. Data License and Usage

This project does not redistribute the original data from MMR-Bench or the eight third-party datasets.

To avoid potential data-license and redistribution issues, this GitHub repository does not provide the original CSV data, original TSV data, or original image files. Instead, it provides information about the data sources and download instructions so that researchers can obtain the original data themselves.

Users need to download the original data and organize it according to the directory structure provided by this project.

The following licensing considerations should be noted:

1. MMR-Bench V2 is an aggregated resource consisting of multiple third-party multimodal benchmarks and does not have a single license that covers all upstream datasets. Its model-evaluation results, question text, and image resources may be subject to different usage restrictions. Users should consult `LICENSES.md` in MMR-Bench V2 and the original license files of the upstream datasets.
2. Different datasets may impose different restrictions on non-commercial research, model training, validation, evaluation, and data processing.
3. The dataset ID split files provided by this project do not change the licenses of the original datasets.
4. Users are responsible for verifying and complying with the relevant licenses and requirements before downloading, processing, or using the data.

**Special Notice:** This project does not provide a blanket guarantee that third-party datasets permit any particular use. Users should follow the official licenses and the latest terms of use provided by each dataset.

The license for code independently written by the project authors is specified in the `LICENSE` file in the root directory of this GitHub repository. This code license does not extend to third-party data, model weights, or other resources governed by separate licenses.

## 9. Reproducibility

- Record the code and data revisions, source dataset versions, and split IDs.
- Preserve full-precision confidence scores and the matching Stage III policy files. A threshold just above 1 means that the model always passes the question on. Rounding it to 1 can change the result.
- Check the initial validation metrics before comparing the two stages. Keep `MUST_MATCH_BASELINE = True` to catch mismatches in saved metrics and per-question results when available.
- Record the joint search settings. Defaults are `SEED = 20261108`, `EXTRA_STARTS = 4`, `MAX_ROUNDS = 6`, `GATE_PASSES = 5`, `DP_LIMIT = 14`, and `LOCAL_MOVES = 12`.
- Use identical model groups and question IDs for paired comparisons. Keep the test set separate until all policy and predictor choices are fixed.

## 10. Citation

If this project is helpful to your research, please cite this project in related papers or research outputs, and also cite the relevant paper for the MMR-Bench dataset and the papers associated with the eight datasets used in this project.

The citation information for this project is not yet available. A BibTeX citation will be provided here after the related paper is formally published.

## 11. Acknowledgements

This project is built upon MMR-Bench and several publicly available multimodal evaluation datasets.

We thank the research teams and open-source communities for providing these datasets and related research contributions.

When using this project, please also cite the original datasets and their corresponding research papers.

---

**Disclaimer:** MM-LargeCascadeBench is intended for academic research and experimental evaluation. Users are responsible for ensuring that their use of third-party datasets, models, and related resources complies with the applicable licenses and terms of use.
