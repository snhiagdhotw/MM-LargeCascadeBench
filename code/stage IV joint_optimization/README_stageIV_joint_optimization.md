# Stage IV: Joint Optimization of Model Order and Confidence Thresholds

## 1. Overview

Stage IV jointly optimizes the model execution order and confidence stopping thresholds on the validation set. The model group selected in Stage I remains fixed.

Stage II assumes that the cascade stops at the first correct answer. Stage III fixes that order and optimizes thresholds. With predicted confidence, an early model can stop the cascade on a wrong answer. Changing the order changes which questions reach each model and can change its best threshold.

## 2. Optimization Variables

For $m$ models, the variables are the execution order $\pi$ and $m-1$ active thresholds. Each threshold follows its model when the order changes.

Each of the six confidence predictors has its own Stage III starting policy. Stage IV optimizes and saves all six policies independently.

## 3. Stopping Rule

At position $k$, the cascade returns the answer of model $\pi_k$ if its predicted confidence $s_{i,\pi_k}$ for question $i$ meets or exceeds its threshold $\tau_{\pi_k}$. Otherwise, it proceeds to the next model.

The last model always returns its answer and has a `null` threshold in the saved policy. Since reordering can move this model earlier, provide validation scores for every model in a multi-model cascade.

## 4. Optimization Objective

Let $K_i$ be the stopping position for question $i$, $y_{ij}$ the correctness label of model $j$, and $c_{ij}$ its recorded output cost. Over $N$ validation questions, the program computes

$$
\operatorname{Accuracy}_{\mathrm{val}}(\pi,\boldsymbol{\tau})
= \frac{1}{N}\sum_{i=1}^{N} y_{i,\pi_{K_i}},
\qquad
\overline{C}_{\mathrm{val}}(\pi,\boldsymbol{\tau})
= \frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K_i} c_{i,\pi_k}.
$$

The primary objective is to **maximize validation accuracy**. For equal accuracy, the program selects the policy with the lower mean cumulative output cost. A gain in accuracy can therefore increase cost.

The sum includes the cost of rejected answers. The benchmark's output costs exclude input tokens, feature extraction, and confidence prediction.

## 5. Search Algorithm and Parameters

The program uses **multi-start alternating optimization**. After the Stage III starting point, each additional start perturbs the best order and thresholds found so far.

1. For groups of up to `DP_LIMIT` models, subset dynamic programming jointly optimizes the order and the penultimate model's threshold. Earlier models retain their current thresholds. Larger groups use swaps and insertions.
2. For the current and proposed orders, coordinate search updates one threshold at a time. Candidates include observed validation scores and thresholds that accept or reject all answers.
3. Each round keeps the best policy according to Section 4. The search at each starting point ends when no improvement occurs or the round limit is reached.

| Parameter | Default value |
|---|---:|
| Additional starting points (`EXTRA_STARTS`) | 4 |
| Maximum rounds per start (`MAX_ROUNDS`) | 6 |
| Maximum coordinate passes per order (`GATE_PASSES`) | 5 |
| Maximum group size for dynamic programming (`DP_LIMIT`) | 14 |
| Local moves per round for larger groups (`LOCAL_MOVES`) | 12 |
| Random seed (`SEED`) | 20261108 |

The dynamic programming step is exact for its subproblem. The full joint search is heuristic and retains the Stage III policy if no candidate improves on it.

## 6. Running Stage IV

Set `PROJECT_ROOT`, `DATASET_NAME`, and `METHOD` in `joint_stage2_stage3.py`. The script reads each predictor's Stage III `policy.json` and the matching `<method>_validation_data.csv`. If multiple runs exist, specify `STAGE3_DIR` and `VALIDATION_FILE` explicitly.

To optimize only the selected group, set `RUN_RANDOM_GROUPS = False`. Run the script from its directory using Python 3.10 or later with NumPy and pandas installed.

```bash
python joint_stage2_stage3.py
```

By default, `RUN_RANDOM_GROUPS = True` adds 900 comparisons across 150 existing Stage I random groups and six predictors. Supply `random_group_members.csv`, the Stage III policies in `random_150_groups/`, the raw validation CSV, and prediction files. The default scatter plots require Matplotlib and the training CSV for single-model baseline selection.

## 7. Output Files and Evaluation

The default output directory is `code/joint_optimization/<dataset>/joint_<timestamp>/` under `PROJECT_ROOT`.

| File | Description |
|---|---|
| `before_after.csv` | Validation accuracy, mean cost, and mean model calls. Each `delta_` column equals Stage IV minus Stage III. |
| `initial_policy.json`, `policy.json` | Original Stage III policy and selected Stage IV policy for each predictor |
| `model_changes.csv` | Changes in each model's position and threshold |
| `thresholds.csv` | Final order, thresholds, and counts of validation questions reaching and stopping at each model |
| `search_history.csv` | Current and best validation results by starting point and round |
| `validation_details.csv` | Per-question results before and after optimization for the selected group |

Random-group results appear under `random_150_groups/`. With `EVALUATE_TEST = True`, the script replays the frozen Stage III and Stage IV policies using the test CSV and test predictions, then writes `test_before_after.csv`. Test data never enter the search.
