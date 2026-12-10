# Evaluation

## 1. Overview

This part of the code presents the experimental results. It includes scatter plots for the four methods under six confidence predictors, as well as scatter plots for random model groups. The comparison baselines are the single model with the highest accuracy and the single model with the lowest cost.

## 2. Visualization Outputs

### `01_test_system_scatter_without_random`

This output contains scatter plots for the systems produced by the four methods under six confidence predictors, together with ideal results and the single-model baselines: the highest-accuracy model and the lowest-cost model.

### `02_test_system_scatter_with_random`

Compared with `01_test_system_scatter_without_random`, this output additionally includes 150 random model groups, contributing 900 scatter points.

### `03_methods_vs_oracle_ideal`

This output compares the systems produced by the four methods under six confidence predictors with their corresponding ideal results.

## 3. Result Files

| File | Description |
|---|---|
| `single_model_baseline_selection` | Summary of the accuracy and average cost of each individual model on the training set |
| `test_model_call_statistics` | Actual model invocation statistics for all cascade systems |
| `test_per_sample_results` | Per-question model-call count, returned model, answer correctness, and cost for each cascade system |
| `test_summary` | Overall summary of all cascade systems |
