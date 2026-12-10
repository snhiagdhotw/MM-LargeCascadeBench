# Stage III: Confidence Threshold Optimization

## 1. Overview

The objective of Stage III is to find an optimal set of confidence thresholds for a given model group and a fixed model execution order.

Threshold optimization is performed on the validation set.

## 2. Optimization Variables

For a cascade containing \(m\) models, each model except the final model has its own independent confidence threshold:

\[
\boldsymbol{\tau}=(\tau_1,\tau_2,\ldots,\tau_{m-1}).
\]

The final model does not have an independently optimized threshold. It is always returned if none of the preceding models satisfies its stopping condition.

## 3. Stopping Rule

Models are invoked sequentially according to the order determined in Stage II.

For each non-final model, the cascade stops and returns its answer if the predicted confidence is greater than or equal to that model's threshold. Otherwise, the cascade proceeds to the next model.

If no preceding model satisfies its stopping condition, the final model is always invoked and its answer is returned, regardless of its confidence.

## 4. Optimization Objective

Given a fixed model group and execution order, the primary objective is to maximize validation cascade accuracy:

\[
\max_{\boldsymbol{\tau}}\operatorname{Accuracy}_{\mathrm{val}}(\boldsymbol{\tau}).
\]

If multiple threshold configurations achieve the same validation accuracy, the one with the lowest mean cumulative inference cost is selected.

## 5. Search Algorithm and Parameters

The implementation uses **multi-start coordinate search** over observed confidence breakpoints.

The current default parameters are:

| Parameter | Default value |
|---|---:|
| Number of random restarts | 8 |
| Maximum coordinate-search passes | 8 |
| Random seed | 20261108 |

The search also includes fixed initial configurations corresponding to stopping at different cascade stages.

This heuristic does not guarantee a global optimum. The result should be described as the best solution found by the configured search procedure, not as a mathematically guaranteed global optimum.

## 6. Confidence Predictors

The program uses six uncalibrated confidence predictors:

1. LightGBM
2. Logistic Regression
3. MLP
4. CatBoost
5. FT-Transformer
6. TabICL v2

## 7. Evaluation Data

The validation set is used to optimize thresholds. The test set is not used during threshold optimization and is reserved for final independent evaluation.
