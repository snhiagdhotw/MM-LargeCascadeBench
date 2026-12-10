# Stage II: Code Explanation

## 1. Overview

Stage II determines the optimal model execution order under the ground-truth labels in the training set for the model group selected by each method.

For a cascade, the main concerns are answer accuracy and cost. Under the ideal setting, accuracy is represented by answer coverage. For a fixed model group, changing the model order does not affect answer coverage. Therefore, this stage focuses on the cost of the selected model group under sequential execution.

## 2. Optimization Objective

For each training sample, models are invoked sequentially in the selected order. Invocation stops when the first correct answer is obtained. If all models answer incorrectly, all models are invoked and the costs of all models are included.

The objective is to minimize the average cumulative cost per question:

\[
\min_{\pi}\frac{1}{N}\sum_{i=1}^{N}C_i(\pi),
\]

where \(N\) is the number of training samples, \(\pi\) is a model permutation, and \(C_i(\pi)\) is the cumulative inference cost for sample \(i\) under that order.

Average model-call count is recorded as an additional statistic; it is not the optimization objective.

## 3. Search Algorithm

The code uses **dynamic programming**, with state transitions, to find the minimum-cost model order. The dynamic-programming optimization is performed independently of the additional permutation records generated for comparison and statistical analysis.

The number of exported permutation records does not limit the dynamic-programming search.
