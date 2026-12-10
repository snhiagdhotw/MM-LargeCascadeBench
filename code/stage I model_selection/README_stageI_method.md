# Stage I: Model Selection Methods

## 1. Overview

The objective of this stage is to select a subset of models from the 44 candidate models to construct a cascade.

Compared with the actual setting, model selection in this stage focuses on the ideal case. The execution order and confidence stopping thresholds have not yet been determined. Therefore, this stage does not directly optimize the accuracy of actual cascade inference. Instead, answer coverage is used to represent the potential answering capability of a candidate model group under ideal conditions.

For a given question set, a question is considered covered if at least one model in the selected group answers it correctly. Answer coverage is defined on the training set to characterize the ideal answer-coverage performance of the cascade.

## 2. Answer Coverage

Let \(D\) be the dataset, \(N_D\) its number of questions, \(q\) a question in \(D\), and \(A\) the cascade model group. Let \(\mathbb{I}(\cdot)\) be an indicator that equals 1 if at least one model in \(A\) answers \(q\) correctly, and 0 otherwise.

\[
\operatorname{Coverage}(A)=
\frac{1}{N_D}\sum_{q\in D}
\mathbb{I}\left(\exists a\in A:\ a\text{ answers }q\text{ correctly}\right).
\]

## 3. Model Selection Methods

The project uses four methods to select models from the candidate pool. Each method is based on a different idea and is intended for a different setting.

### 3.1 Method 1: Fixed-Size Maximum Cascade Answer Coverage

This method is motivated by two observations:

1. Even the most accurate individual model answers some questions incorrectly. Adding more models to a cascade can theoretically allow the system to answer more questions correctly.
2. Even if all candidate models are included, the cascade may still fail to answer every question correctly. Increasing the number of models increases the number of model calls and cost, while the marginal increase in answer coverage may diminish.

It is therefore reasonable to choose a suitable fixed number of models and find the group that maximizes answer coverage.

\[
\max_A \operatorname{Coverage}(A)
\quad \text{subject to}\quad |A|=n,
\]

where \(A\) is the selected model group, \(|A|\) is its size, and \(n\) is fixed. In this experiment, \(n=8\).

### 3.2 Method 2: Pareto Optimality

This method is motivated by the following observations:

1. Sometimes a model is simultaneously outperformed by another model in accuracy and cost. Selecting models that are strictly dominated in both dimensions may offer poor cost-effectiveness.
2. Whether a model answers a question correctly can be viewed as a probabilistic outcome. The same model may produce answers with different correctness outcomes for the same question. Models with better cost-effectiveness have lower trial costs and a greater likelihood of answering correctly. We prefer models with lower costs and higher accuracy.

Model \(B\) is said to dominate model \(C\) if:

\[
\operatorname{Accuracy}(B)\geq\operatorname{Accuracy}(C),
\qquad
\operatorname{Cost}(B)\leq\operatorname{Cost}(C),
\]

and at least one inequality is strict.

After removing models strictly dominated by other candidates, some answers covered by the remaining model group may still be covered by a subset. Thus, a smaller subset may be selected without changing the answer coverage.

This method has two steps. First, remove models strictly dominated by other models. The remaining models form a candidate group. Second, find a subset of that group that minimizes cost while preserving the group's answer coverage.

\[
\min_{B\subseteq A}\operatorname{Cost}(B)
\quad \text{subject to}\quad
\operatorname{Coverage}(B)=\operatorname{Coverage}(A),
\]

where \(A\) is the group obtained after the first step and \(B\) is a subset of \(A\).

### 3.3 Method 3: Maximum Cascade Answer Coverage under an Average-Cost Constraint

The first two methods do not explicitly control cost. Considering the worst case in which every model in the cascade is invoked, Method 3 aims to control cost even in this worst-case situation. Its optimization problem is:

\[
\max_A \operatorname{Coverage}(A)
\quad \text{subject to}\quad
\operatorname{AverageCost}(A)\leq C,
\]

where \(C\) is the cost constraint.

### 3.4 Method 4: Minimum Cascade Average Cost under an Answer-Coverage Constraint

In contrast to Method 3, Method 4 is its dual problem. Its purpose is to guarantee a required answer-coverage level, including in the worst case, while minimizing cost:

\[
\min_A \operatorname{AverageCost}(A)
\quad \text{subject to}\quad
\operatorname{Coverage}(A)\geq C,
\]

where \(C\) is the target answer coverage.
