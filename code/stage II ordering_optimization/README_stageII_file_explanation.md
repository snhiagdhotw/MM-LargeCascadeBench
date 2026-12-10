# Stage II: Output File Explanation

## 1. Permutation Records

For \(m\) selected models, there are \(m!\) possible execution orders, and each order has a unique ID.

The exported permutation records depend on the number of selected models:

| Number of models | Permutation records exported |
|---:|---:|
| Fewer than 9 | All permutations |
| 9 or 10 | 100,000 permutations |
| 11 or more | 200,000 permutations |

The optimal order is found independently by the dynamic-programming algorithm. For groups with 9 or more models, the exported permutation records include this optimal order. The exported records are generated separately for comparison and statistical analysis.

## 2. Output Files

| File | Description |
|---|---|
| `exact_optimal_order` | The optimal model order found by the program |
| `model_call_counts` | The sequential model-call position for each question under each order. If all models answer incorrectly, the value is recorded as \(m+1\) |
| `order_mapping` | Explains which concrete model sequence corresponds to each permutation ID |
| `order_summary` | Summarizes each order's average cost, average model-call count, number of correctly and incorrectly answered questions, answer coverage, whether it is the optimal order, and its difference from the optimal result |
| `run_summary` | Summary of the program execution |
| `total_costs` | The cumulative cost for each question under each model order |

## 3. Special Handling When All Models Answer Incorrectly

If all \(m\) models answer a question incorrectly, `model_call_counts` records \(m+1\) as a special indicator.

When calculating the actual average number of model calls, this case is counted as \(m\), because all \(m\) models have been invoked. The costs of all \(m\) models are included in the cumulative cost.
