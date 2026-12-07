# Gradient Boosted Decision Trees

## Purpose and configuration

`src/models/gradient_boosted_decision_trees.py` provides the initial GBT comparison
with LR and the majority baseline. It trains on 354,324 rows and evaluates 118,108
validation rows using the same predefined 12 raw features (30 encoded inputs).
See [baseline_and_logistic_regression.md](baseline_and_logistic_regression.md)
for the exact fields and preprocessing stages.

| Parameter | Value |
|---|---:|
| Maximum depth | 5 |
| Maximum boosting iterations | 50 |
| Step size | 0.1 |
| Seed | 42 |
| Class weighting | None |
| Validation review count | 5,905 |

## Procedure

1. Read training and validation CSVs.
2. Build the shared median-imputation and categorical-encoding stages.
3. Append `GBTClassifier` and fit the entire pipeline on training only.
4. Transform validation. `vector_to_array(probability)[1]` extracts the class-1
   fraud score; it is not the thresholded `prediction` column.
5. Sort by descending score and ascending `TransactionID`. Flag exactly the first
   5,905 records, then print AP, accuracy, precision, recall, F1, confusion matrix,
   alert count and the lowest reviewed score.

GBT adds trees sequentially to reduce the ensemble's remaining loss. Depth
controls each tree's complexity and step size controls its contribution. Trees
can capture nonlinear feature interactions that the LR model cannot directly
represent. A greater depth or more iterations can increase both computation and
model complexity; the validation grid evaluates this trade-off.

## Running

With JDK 17, the activated Python environment and extracted processed CSVs:

```bash
python -m src.models.gradient_boosted_decision_trees
```

This script prints validation results and stops Spark; it does not write model
files. The broader selection and chronological test evaluation run with:

```bash
python -m src.models.evaluate_models
```

See [model_evaluation.md](model_evaluation.md) for those results. The initial
small-model comparison and selected-model experiment use different configurations.
AP is threshold independent. The reported precision/recall/F1 use a strict
validation ranking budget; a validation-derived fixed threshold is used in replay.
A seed does not guarantee identical Spark fits across environments or partitioning.

## Recorded validation results

The initial GBT achieves AP=0.4075, accuracy=0.9453, fraud precision=0.3433,
recall=0.4396 and F1=0.3855 with 5,905 reviews. Its confusion counts are
TN=109,619, FP=3,878, FN=2,584 and TP=2,027; the lowest reviewed score is
0.1013986138623234. Under the same strict review count, it catches more
validation fraud than the initial LR (2,027 versus 1,157).
