# Model Evaluation

## Protocol

`src/models/evaluate_models.py` compares LR and GBT using the chronological
training, validation and test splits. Feature selection has one implementation:
medium/large eligibility is calculated from `training_column_audit.csv` only.
The predefined small feature set has no data-derived selection.

| Set | Numeric | Categorical | Binary | Total raw fields |
|---|---:|---:|---:|---:|
| Small | 6 | 5 | 1 | 12 |
| Medium | 29 | 10 | 1 | 40 |
| Large | 198 | 10 | 1 | 209 |

Non-V transaction candidates require at most 60% training missingness. Large
adds V fields with at most 50% training missingness. DeviceType is predefined.
Missing numeric values are median-imputed; categories are indexed with an
unknown-value bucket and one-hot encoded. These stages fit on training only.
The sets increase in size but are not strictly nested: V1 is predefined in small
and does not pass the training missingness threshold for large.

## Configurations and selection

Twenty configurations are evaluated, using no weighting or balanced weights
computed from training class frequencies:

- Small and medium: LR regParam=0.01; GBT depth=5 and iterations=50, each with
  both weighting options (8 configurations).
- Large: LR regParam=0.001, 0.01, 0.1; GBT (depth, iterations)=(5,50), (7,50),
  (5,100), each with both weighting options (12 configurations).
- LR uses maxIter=50 and elasticNetParam=0; GBT uses stepSize=0.1 and seed=42.

The highest validation AP selects one configuration per family. The selected
models are evaluated on test without using test labels to choose parameters.
The majority-class baseline uses the training fraud prior as a constant score
and predicts legitimate transactions. Its fixed prediction is retained under
both CSV threshold labels; the baseline itself is not F1-tuned.

## Thresholds and metrics

Two score thresholds are fixed on validation: the lowest score inside its top
5% and the threshold maximizing validation F1. They are applied unchanged to
test. Score ties may exceed the calibration count, and test alert rates need
not equal 5%. These are fixed thresholds, not an enforced production capacity.

AP summarizes ranking; ROC-AUC is also reported. Precision, recall, F1, accuracy,
confusion counts and alert rates describe each threshold. In imbalanced data,
high accuracy from predicting every transaction legitimate is not useful fraud
recall.

## Outputs and execution

```bash
python -m src.experiments.check_training_features
python -m src.models.evaluate_models
python -m src.experiments.plot_results --parts models
```

`results/models/` contains `validation_runs.csv` (20 configurations),
`test_results.csv` (two selected models and the baseline), downsampled
`test_pr_curves.csv`, top-20 `gbt_feature_importance.csv` and two figures.
`--models` and `--feature-sets` restrict a new run; outputs are replaced.

Test results represent this dataset and time period, not an independent new
holdout each time the reproducible experiment is rerun. AP can change with fraud
prevalence as well as ranking quality; period differences do not by themselves
prove a particular cause of drift. Feature importance is predictive association,
not a causal explanation, especially for anonymized V fields.

## Recorded results

All 20 configurations completed. The selected models use 294 encoded inputs.

| Model | Validation AP | Test AP | Test ROC-AUC | Test precision / recall / F1 |
|---|---:|---:|---:|---|
| logistic_regression | 0.38065 | 0.14906 | 0.80573 | 0.2108 / 0.373 / 0.2694 |
| gbt | 0.53888 | 0.39362 | 0.86247 | 0.2855 / 0.518 / 0.3681 |
| majority_baseline | - | 0.03441 | 0.50000 | 0.0 / 0.0 / 0.0 |

Precision, recall and F1 above use the fixed validation-budget threshold.
Configuration and threshold values are recorded at full precision in the CSVs.

- logistic_regression: regParam=0.001, class weighting none; test alert rate 6.088%.
- gbt: maxDepth=7;maxIter=50, class weighting none; test alert rate 6.243%.

GBT has stronger ranking and fraud recall than the constant baseline in this
test period. Its lower accuracy than the majority baseline reflects the cost of
raising alerts; accuracy alone would favor missing every fraud. Neither AP nor
F1 establishes production utility without review costs and delayed labels.
