# Model Evaluation

`src/models/evaluate_models.py` trains fraud detection models, selects configurations using validation average precision and evaluates selected models on the chronological test split.

## Procedure

1. **Feature selection.** Two feature policies are supported:
   - `original`: preserves the historical feature definitions and full-dataset missing-value audit.
   - `training_only`: uses missing-value statistics calculated exclusively from the training split for medium and large feature selection.

   Non-V transaction features use a maximum missing-value
   threshold of 60%, and V features use 50%. The predefined small feature set remains unchanged.

2. **Training.** Logistic regression and GBT are trained on the training split. Imputation, categorical encoding and model fitting use training data only. Balanced class weights, when enabled, are calculated from training labels.

3. **Hyperparameter grid.** The large feature set evaluates:
   - Logistic regression: regParam = 0.001, 0.01, 0.1.
   - GBT: (maxDepth, maxIter) = (5, 50), (7, 50), (5, 100).
   - Class weighting: none or balanced.

4. **Validation.** Configurations are ranked by validation
   average precision.

5. **Threshold selection.** The top-5% review-budget threshold and maximum-F1 threshold are determined on validation data.

6. **Test evaluation.** Selected models and the majority
   baseline are evaluated on the test split without adjusting model parameters or thresholds using test results.

## Feature Sets

| Feature set | Original columns | Training-only columns |
|---|---:|---:|
| Small | 12 | 12 |
| Medium | 45 | 40 |
| Large | 225 | 209 |

Column counts include `has_identity` and exclude identifiers, timestamps and the target label.

The original encoded feature counts are 30, 138 and 318 for small, medium and large respectively. The corrected large feature set contains 294 encoded inputs.

The training-only policy removes five medium features
(`dist1`, `M5`, `M7`, `M8`, `M9`) and eleven additional large features (`V1`–`V11`). The small feature set remains unchanged.

## Results

### Original Feature Policy

| Model | Validation AP | Test AP | Test ROC-AUC | Budget P / R / F1 |
|---|---:|---:|---:|---|
| Majority baseline | — | 0.03441 | 0.50000 | 0 / 0 / 0 |
| Logistic regression | 0.38648 | 0.15458 | 0.80695 | 0.2117 / 0.3780 / 0.2714 |
| GBT | 0.54222 | 0.41395 | 0.86433 | 0.2811 / 0.5034 / 0.3608 |

### Training-Only Feature Policy

All 12 large-feature configurations were evaluated using the training-only feature policy. The selected configurations remained:

- Logistic regression: regParam=0.001, no class weighting.
- GBT: maxDepth=7, maxIter=50, no class weighting.

| Model | Validation AP | Test AP | Test ROC-AUC | Budget P / R / F1 |
|---|---:|---:|---:|---|
| Majority baseline | — | 0.03441 | 0.50000 | 0 / 0 / 0 |
| Logistic regression | 0.38065 | 0.14906 | 0.80573 | 0.2108 / 0.3730 / 0.2694 |
| GBT | 0.54260 | 0.39391 | 0.86246 | 0.2856 / 0.5180 / 0.3682 |

Corrected results are stored in
`results/models/training_only/large_grid/`.

### Feature Selection Sensitivity

| Metric | Logistic Regression | GBT |
|---|---:|---:|
| Original validation AP | 0.38648 | 0.54222 |
| Training-only validation AP | 0.38065 | 0.54260 |
| Original training time (s) | 139.34 | 751.39 |
| Training-only training time (s) | 80.01 | 331.47 |

The corrected large feature set reduces encoded model inputs from
318 to 294 (7.55%).

Sensitivity results are stored in
`results/models/feature_selection_sensitivity.csv`.

### Findings and Limitations

- GBT achieves the highest validation and test average precision under both feature policies.
- Training-only selection reduces test AP by 3.57% for logistic regression and 4.84% for GBT.
- Corrected GBT recall increases from 50.34% to 51.80%, while the test flag rate increases from 6.163% to 6.241%.
- Validation-to-test performance differences may reflect changes in fraud prevalence and temporal distribution.
- Sensitivity training times are based on single runs and may reflect caching, warm-up and system variability.
- The corrected evaluation reuses the historical test split and is not a fresh independent holdout evaluation.
- Historical scalability and streaming results retain their original feature configurations.

Existing figures `fig_test_pr_curves.png` and
`fig_feature_sets.png` represent the original feature policy.

## Running

Run the full model evaluation using the training-only feature policy:

```bash
python -m src.models.evaluate_models --feature-policy training_only
```

Evaluate only the previously selected configurations:

```bash
python -m src.models.evaluate_models --feature-policy training_only --feature-sets large --selected-only
```

Options:
- `--models logistic_regression gbt`
- `--feature-sets small medium large`
- `--feature-policy {original,training_only}`
- `--selected-only`

The Spark driver memory is set to 4 GB.

Historical results are retained in `results/models/`.
New evaluations are saved under the corresponding feature policy directory.
Selected-only evaluations use a separate `selected_only/` subdirectory.
The existing `training_only/large_grid/` directory contains the archived corrected large-feature experiment. New large-feature evaluations are written directly to `training_only/`.
