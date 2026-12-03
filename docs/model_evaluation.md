# Model Evaluation

`src/models/evaluate_models.py` selects models on validation and evaluates them once on the test split.

## Procedure

1. **Grid.** Logistic regression and gradient-boosted trees (GBT) are trained on the train split for each feature set and class-weighting option:
   - Feature sets: small, medium, large. See `FEATURE_SETS`; the large set adds the V columns with ≤ 50% missing values, read from `results/data_audit/column_audit.csv`.
   - Class weighting: none, or balanced.
   - On the large set, a small hyperparameter grid also runs: logistic regression `regParam` ∈ {0.001, 0.01, 0.1}; GBT (`maxDepth`, `maxIter`) ∈ {(5, 50), (7, 50), (5, 100)}.
2. **Scoring on validation.** Each run is scored on validation. Results go to `results/models/validation_runs.csv`.
3. **Selection.** The configuration with the best validation average precision is selected per model.
4. **Thresholds.** Two thresholds are fixed on validation: the top-5% review budget, and the threshold that maximizes F1.
5. **Test evaluation.** The selected models and the majority-class baseline are evaluated once on test, giving `test_results.csv`, `test_pr_curves.csv` and `gbt_feature_importance.csv`.

| Feature set | Columns | Model inputs (after one-hot encoding) |
| --- | ---: | ---: |
| Small (original set from `baseline_and_logistic_regression.py`) | 12 | 30 |
| Medium (non-V transaction columns with ≤ 60% missing) | 45 | 138 |
| Large (medium + V columns with ≤ 50% missing) | 225 | 318 |

## Results

| Model (selected) | Validation AP | Test AP | Test ROC-AUC | Budget P / R / F1 | Best-F1 P / R / F1 |
| --- | ---: | ---: | ---: | --- | --- |
| Majority baseline | — | 0.034 | 0.500 | 0 / 0 / 0 | 0 / 0 / 0 |
| Logistic regression (large, `regParam` 0.001, no weights) | 0.386 | 0.155 | 0.807 | 0.212 / 0.378 / 0.271 | 0.240 / 0.305 / 0.269 |
| GBT (large, depth 7, 50 trees, no weights) | 0.542 | 0.414 | 0.864 | 0.281 / 0.503 / 0.361 | 0.383 / 0.420 / 0.400 |

- **Feature selection matters most.** GBT validation AP rises from 0.41 (small) to 0.50–0.52 (medium and large).
- **Class weighting has little effect** on these ranking-based metrics.
- **Performance drops from validation to test.** This is partly because the fraud rate is lower in test (3.44% vs 3.90%), and partly temporal drift. The drop is strongest for logistic regression on the large set.

The figures are `fig_test_pr_curves.png` and `fig_feature_sets.png`. The full discussion is in `report_draft_main.md`.

## Running

```
.venv/bin/python -m src.models.evaluate_models                 # about 40 min on an Apple M1, 8 GB
.venv/bin/python -m src.experiments.plot_results --parts models
```

Options: `--models logistic_regression gbt`, `--feature-sets small medium large`. The script sets the Spark driver memory to 4 GB.
