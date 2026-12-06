# Logistic Regression Model
## Purpose

Establish a majority-class baseline and an initial logistic
regression model for fraud detection.

## Configuration

| Parameter | Value |
|---|---|
| Training records | 354,324 |
| Validation records | 118,108 |
| Feature set | Original small |
| Raw feature count | 12 |
| Encoded model inputs | 30 |
| Maximum iterations | 50 |
| Regularization parameter | 0.01 |
| Elastic net parameter | 0.0 |
| Class weighting | None |
| Fixed threshold | 0.104776 |

## Methodology

- Learn the majority class from training labels.
- Fit preprocessing stages and logistic regression on training data.
- Evaluate both models on validation data.
- Compare the historical fixed threshold, top-5% review budget,
  and validation score percentiles (P90, P95 and P99).

## Evaluation Metrics

Average precision, accuracy, precision, recall, F1,
confusion matrix and alert rate.

## Limitations

The fixed threshold is retained for historical comparison.
Its original derivation is not explicitly documented.

This script performs exploratory validation analysis only.
Final model selection and test evaluation are handled by
`src/models/evaluate_models.py`.

## Execution

```bash
python -m src.models.baseline_and_logistic_regression
```