# Baseline and Logistic Regression

## Purpose and configuration

`src/models/baseline_and_logistic_regression.py` compares a majority-class
baseline with an initial LR model on validation. It reads 354,324 training and
118,108 validation transactions; it does not evaluate test.

The predefined small set has six numeric fields (`TransactionAmt`, `C1`, `C2`,
`D1`, `dist1`, `V1`), five categorical fields (`ProductCD`, `card4`, `card6`, `M4`,
`DeviceType`) and binary `has_identity`. Identifiers, time and labels are not
model inputs. Full-training encoding produces 30 inputs.

LR uses `maxIter=50`, `regParam=0.01`, `elasticNetParam=0.0` and no class weights.
The baseline learns the majority class and fraud score prior from training labels.

## Procedure

1. Read training and validation CSVs from `data/processed/`.
2. Fit median imputation, category indexing, one-hot encoding, vector assembly
   and LR together on training only.
3. Extract class-1 probability scores for validation records.
4. For LR, rank scores descending and break ties by `TransactionID`. Review the
   first `floor(0.05 * 118108) = 5905` records. The baseline predicts the learned
   majority class without this ranking allocation.
5. Print AP, accuracy, fraud precision/recall/F1, confusion matrix and alert count.

A majority baseline can have high accuracy in this imbalanced dataset while
catching no fraud. AP measures ranking quality; precision and recall describe the
particular review decision. LR learns a weighted linear score in the encoded
feature space and converts it to a probability through the logistic function.

## Running

With processed data extracted and the environment activated:

```bash
python -m src.models.baseline_and_logistic_regression
```

Results print to the console. The script does not serialize a model. Final model
selection is performed by [evaluate_models.py](../src/models/evaluate_models.py),
which also compares feature sets, class weights and regularization values.
The strict validation ranking cap differs from replaying a fixed score threshold:
test alert rates can differ from 5%, and score ties can exceed the calibration cap.

## Recorded validation results

| Model | AP | Accuracy | Fraud precision | Recall | F1 | Alerts |
|---|---:|---:|---:|---:|---:|---:|
| Majority class | 0.0390 | 0.9610 | 0 | 0 | 0 | 0 |
| LR, ranked top 5% | 0.1425 | 0.9306 | 0.1959 | 0.2509 | 0.2200 | 5,905 |

LR has TN=108,749, FP=4,748, FN=3,454 and TP=1,157. Its lowest reviewed
score is 0.10477706775606521. The model catches fraud despite having lower
accuracy than the all-legitimate baseline. For a constant ranking score, AP
equals the evaluated split's fraud prevalence, so the baseline validation AP
differs from its test AP. This is an evaluation property, not a fitted test prior.
