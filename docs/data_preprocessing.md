# Data Preprocessing

## Source data

The raw data is from the IEEE Computational Intelligence Society, IEEE-CIS Fraud Detection Dataset, Kaggle.
https://www.kaggle.com/competitions/ieee-fraud-detection/data

| Input file | Rows | Columns |
| --- | ---: | ---: |
| `train_transaction.csv` | 590,540 | 394 |
| `train_identity.csv` | 144,233 | 41 |

`TransactionID` is the join key. `TransactionDT` is the time relative to a reference point and determines the order of transactions. `isFraud` is
the binary label, where `1` denotes fraud. The transaction table contains 20,663 fraud records, approximately 3.50% of all transactions.

## Validation and join

The script runs locally with six Spark worker threads (`local[6]`) and an initial Spark SQL shuffle partition setting of eight. It reports input
dimensions, sample records, a numeric summary, and the label distribution.

Both tables are checked for missing and repeated transaction IDs. If an ID repeats, identical rows are collapsed. Conflicting records for the same ID
cause the script to stop. The transaction table is also checked for missing time values and invalid fraud labels.

A left join on `TransactionID` retains every transaction. The `has_identity` column is `1` when an identity record matches the transaction and `0`
otherwise.

## Chronological split

The script sorts transaction times and calculates the split boundaries at the 60% and 80% row positions. A transaction whose time equals a boundary goes
into the later split. 

| Split | Split rule | Rows | Fraud rows | Identity coverage | Observed time range |
| --- | --- | ---: | ---: | ---: | --- |
| Train | `TransactionDT < 8745798` | 354,324 | 11,988 | 27.47% | 86,400–8,745,772 |
| Validation | `8745798 <= TransactionDT < 12192900` | 118,108 | 4,611 | 19.60% | 8,745,798–12,192,842 |
| Test | `TransactionDT >= 12192900` | 118,108 | 4,064 | 20.12% | 12,192,900–15,811,131 |

## Missing-Value Audits

Two missing-value audits are retained:

| Audit | Dataset | Records |
|---|---|---:|
| `results/data_audit/column_audit.csv` | Full labelled transaction dataset | 590,540 |
| `results/data_audit/training_column_audit.csv` | Training split | 354,324 |

The original audit supports historical experiments.
The training-only audit supports corrected medium and large
feature selection without using validation or test statistics.

The training-only audit examines 391 transaction columns,
excluding `TransactionID`, `TransactionDT` and `isFraud`.

The corrected feature selection thresholds are:

- Non-V transaction features: at most 60% missing values.
- V features: at most 50% missing values.

The predefined small feature set remains unchanged.

The training-only audit can be generated using:

```bash
python -m src.experiments.check_training_features
```

The audit does not modify the processed datasets or the
original missing-value audit.

## Output

Each split is exported as a UTF-8 file named `processed_data.csv` with a header row. The split directory identifies the dataset. 
