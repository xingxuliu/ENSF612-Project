# Data Preparation

## Inputs and audit

The IEEE-CIS labeled training tables contain 590,540 transactions (394 columns)
and 144,233 identity records (41 columns). Raw sizes, key checks and missingness
are recorded in `results/data_audit/file_summary.csv` and `column_audit.csv`.
The full-table audit describes the dataset; model code never uses it to select
features. Only `training_column_audit.csv` determines data-dependent selection.

The competition test labels are unavailable. The project therefore splits the
labeled training tables internally. Transaction time is relative, not a calendar
date. V features are anonymized, limiting semantic interpretation and production
claims. `card1` is a shared card-related attribute, not a unique physical card ID.

## Join and chronological split

`src/data/data_preprocessing.py` checks missing and duplicate `TransactionID` keys.
It removes exact duplicate rows but rejects conflicting duplicate keys. A left
join retains transactions without an identity match and adds `has_identity`.
The join must preserve 590,540 transactions; 144,233 match identity records.

Rows are ordered by time to obtain the 60th and 80th percentile boundaries.
Whole timestamp groups are assigned together, and adjacent ranges must be
strictly separated. Boundaries are 8,745,798 and 12,192,900.

| Split | Rows | Fraud rows | TransactionDT range |
|---|---:|---:|---|
| Train | 354,324 | 11,988 | 86,400-8,745,772 |
| Validation | 118,108 | 4,611 | 8,745,798-12,192,842 |
| Test | 118,108 | 4,064 | 12,192,900-15,811,131 |

These tables contain raw fields, not globally fitted imputations or encodings.
The modeling pipeline fits learned transformations on training only.

## Output and execution

Each directory `data/processed/train/`, `validation/`, `test/` contains
`processed_data.csv`. Spark partitions are consumed by `toLocalIterator()` and
written with the Python standard-library CSV writer. Temporary split directories
are checked before publishing the export. No native Spark Parquet writer is used.

```bash
python -m src.data.data_preprocessing --inspect-only
python -m src.data.data_preprocessing --audit-only
python -m src.data.data_preprocessing
python -m src.experiments.check_training_features
```

Run from the repository root. Inspection does not export datasets. Audit mode
refreshes descriptive CSVs. Export refuses an existing processed directory;
back it up before regeneration. The final command reads only the training CSV
and writes missing-value statistics for its 391 non-ID/time/label transaction
fields. DeviceType and has_identity are predefined identity-related inputs.
