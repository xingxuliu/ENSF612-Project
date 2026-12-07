# Component Interfaces

## Data flow

| Component | Input | Output |
|---|---|---|
| Preparation | Labeled transaction and identity CSVs | Chronological train/validation/test CSVs |
| Training audit | Training CSV and raw header names | Training missing-value statistics |
| Model evaluation | Training/validation, then test for evaluation | Configurations, fixed thresholds, metrics and PR curves |
| Fixed-small stream scoring | Processed splits | Ordered scored test streams |
| DGIM and Count-Min | Model alert bits and card-related keys | Approximation error, logical memory and update time |
| Reservoir audit | Unflagged records with offline audit labels | Missed-fraud and recall estimates |
| Distributed Count-Min | Transaction keys across Spark partitions | Merged sketch versus exact grouped counts |
| Scalability | Processed splits and fixed benchmark settings | Training/scoring time, throughput and JVM RSS |
| Scoring latency | Validation-selected model settings | Refit recipe and micro-batch measurements |

## Shared fields

`TransactionID` is a unique transaction key; `TransactionDT` is relative time;
`isFraud` is the offline binary label; `has_identity` is a binary join indicator.
`card1` is an anonymized shared card-related grouping attribute, not a unique
physical-card identifier. Missing stream keys use -1.

Each processed split has the same schema and a strictly separated time range.
Identifiers, timestamps and labels are excluded from assembled model inputs.
Imputation and category mappings fit on training only. Medium/large feature
eligibility uses training missingness; there is no alternative feature policy.

## Experiment configurations

| Experiment | Features | LR | GBT |
|---|---|---|---|
| Initial comparisons and alert monitoring | Predefined small | regParam=0.01, maxIter=50 | depth=5, maxIter=50 |
| Full model comparison | Small, medium, large | Validation grid | Validation grid |
| Latency | Validation-selected set per family | Selected parameters | Selected parameters |
| Scalability | Small, medium, large | regParam=0.01, maxIter=50 | depth=5, maxIter=50 |

All use the same training-only preprocessing. Fixed-model monitoring measures
summary algorithms on a controlled stream; it is not a test of the selected
large-feature model's detection quality. Scalability keeps parameters fixed to
isolate workload effects. Latency measures the selected-model serving path.

## Stream contract

`results/streaming/stream_<model>.csv` contains `TransactionID`, `TransactionDT`,
`card1`, `isFraud`, `score`, `flagged`, ordered by `(TransactionDT, TransactionID)`.
The score is class-1 probability and the flag is `int(score >= validation_threshold)`.
The raw fraud label is used by the evaluation harness and simulated sampling
audit; it is not an input to model prediction, DGIM or Count-Min updates.

DGIM counts the last N transactions, not the last N seconds. Sequential Count-Min
counts alerts cumulatively by key. Distributed Count-Min counts all transactions
by key across the labeled dataset. Reservoir experiments sample unflagged rows.
These counters answer different questions and do not share one window definition.

`frozen_model.json` describes a selected-model refit, not a serialized learned
pipeline. It records exact feature names, parameters, validation threshold,
encoded dimension, environment and refit AP difference. Score agreement checks
compare micro-batches with the same fitted model's one-shot scores.
