# Component Interfaces

## 1. Purpose

Define the inputs, outputs, dependencies and acceptance criteria for integrating the data preprocessing, fraud detection, streaming analytics and scalability components.

## 2. Component Interfaces

| Component | Input | Output |
|---|---|---|
| Data preprocessing | Transaction and identity CSV files | Chronological train, validation and test datasets |
| Model evaluation | Processed datasets and feature configurations | Model configurations, thresholds and evaluation results |
| Stream scoring | Processed datasets and model configuration | Ordered transactions with fraud scores and binary flags |
| Streaming analytics | Scored transaction streams | DGIM, exact counter and Count-Min Sketch results |
| Streaming latency | Validation-selected model configurations and processed datasets | Latency, throughput and scoring consistency results |
| Scalability experiments | Processed datasets and experiment configurations | Training time, scoring time, throughput and JVM memory measurements |
| Visualization | Model, streaming and scalability results | Performance figures and comparative analysis |

## 3. Data Interface

Processed datasets are stored at:

- `data/processed/train/processed_data.csv`
- `data/processed/validation/processed_data.csv`
- `data/processed/test/processed_data.csv`

Required shared fields:

| Field | Logical type | Description |
|---|---|---|
| TransactionID | Long | Unique transaction identifier |
| TransactionDT | Long | Relative transaction time |
| isFraud | Integer | Ground-truth binary fraud label |
| has_identity | Integer | Indicates whether identity information exists |
| card1 | Long | Card identifier used by streaming analytics |
| Feature columns | Numeric or categorical | Inputs required by the selected feature set |

The preprocessing component preserves transaction records through a left join and creates non-overlapping chronological splits. Model-specific transformations are fitted using training data.

## 4. Model Interface

Model selection and evaluation results are stored in:

- `results/models/validation_runs.csv`
- `results/models/test_results.csv`

Corrected large-feature evaluation results are stored in:

- `results/models/training_only/large_grid/validation_runs.csv`
- `results/models/training_only/large_grid/test_results.csv`

Feature selection sensitivity results are stored in:

- `results/models/feature_selection_sensitivity.csv`

The streaming latency component records validation-selected model recipes in:

`results/streaming/frozen_model.json`

Each model recipe includes:

- Model name and feature set.
- Hyperparameters and class-weighting configuration.
- Random seed, where applicable.
- Validation-selected classification threshold.
- Model evaluation and environment metadata.

The frozen recipe describes how to refit a model; it is not a serialized trained model.

### Experimental Model Configurations

| Component | Feature policy | Feature set | LR regParam | GBT depth / iterations |
|---|---|---|---:|---|
| Historical model evaluation | Original | Large | 0.001 | 7 / 50 |
| Corrected model evaluation | Training-only | Large | 0.001 | 7 / 50 |
| Stream scoring | Original | Small | 0.01 | 5 / 50 |
| Streaming latency | Original | Large | 0.001 | 7 / 50 |
| Scalability | Original | Small, medium, large | 0.01 | 5 / 50 |
| Baseline evaluation | Original | Small | 0.01 | — |

The selected and fixed configurations above use no class weighting.

Stream scoring and streaming latency use different model
configurations but share the validation-based top-5% review
budget policy.

Scalability experiments retain fixed hyperparameters to isolate
the effects of computational and workload variables.

Historical experiments retain the original feature policy.
Corrected model evaluation results are maintained separately.

## 5. Streaming Interface

The stream scoring component generates:

- `results/streaming/stream_logistic_regression.csv`
- `results/streaming/stream_gbt.csv`
- `results/streaming/stream_models.csv`

Scored transaction schema:

| Field | Logical type | Description |
|---|---|---|
| TransactionID | Long | Unique transaction identifier |
| TransactionDT | Long | Relative transaction time |
| card1 | Long | Card identifier; -1 represents a missing value |
| isFraud | Integer | Ground-truth fraud label |
| score | Double | Model-generated fraud score |
| flagged | Integer | Binary alert generated using the selected threshold |

Transactions are ordered by `TransactionDT` and `TransactionID`.

A transaction is flagged when its score is greater than or equal to the validation-selected threshold.

DGIM and the exact counter consume the same binary flag sequence. Count-Min Sketch uses flagged transaction card identifiers for frequency estimation.

Streaming analytics outputs are stored under `results/streaming/`.

## 6. Scalability Interface

The scalability component consumes the processed datasets and model feature configurations.

Experimental variables include:

- Training data volume.
- Local Spark parallelism.
- Spark partition count.
- Feature set.
- Model type.

Results are stored in:

`results/scalability/scalability_runs.csv`

Required performance fields:

| Field | Description |
|---|---|
| train_rows | Number of training records |
| test_rows | Number of scoring records |
| num_features | Number of assembled model features |
| train_seconds | Model pipeline fitting time |
| score_seconds | Model scoring time |
| train_throughput_rows_per_s | Training records processed per second |
| score_throughput_rows_per_s | Scoring records processed per second |
| peak_jvm_rss_mb | Peak sampled Spark JVM resident memory |

Training and scoring measurements exclude initial dataset loading and caching. JVM memory is measured during the training and scoring stages.

## 7. Integration Acceptance Criteria

- Required input and output fields are available.
- Transaction identifiers are unique across processed splits.
- Train, validation and test time ranges do not overlap.
- Model transformations are fitted using training data.
- Operational classification thresholds are selected using validation data; the historical baseline threshold is documented separately.
- Stream flags match the applicable classification threshold.
- Scored transactions preserve chronological order.
- DGIM and exact counting use identical flag sequences and window definitions.
- Performance results identify their experimental configurations.
- Differences between model configurations are documented.
- Component execution and output locations are documented in the README.

## 8. Integration Management

Integration management covers component compatibility, integration testing, defect tracking and computational performance analysis.

Changes affecting shared interfaces must be communicated and documented before integration.

Integration defects are closed after successful retesting and verification of the relevant regression tests.

Execution instructions, configurations and experimental results must be maintained to support reproducibility.