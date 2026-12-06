# Integration Testing

## 1. Purpose

Integration testing verifies data consistency, component interfaces, model configuration, streaming handoffs and scalability results across the fraud detection pipeline.

## 2. Test Environment

- Operating system: macOS
- Python environment: Virtual environment
- Java: OpenJDK 17
- Apache Spark: PySpark 4.0.5
- Testing framework: Python unittest

## 3. Integration Test Coverage

Test file: `tests/test_integration.py`

| Test | Verification | Result |
|---|---|---|
| `test_processed_schema` | Required dataset columns | Passed |
| `test_chronological_splits` | Chronological separation of datasets | Passed |
| `test_transaction_ids` | Transaction uniqueness and separation | Passed |
| `test_frozen_model_matches_selection` | Frozen model configuration matches validation selection | Passed |
| `test_stream_handoff` | Transaction ordering, scores and classification flags | Passed |
| `test_saved_scoring_agreement` | Saved scoring consistency | Passed |
| `test_scalability_run_completeness` | Completeness of scalability experiment results | Passed |
| `test_scalability_throughput` | Accuracy of throughput calculations | Passed |
| `test_feature_policy_counts` | Feature counts and backward compatibility | Passed |
| `test_training_only_feature_selection` | Exact feature membership and exclusions | Passed |
| `test_feature_policy_safety` | Identifier exclusion, duplicate prevention and invalid policy handling | Passed |

## 4. Runtime Verification

### Data Preprocessing

| Verification | Result |
|---|---:|
| Raw transactions | 590,540 |
| Identity records | 144,233 |
| Transactions retained after left join | 590,540 |
| Training records | 354,324 |
| Validation records | 118,108 |
| Test records | 118,108 |
| Duplicate records removed | 0 |

### Spark Smoke Tests

| Source file | Function | Records | Result |
|---|---|---:|---|
| `src/models/evaluate_models.py` | `read_split()` | 354,324 | Passed |
| `src/models/evaluate_models.py` | `test_labels_for_baseline()` | 118,108 | Passed |
| `src/streaming/stream_scoring_latency.py` | `read_test()` | 118,108 | Passed |
| `src/streaming/distributed_count_min.py` | `read_cards()` | 590,540 | Passed |

### Streaming Verification

Both Logistic Regression and Gradient Boosted Trees successfully generated scored streams containing 118,108 transactions each.

Regenerated classification thresholds and reported prediction metrics matched the original results. Execution times differed, so the original experimental results were retained.

## 5. Regression Testing

| Test file | Tests | Passed |
|---|---:|---:|
| `tests/test_count_min.py` | 7 | 7 |
| `tests/test_dgim.py` | 7 | 7 |
| `tests/test_latency_utils.py` | 15 | 15 |
| `tests/test_integration.py` | 11 | 11 |
| **Total** | **40** | **40** |

Latest regression execution date: December 5, 2026.

- Execution time: 16.438 seconds
- Pass rate: 100%
- Failures: 0
- Errors: 0
- Skipped tests: 0

## 6. Defect Resolution

| Attribute | Description |
|---|---|
| Defect ID | INT-004 |
| Issue | Spark failed to read filesystem paths containing spaces. |
| Root cause | URI encoding of filesystem paths. |
| Resolution | Replaced `as_uri()` with direct filesystem path strings. |
| Impact | Eight corrections across six source files. |
| Verification | Stream scoring, preprocessing inspection, Spark smoke tests and regression testing. |
| Status | Closed for the tested macOS environment. |

### Feature Selection Correction

| Attribute | Description |
|---|---|
| Defect ID | ML-001 |
| Issue | Historical feature selection used full-dataset missing-value statistics. |
| Impact | Validation and test feature distributions influenced feature selection. |
| Resolution | Introduced a training-only audit and explicit feature selection policies. |
| Verification | Feature selection tests, sensitivity analysis and corrected large-feature evaluation. |
| Status | Corrected in the model evaluation pipeline; historical results retained separately. |

## 7. Test Execution

Run commands from the project root using the configured Python environment.

Extract processed datasets if they are not already available:

```bash
for split in train validation test; do
    unzip -n "data/processed/$split/processed_data.zip" \
        -d "data/processed/$split/"
done
```

Generate scored streaming files only if the required files
are missing:

```bash
python -m src.streaming.score_stream
```

Run integration tests:

```bash
python -m unittest tests.test_integration -v
```

Run the complete regression suite:

```bash
python -m unittest discover -s tests -t . -v
```

Verify raw data preprocessing:

```bash
python -m src.data.data_preprocessing --inspect-only
```

The raw datasets must be extracted before running preprocessing inspection. Stream generation also updates `results/streaming/stream_models.csv`; preserve existing experimental results before regeneration.

## 8. Verification Scope

Integration tests validate component interfaces, feature
selection policies and saved experimental artifacts.
Runtime smoke tests verify the affected Spark data-loading
operations.

The corrected large-feature model evaluation completed
successfully as a separate experiment.

Full model retraining and scalability experiments are not
required for regression testing.

Model configuration consistency was reviewed through source code inspection. Historical scalability and streaming latency experiments explicitly retain the original feature policy.

Runtime verification of the repaired selected-only execution, Windows compatibility and the latest source code changes remains outside the verified scope.