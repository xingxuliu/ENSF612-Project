# Selected-Model Scoring Latency

`src/streaming/stream_scoring_latency.py` measures scoring as transactions arrive
in micro-batches. It reads the highest-validation-AP configuration per family
from `results/models/validation_runs.csv`. Feature selection, imputations,
category mappings, weights and classifier fitting use training data only.

## Model recipe and checks

The chosen configurations are refit on training. A threshold calibrated to the
validation top 5% is fixed before replay. `frozen_model.json` records feature
names, encoded dimension, parameters, seed, threshold, environment and the
refit AP difference. It is a recipe, not a serialized learned pipeline.
Refit differences can arise across partitioning or software environments.

The full test split is scored once by each fitted model as a one-shot reference.
The same fitted instance then scores micro-batches. Saved checks compare IDs,
maximum absolute score difference and flag agreement. Refit AP agreement is
separate from within-run micro-batch score agreement.

## Replay and timing

Test rows are ordered by `(TransactionDT, TransactionID)`, arrival-numbered,
range-partitioned and cached in Spark. Each micro-batch selects the next B rows.
B=1,10,100 replay the first 100 batches. B=1,000 and 10,000 replay the whole
118,108-row stream. The first five batches, capped at a quarter of each run,
are warm-up and excluded. A final partial batch uses its actual row count.

Latency starts after batch selection and includes Spark DataFrame scoring,
result collection and the threshold decision. A comparison builds ten batches
of ten rows through Python-record `createDataFrame`. The one-shot measurement
includes CSV reading, unlike cached micro-batches, so it is not a like-for-like
cached throughput comparison.

## Outputs and execution

```bash
python -m src.models.evaluate_models
python -m src.streaming.stream_scoring_latency
```

Outputs in `results/streaming/` are `frozen_model.json`, `scoring_latency.csv`,
`scoring_latency_check.csv` and `fig_scoring_latency.png`. `--plot-only` redraws
the figure without refitting. The experiment uses local Spark and a 4 GiB heap;
full machine/software details are in `results/environment.json`.

Small batches reveal Spark job overhead; larger batches amortize it at the cost
of buffering. Measured latency excludes accumulation time, initial caching,
incoming record preparation and downstream DGIM/Count-Min processing. It is
not full production end-to-end latency or proof of sustainable peak throughput.
B=10,000 has few measured batches, so tail percentiles are uncertain. The local
setup does not measure multi-host network cost. Test labels provide offline
metrics and never choose the scoring model or its threshold.

## Recorded results

| Model | Spark batch size | Median batch latency (ms) | P95 (ms) | Transactions/s |
|---|---:|---:|---:|---:|
| gbt | 1 | 635.8 | 768.2 | 1.5 |
| gbt | 10 | 616.6 | 679.1 | 16.4 |
| gbt | 100 | 615.3 | 678.7 | 163.1 |
| gbt | 1,000 | 654.1 | 722.3 | 1,517.3 |
| gbt | 10,000 | 985.1 | 1106.4 | 9,854.7 |
| logistic_regression | 1 | 535.7 | 602.6 | 1.9 |
| logistic_regression | 10 | 536.5 | 617.8 | 18.7 |
| logistic_regression | 100 | 537.7 | 604.1 | 186.5 |
| logistic_regression | 1,000 | 575.1 | 652.0 | 1,726.4 |
| logistic_regression | 10,000 | 762.9 | 871.0 | 12,612.3 |

All 14 reference/replay cases completed. Flag agreement is 100%, and the
maximum absolute within-model score difference is 0. Both
selected-model refits reproduce their recorded validation and test AP to
the five decimal places stored by the comparison. These checks apply to
this environment and run, not arbitrary changes in data or package versions.

- gbt: one-shot scoring including CSV read takes 15.386 s; Python-record ingest with B=10 has median 6168.4 ms across 8 measured batches.
- logistic_regression: one-shot scoring including CSV read takes 12.408 s; Python-record ingest with B=10 has median 6128.4 ms across 8 measured batches.

Small batches are dominated by Spark execution overhead. Larger cached
batches improve measured throughput while increasing buffering requirements.
The Python-ingest comparison has different data-transfer costs and few
measurements. These observations do not establish a maximum sustainable
arrival rate or include the time spent waiting to fill a batch.

## Findings

- **A fixed cost per batch dominates.** For B=1-100, median latency stays at
  615-636 ms for GBT and 536-538 ms for LR. Fitting median latency against B at
  B=1,000 and 10,000 gives about 0.62 s + 0.037 ms per transaction for GBT and
  0.55 s + 0.021 ms for LR. Every micro-batch is a separate Spark job, and job
  scheduling, task launch and result collection cost about the same however few
  rows it holds.
- **Batching raises throughput almost for free up to B=1,000.** From B=1 to
  B=1,000, throughput grows about 1,000 times (GBT 1.5 to 1,517 transactions/s)
  while median latency rises 3% (636 to 654 ms). At B=10,000, latency grows to
  985 ms for GBT.
- **GBT's fixed cost is about 60-80 ms higher than LR's.** Shipping the
  50-tree, depth-7 model to tasks with each job is a likely contributor; it was
  not measured separately.
- **How data enters Spark matters more than the model.** Batches built from
  Python records take about 6.1-6.2 s each, roughly ten times the cached-slice
  latency, for both models. A production source such as Kafka read by Spark
  Structured Streaming delivers records to the JVM, which the cached replay
  approximates.
- **Context against the historical arrival rate.** The test period holds
  118,108 transactions over 41.9 days, on average one every 30.6 s. Scoring one
  transaction per batch (GBT median 0.636 s) is about 48 times faster than that
  average, and B=10,000 throughput is about 300,000 times the average rate. These
  ratios do not establish sustainable throughput at peak arrival rates. Decisions
  well below a second per transaction would need a serving path without per-job
  Spark overhead, for example a scorer built from the frozen model's parameters.
