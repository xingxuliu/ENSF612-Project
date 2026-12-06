# Streaming Scoring Latency of the Frozen Models

The model scripts score the test split in one Spark job, and `score_stream.py` scores it before the replay, so the model never scores *inside* the stream. This experiment measures what the proposal promised for the streaming side: **prediction throughput and processing latency** when the frozen model scores transactions as they arrive, in micro-batches.

| File | Purpose |
| --- | --- |
| `src/streaming/stream_scoring_latency.py` | Freezes the validation-selected models, replays the test split in micro-batches, times each batch, checks the results |
| `src/streaming/latency_utils.py` | Spark-free helpers: configuration selection, batch planning, latency statistics, score comparison |
| `tests/test_latency_utils.py` | Unit tests for the helpers |
| `results/streaming/frozen_model.json` | Model card: selected configurations, thresholds, refit check, environment, git commit |
| `results/streaming/scoring_latency.csv` | Latency and throughput per model, ingest path and batch size |
| `results/streaming/scoring_latency_check.csv` | Micro-batch vs one-shot scores and flags; test detection metrics |
| `results/streaming/fig_scoring_latency.png` | Latency and throughput against batch size |

## Method

1. **Freeze the selected models.** For each model family, the configuration with the highest validation average precision in `results/models/validation_runs.csv` is refit on the train split with the code of `evaluate_models.py`: GBT with the large feature set, `maxDepth=7`, `maxIter=50`, seed 42; logistic regression with the large feature set and `regParam=0.001`. The alert threshold flags the top 5% of validation scores. Spark cannot save models on Windows without `winutils.exe`, so each model is frozen as a recipe (settings, seed, threshold) in `frozen_model.json`, and the refit is checked against the recorded validation average precision. These experiments retain the original large feature set (318 encoded inputs) and do not use the corrected training-only feature configurations.
2. **Reference.** The whole test split is scored in one Spark job. This time includes reading and parsing the test CSV, as in `evaluate_models.py`.
3. **Replay.** The 118,108 test transactions are numbered in arrival order (`TransactionDT`, then `TransactionID`), range-partitioned and cached in Spark, like the buffer of a streaming source. Each micro-batch of B transactions is the next slice of that buffer. Its time runs from the batch's arrival until its scores are back on the driver and compared with the frozen threshold.
   - B ∈ {1, 10, 100}: the first 100 batches. B ∈ {1,000, 10,000}: the whole stream.
   - The first 5 batches of each run (at most a quarter of them) are warm-up and are excluded from the statistics.
4. **Python ingest (comparison).** Ten batches of 10 enter Spark as new DataFrames built from Python records (`spark.createDataFrame`).

**Environment.** Windows 11, AMD processor with 16 logical cores, Python 3.13.18, PySpark 4.0.5, OpenJDK 17, Spark `local[6]` with 4 GB driver memory. The other experiments in the report ran on an Apple M1 laptop, so absolute times are not directly comparable across the two machines.

## Results

### Correctness (`scoring_latency_check.csv`, `frozen_model.json`)

- At every batch size, micro-batch scores equal the one-shot scores exactly (largest difference 0.0) and every flag agrees.
- **Logistic regression** reproduces the recorded results exactly: validation AP 0.38648, threshold 0.10727, test AP 0.15458, precision 0.212, recall 0.378.
- **GBT** reproduces them closely but not exactly: validation AP 0.54255 vs 0.54222 recorded, test AP 0.41571 vs 0.41395, alert rate 5.88% vs 6.16%, recall 0.504 vs 0.503. The refit ran on a different machine (AMD vs Apple M1); the cause of the small difference was not investigated.

### Latency and throughput (`scoring_latency.csv`, medians)

| Batch size B | GBT latency | GBT throughput | LR latency | LR throughput |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 931 ms | 1.1 tx/s | 700 ms | 1.4 tx/s |
| 10 | 850 ms | 11.7 tx/s | 582 ms | 17.1 tx/s |
| 100 | 844 ms | 117 tx/s | 585 ms | 169 tx/s |
| 1,000 | 830 ms | 1,181 tx/s | 613 ms | 1,603 tx/s |
| 10,000 | 1,138 ms | 8,544 tx/s | 866 ms | 11,293 tx/s |
| One job incl. CSV read | 21.5 s | 5,489 tx/s | 17.4 s | 6,787 tx/s |
| Python ingest, B = 10 | 12,155 ms | 0.8 tx/s | 12,966 ms | 0.7 tx/s |

95th-percentile latency stays within 1.4 s for GBT and 0.92 s for logistic regression at every in-Spark batch size.

![Latency and throughput against batch size](../results/streaming/fig_scoring_latency.png)

## Findings

**A fixed cost per batch dominates.** A batch of 1 and a batch of 1,000 take about the same time. Fitting latency ≈ fixed + B × per-transaction cost to B = 1,000 and 10,000 gives about **0.80 s + 0.034 ms per transaction** for GBT and **0.59 s + 0.028 ms** for logistic regression. Every micro-batch is a separate Spark job, and job scheduling, task launch and result collection cost the same however few rows the job holds.

**Batching buys throughput almost for free up to about 1,000 transactions.** Throughput rises nearly in proportion to B, while latency barely changes until B = 10,000.

**GBT's fixed cost is about 0.2 s higher than logistic regression's.** Each GBT job logs `Broadcasting large task binary with size 1635.3 KiB`: the 50-tree model is shipped to the tasks with every job. This is a likely part of the difference, not a measured one.

**How data enters Spark matters more than the model.** Batches built from Python records cost about 12–13 s each on Windows, against 0.6–0.9 s for slices of data already in Spark. A diagnostic run that split one batch of 10 into phases found the extra time in the execution phase only, and the same with a 12-column query as with the 224-column one. So the cost comes from the Python-record path, not from planning the wide query. On Windows, Spark likely starts new Python worker processes for these jobs, because it cannot fork a reusable worker as it does on Linux and macOS; this explanation was not verified directly. A real streaming source, such as Kafka read by Spark Structured Streaming, delivers records to the JVM, which is what the cached in-Spark stream models.

**What scaling up means here.** The test period holds 118,108 transactions over 41.9 days, on average one every 30.6 s. Scoring one transaction at a time (≈ 0.93 s for GBT) keeps up with about 33× that average rate. At B = 10,000, GBT's throughput is about 260,000× the average rate. These ratios compare measured scoring throughput with the historical average transaction arrival rate and do not establish sustainable production throughput under peak traffic. For per-transaction decisions well below a second, Spark's per-job overhead would require a different serving path, for example a scorer built from the frozen model's parameters.

## Limitations

- Batch sizes below 1,000 replay only the first 100 batches of the stream.
- p95 and p99 for B = 10,000 rest on 9 measured batches.
- B = 1 ran first and is slightly slower than B = 10 for both models, possibly from warm-up beyond the 5 excluded batches.
- The one-job reference includes reading the CSV, while micro-batches read from the cache. Its throughput is therefore not a like-for-like comparison with large micro-batches.
- One machine, one run per configuration, Spark local mode: no cluster network costs.
- Measured latency excludes batch accumulation time, initial data loading and caching, incoming record preparation, and downstream DGIM and Count-Min processing. It is not end-to-end streaming latency.

## Running

Run from the repository root with the processed CSVs extracted (about 40 minutes for both models on the machine above):
```
python -m unittest discover -s tests -t .
python -m src.streaming.stream_scoring_latency
python -m src.streaming.stream_scoring_latency --plot-only    # redraw the figure only
```
Options: `--models`, `--batch-sizes`, `--max-batches` (default 100), `--warmup` (default 5), `--python-ingest-batches` (default 10, 0 to skip).
