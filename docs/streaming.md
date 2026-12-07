# Streaming Alert Summaries

## Input and purpose

`score_stream.py` fits fixed small-feature LR and GBT pipelines on training,
selects an approximately top-5% validation score threshold, and scores the ordered
test split. LR uses regParam=0.01 and maxIter=50. GBT uses depth=5, maxIter=50,
stepSize=0.1 and seed=42. Both use training-fitted preprocessing and no weights.
These controlled configurations support the summary experiments. Selected-model
scoring latency is a separate experiment, documented in [streaming_latency.md](streaming_latency.md).

Every stream row contains ID, relative time, card1, offline label, score and flag.
Labels are used for evaluation, not for predicting scores or updating summaries.
A fixed validation threshold does not impose an exact test alert budget.

## DGIM

The replay offers every transaction's alert bit to DGIM and an exact ring buffer.
Experiments vary window size N=1,000/5,000/20,000 and bucket limit r=2/3/5.
Error is measured on complete windows. A window alarm is raised when more than
7.5% of transactions are flagged; its precision/recall compare DGIM alarms with
exact-counter alarms, not with fraud labels. See [dgim.md](dgim.md).

## Sequential Count-Min

Flagged transactions increment a Count-Min Sketch keyed by card1. The comparison
uses an exact dictionary, widths 32-1,024, depths 2/4 and standard or conservative
updates. Counts are cumulative across the replay, not DGIM sliding-window counts.
For width w and depth d, standard update and point queries cost O(d); storage is
O(wd) counters. Positive increments never underestimate. The additive error bound
is probabilistic for a fixed key, not a simultaneous guarantee for all keys.

A separate top-10 tracker maintains candidate keys. It is a heuristic using
sketch estimates, not a general top-k recovery guarantee. Its extra state is not
included in the reported counter payload. CMS update timing excludes the
separate tracker pass. Sequential payload estimates use 32-bit sketch counters
and 32-bit keys plus 32-bit counts for the exact baseline. The code reports observed bound
violations and top-10 recall rather than assuming the bounds always hold.

## Distributed Count-Min

Each Spark partition builds a standard-update sketch with shared dimensions and
hash settings. `treeReduce` adds the counter tables. A runtime check compares
the merged sketch counter-for-counter with a sequential sketch of all 590,540
transactions. Conservative-update sketches are deliberately rejected by merge.

The benchmark counts all transactions by card1, not just alerts. It compares
exact Spark groupBy with the sketch for 1x/4x/16x replicated data and 6/24/96
partitions. Width=2,048 and depth=4. The estimated logical counter payload is
64 KiB per partition, excluding serialization and Spark communication overhead.
The exact payload estimate assumes 16 bytes per distinct key per partition.
Neither estimate measures network traffic. Counter tables are Python objects,
so logical storage is not measured process memory.

The exact JVM groupBy and Python sketch follow different execution paths.
Fixed sketch counters do not imply a runtime win on low-cardinality data.
Top-10 distributed recall uses the known exact key universe for evaluation.
`card1` is a shared anonymized attribute, not a verified unique physical card.

## Files and execution

Outputs under `results/streaming/` include `stream_models.csv`,
`dgim_results.csv`, `dgim_timeline.csv`, `count_min_results.csv`,
`distributed_count_min.csv` and three monitoring figures. Update timings describe
the individual Python loops; they exclude model scoring and I/O.

```bash
python -m src.streaming.score_stream
python -m src.streaming.stream_simulation
python -m src.streaming.distributed_count_min
python -m src.streaming.plot_streaming
```

The first and third commands need Spark/JDK 17. The others replay local scored
CSVs.

## Recorded results

| Fixed model | Test AP | Test alert rate | Fraud precision / recall / F1 |
|---|---:|---:|---|
| logistic_regression | 0.1372 | 3.908% | 0.1974 / 0.2242 / 0.2099 |
| gbt | 0.3273 | 5.531% | 0.2546 / 0.4092 / 0.3139 |

For GBT at N=20,000 and r=5, DGIM mean relative error is 3.527%, maximum
11.024% (below the 20% bound), and its maximum logical payload is 817 bits
against 20,015 bits for the exact representation (4.082%). Alarm agreement
precision/recall is 1.0000/0.9796. All 18 tested DGIM configurations stayed
within their stated error bounds. LR has no exact alarms in this particular
N=20,000 configuration; its alarm precision/recall are therefore undefined.

**GBT alert burst** (`fig_dgim_timeline.png`). Around stream positions
87,000-93,000, flagged transactions among the last 5,000 rise from a median of
240 to a peak of 1,122 at position 91,175. Exact counting, DGIM r=2 (1,062) and
DGIM r=5 (1,158) all show the spike. True fraud in the peak window is 118, below
the median of 165, so the burst is a rise in false alarms rather than in fraud.
`card1` 15775 produces 717 of the 988 alerts in that range, none fraudulent. It
is also the most-alerted key over the whole stream (1,028 of 6,533 alerts); with
width 64, depth 4 and conservative updates (8,192 bits), the Count-Min top-10
tracker ranks it first and recovers the exact top 10. DGIM shows that alert
volume is abnormal; Count-Min identifies the key responsible.
[reservoir_sampling.md](reservoir_sampling.md) shows that missed fraud stayed
at its usual level during the burst.

For GBT with Count-Min width 128, depth 4 and conservative updates, top-10
recall is 1.00; mean count overestimate is 6.576
and maximum is 56. Counter payload is 16,384 bits
against 59,264 bits for the exact key-count representation.
Across all 48 Count-Min configurations, 14 have at least one observed
key exceeding the probabilistic additive bound. This does not contradict a
per-key probability guarantee and must not be described as an unconditional bound.

## Distributed benchmark results

All nine configurations completed; merged totals matched row counts and
top-10 recall was 1.0 in this dataset. The base sequential/partitioned sketches
matched counter-for-counter. Representative measurements on the recorded
Windows environment are:

| Rows | Partitions | Exact seconds | Sketch seconds | Exact / sketch estimated payload (decimal MB) |
|---|---:|---:|---:|---|
| 590,540 | 6 | 1.059 | 9.73 | 0.80 / 0.39 |
| 590,540 | 96 | 3.427 | 106.919 | 2.96 / 6.29 |
| 9,448,640 | 6 | 0.74 | 21.786 | 1.26 / 0.39 |
| 9,448,640 | 96 | 3.36 | 109.822 | 11.47 / 6.29 |

Exact counting was 9.2-41.6 times faster in these single-run measurements.
The optimized JVM groupBy and Python partition sketch have different execution
costs; fixed counter storage does not imply faster execution. Increasing the
partition count also increases the total logical sketch payload. At this modest
key cardinality, exact aggregation is a strong baseline.
