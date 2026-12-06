# Final Report — Streaming, DGIM and Count-Min Sketch Sections (Draft)

*Draft text for the streaming parts of the final report. Section numbers follow the required report structure; subsection numbers (x) are placeholders to renumber when merging with the rest of the report. Figures are in `results/streaming/`.*

---

## 3. Related Work — Streaming Algorithms (subsection)

**Sliding-window counting.** Datar, Gionis, Indyk and Motwani [S1] showed that counting the 1-bits among the last N elements of a binary stream exactly requires Θ(N) bits, and gave the DGIM algorithm, which maintains an estimate within a relative error of 1/r using O(r log² N) bits. Leskovec, Rajaraman and Ullman [S2, Ch. 4] present DGIM as the standard approach for sliding-window statistics in the course material. We use DGIM unchanged in principle, but apply it to a derived stream (model alerts) rather than raw data, and evaluate it against an exact counter on a real, temporally ordered transaction stream.

**Frequency sketches.** The Count-Min Sketch of Cormode and Muthukrishnan [S3] estimates per-key frequencies with additive error ε·‖f‖₁ with probability 1 − δ, using O((1/ε) log(1/δ)) counters independent of the number of distinct keys. Conservative update, introduced by Estan and Varghese [S4] for network traffic accounting, reduces overestimation without breaking the one-sided guarantee. Count-Min and related sketches are widely used for heavy-hitter detection in network monitoring; we apply the same idea to identifying the cards responsible for a surge in fraud alerts.

**Streaming fraud detection.** Dal Pozzolo et al. [S5] describe fraud detection as a streaming problem with class imbalance, concept drift and limited investigator capacity ("alert budget"), and argue that detectors should be evaluated on the alerts analysts can actually review. Our review-budget threshold and alert-rate monitoring follow this framing. Unlike work that focuses on the classifier, our contribution is the monitoring layer placed after the classifier: memory-bounded summaries of the alert stream.

---

## 5. Methodology — Streaming Simulation and Approximate Monitoring (subsection)

### 5.x.1 Overview

The streaming component answers research question 3: *how does DGIM compare with exact sliding-window counting in estimating the number of model-flagged transactions among the most recent N transactions?* We also add a second course technique, the Count-Min Sketch, to answer a follow-up question an operator would ask when the alert rate rises: *which cards are generating the alerts?*

The pipeline has four stages:

1. **Model training.** Logistic regression and gradient-boosted trees (GBT) are trained with Spark MLlib on the training split (the first 60% of transactions by `TransactionDT`).
2. **Threshold selection.** Each model scores the validation split (the next 20%). The alert threshold is set to the score that flags the top 5% of validation transactions, an analyst review budget. The threshold is then frozen.
3. **Stream scoring.** The test split (the final 20%, 118,108 transactions) is scored and sorted by `TransactionDT`, with ties broken by `TransactionID`. Each transaction receives a flag bit, `flagged = 1` if its score ≥ threshold.
4. **Replay.** Transactions are replayed one at a time. Each flag bit updates DGIM and an exact window counter; each flagged transaction's `card1` value updates a Count-Min Sketch and an exact dictionary.

The streaming experiments use the original small-feature models. Model fitting uses the chronological training split, and thresholds are selected on validation before scoring the test split. The original feature policy uses full-dataset missing-value statistics, as discussed in the main report.

### 5.x.2 Why monitor the count of flagged transactions

The number of alerts among the last N transactions is an operational signal, not just a model statistic. It reflects analyst workload (alerts beyond the review budget become a backlog), fraud attacks (bursts raise the alert rate), and model problems such as score drift or a single noisy entity producing many false alarms. A production system would track this count for many streams at once (per merchant, region or channel), so per-stream memory matters: an exact counter must remember the last N bits, whereas DGIM needs O(log² N) bits. We therefore evaluate DGIM both for estimation accuracy and for whether it triggers the same alarms as exact counting.

### 5.x.3 DGIM

DGIM summarizes the window with *buckets*. Each bucket records the timestamp of its most recent 1-bit and a size that is a power of two (the number of 1-bits it represents). Buckets are kept in order of age, and sizes never decrease going back in time.

- **Update.** When a 1-bit arrives, a new bucket of size 1 is created. If there are now r + 1 buckets of some size, the two oldest are merged into one bucket of twice the size, which keeps the timestamp of the newer of the two; the merge may cascade to larger sizes. A 0-bit only advances the clock.
- **Expiry.** A bucket is dropped once its timestamp is N or more steps old. Only the oldest bucket can expire at each step.
- **Query.** The estimate is the sum of all bucket sizes minus half the size of the oldest bucket, since an unknown part of that bucket may lie outside the window. If the oldest bucket has size 1, the estimate is exact.

**Error bound.** Let the oldest bucket have size 2^j with j ≥ 1. Every smaller size has at least r − 1 buckets lying entirely inside the window, and the oldest bucket contributes at least one 1-bit, so the true count c satisfies c ≥ 1 + (r − 1)(2^j − 1). The estimate differs from c by at most 2^(j−1). The relative error is therefore at most 2^(j−1) / (1 + (r − 1)(2^j − 1)), which is largest at j = 1, giving **relative error ≤ 1/r**. The textbook configuration r = 2 gives 50%.

**Cost.** There are at most r buckets of each of about log₂ N sizes. Each bucket stores a timestamp modulo N (log₂ N bits) and the exponent of its size (log₂ log₂ N bits), so memory is O(r log² N) bits. Updates take amortized O(1) time, with a worst case of O(log N) when merges cascade. A full-window query is O(1) when the total size is maintained incrementally.

**Exact baseline.** A ring buffer of N bits with a running sum gives the exact count with O(1) update and query time and N + log₂ N bits of memory.

**Parameter choices.** We evaluate window sizes N ∈ {1,000, 5,000, 20,000}, which at the test period's average rate of about 2,800 transactions per day cover roughly 8.5 hours, 1.8 days and 7 days of traffic, and r ∈ {2, 3, 5}, giving theoretical error bounds of 50%, 33% and 20%.

### 5.x.4 Count-Min Sketch

The Count-Min Sketch is a d × w array of counters with one hash function per row. To add key x, each row i increments the counter at column h_i(x); the estimate for x is the minimum over its d counters. We use the pairwise-independent family h_i(x) = ((a_i x + b_i) mod p) mod w with p = 2^61 − 1 and random a_i, b_i. With w = ⌈e/ε⌉ and d = ⌈ln(1/δ)⌉, every estimate satisfies

  true(x) ≤ estimate(x) ≤ true(x) + ε · total  with probability at least 1 − δ.

Count-Min never underestimates. Memory is w · d counters, independent of the number of distinct keys. With *conservative update* [S4], an increment raises only those of x's counters that are below the new minimum estimate. This keeps the one-sided guarantee and reduces overestimation, at the cost of reading all d counters before writing.

We key the sketch by `card1` (an anonymized card-related attribute) and add one count per flagged transaction. An approximate top-k tracker maintains k = 10 candidate keys based on their observed cumulative frequency estimates. The exact baseline is a hash map from key to count.

We evaluate widths w ∈ {32, 64, 128, 256, 512, 1024}, depths d ∈ {2, 4}, and both update rules.

### 5.x.5 Distributed Count-Min Sketch

Count-Min is **mergeable**: for two sketches built with the same width, depth and hash functions, the counter-wise sum of their tables is exactly the sketch of the union of their inputs, because each counter is a sum over the keys that hash to it. This makes the sketch naturally parallel:
- each Spark partition builds a local sketch of its rows (`mapPartitions`), using the same seed so every partition uses the same hash functions;
- the local sketches are combined with a tree reduction of counter-wise sums (`treeReduce`).

The result is identical to a sequential sketch. Each task sends a fixed w · d table, regardless of how many rows or distinct keys it processed. The exact alternative, Spark's `groupBy(key).count()`, shuffles one partial count per distinct key per partition, so its traffic grows with key cardinality. Merging is exact only for standard update: conservative update depends on the order of arrivals, so merged conservative sketches remain upper bounds but differ from a sequential sketch.

We count transactions per `card1` over all 590,540 labeled transactions (13,553 distinct cards), replicated 1×, 4× and 16× (up to 9.4 million rows), with 6, 24 and 96 partitions. The sketch has width 2,048 and depth 4, 64 KB with 64-bit counters.

---

## 6. Implementation — Streaming Components (subsection)

The streaming components are implemented in Python by the group; no streaming or sketching library is used. Spark MLlib is used for model training and scoring, while Spark's distributed processing engine is also used for distributed Count-Min aggregation.

| Module | Responsibility |
| --- | --- |
| `src/streaming/dgim.py` | `DGIM` and `ExactWindowCounter` |
| `src/streaming/count_min.py` | `CountMinSketch` (standard and conservative), `ExactCounter`, `TopKTracker` |
| `src/streaming/score_stream.py` | Spark job: train, select threshold on validation, score test, write the stream |
| `src/streaming/stream_simulation.py` | Replay and experiments; writes result CSVs |
| `src/streaming/plot_streaming.py` | Figures |
| `src/streaming/distributed_count_min.py` | Distributed Count-Min on Spark (`mapPartitions` + `treeReduce`) and the comparison with exact `groupBy` counting |
| `tests/test_dgim.py`, `tests/test_count_min.py` | Unit tests |

**Data structures.** DGIM stores buckets as one double-ended queue of timestamps per size level, `levels[k]` holding buckets of size 2^k, oldest first. Creating a bucket appends on the right, merging pops the two oldest on the left, and the oldest bucket overall is always at the left of the highest level. This keeps every operation O(1) apart from merge cascades. The running total of bucket sizes is updated on every change, so full-window queries do not scan the buckets. The exact counter is a `bytearray` ring buffer.

**Separation of concerns.** The Spark job writes the scored test stream to CSV once. All streaming experiments then run in pure Python on that file in about ten seconds, so the summaries can be tested and re-run without retraining models.

**Testing.** Fourteen unit tests check that:
- the exact counter matches a brute-force count;
- DGIM stays within the 1/r bound for every window and for sub-windows, on random streams with several flag densities and on a bursty stream that imitates an attack;
- the DGIM structural invariants hold after every update (r − 1 to r buckets per size, ordering by age, the running total, expiry);
- the DGIM bucket count grows logarithmically;
- Count-Min never underestimates, and the observed fraction of keys exceeding its ε·total bound is at most 2δ in the seeded test;
- conservative update is never worse than standard update in the tested stream;
- the top-k tracker recovers at least eight of the ten true heavy hitters in the test;
- merging standard sketches built on uneven partitions, including an empty one, reproduces the sequential sketch exactly; incompatible sketches and conservative-update merges are rejected.

In addition, the distributed experiment checks at runtime that the Spark-built sketch of all 590,540 transactions is identical, counter for counter, to a sequential one.

**Environment.** All experiments ran on an Apple M1 (8 cores, 8 GB RAM) with Python 3.13.3, PySpark 4.0.5 in local mode (`local[6]`, 8 shuffle partitions), and JDK 17.

---

## 7. Experimental Design — Streaming (subsection)

**Stream.** The test split: 118,108 transactions in `TransactionDT` order, with a 3.44% fraud rate. There is one stream per model:
- Logistic regression flags 4,616 transactions (3.91%).
- GBT flags 6,533 transactions (5.53%).

**DGIM experiment.** For each model, N and r, DGIM and the exact counter consume the same stream. After the first N transactions, every step is a full window, giving 98,109 to 117,109 evaluated windows per configuration. We record:
- mean, 95th-percentile and maximum relative error, |estimate − exact| / exact, over windows with exact > 0;
- mean absolute error;
- maximum bucket count and memory in bits;
- update time per transaction;
- **alarm agreement**. An alarm fires when a window contains more than 7.5% flagged transactions (1.5× the 5% review budget). Treating the exact counter's alarms as ground truth, we report DGIM's alarm precision and recall.

**Count-Min experiment.** For each model and sketch configuration, all flagged transactions are inserted, keyed by `card1`. We record:
- mean and maximum overestimate over all flagged cards;
- the fraction of cards counted exactly;
- the fraction of cards exceeding the theoretical ε·total bound;
- top-10 recall against the exact top 10;
- memory, with 32-bit counters for the sketch and a 32-bit key plus a 32-bit count per entry for the dictionary (a lower bound that ignores hash-table overhead);
- update time.

**Timing.** Update times are measured in separate passes with `perf_counter_ns`, without the error bookkeeping, and reported per transaction. They are single runs of interpreted Python on a shared laptop. They are useful for comparing structures, not as absolute throughput figures.

---

## 8. Results — Streaming (subsection)

### 8.x.1 Model scoring

**Table S1.** Test-split performance of the models that produce the alert stream. The threshold flags the top 5% of validation transactions.

| Model | Train time | Scoring throughput | Threshold | Test flag rate | Average precision | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 8.9 s | 97,325 tx/s | 0.1048 | 3.91% | 0.137 | 0.197 | 0.224 | 0.210 |
| GBT | 57.1 s | 46,315 tx/s | 0.1014 | 5.53% | 0.327 | 0.255 | 0.409 | 0.314 |

### 8.x.2 DGIM vs exact counting

**Table S2.** DGIM accuracy and memory on the GBT alert stream. Logistic regression results differ by less than one percentage point in mean error.

| N | r | Bound | Mean error | p95 error | Max error | Mean abs. error | DGIM bits | Exact bits | DGIM / exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 2 | 0.50 | 0.111 | 0.235 | 0.460 | 6.0 | 224 | 1,010 | 22.2% |
| 1,000 | 3 | 0.33 | 0.068 | 0.149 | 0.234 | 3.7 | 308 | 1,010 | 30.5% |
| 1,000 | 5 | 0.20 | 0.042 | 0.089 | 0.125 | 2.3 | 448 | 1,010 | 44.4% |
| 5,000 | 2 | 0.50 | 0.113 | 0.235 | 0.374 | 30.8 | 306 | 5,013 | 6.1% |
| 5,000 | 3 | 0.33 | 0.068 | 0.141 | 0.217 | 17.9 | 442 | 5,013 | 8.8% |
| 5,000 | 5 | 0.20 | 0.037 | 0.078 | 0.121 | 9.9 | 663 | 5,013 | 13.2% |
| 20,000 | 2 | 0.50 | 0.114 | 0.238 | 0.415 | 131.9 | 380 | 20,015 | 1.9% |
| 20,000 | 3 | 0.33 | 0.070 | 0.136 | 0.207 | 79.3 | 532 | 20,015 | 2.7% |
| 20,000 | 5 | 0.20 | 0.035 | 0.070 | 0.110 | 39.6 | 817 | 20,015 | 4.1% |

**Figure S1** (`fig_dgim_error_vs_memory.png`). Mean relative error (left) and memory (right) against window size N on the GBT stream.

**Table S3.** Agreement of DGIM alarms with exact-count alarms on the GBT stream, shown as precision / recall. An alarm fires when more than 7.5% of the window is flagged.

| N | Windows with exact alarm | r = 2 | r = 3 | r = 5 |
| ---: | ---: | --- | --- | --- |
| 1,000 | 11,647 | 0.75 / 0.82 | 0.83 / 0.92 | 0.89 / 0.86 |
| 5,000 | 7,313 | 0.85 / 0.99 | 0.96 / 0.99 | 0.95 / 1.00 |
| 20,000 | 20,164 | 0.97 / 0.99 | 1.00 / 0.93 | 1.00 / 0.98 |

On the logistic regression stream, the exact count exceeds the alarm level only for N = 1,000 (2,255 windows). There, DGIM reaches 0.51 / 0.60 with r = 2, 0.82 / 0.87 with r = 3, and 0.85 / 0.67 with r = 5.

**Figure S2** (`fig_dgim_timeline.png`). Flagged transactions among the last 5,000, exact vs DGIM with r = 2 and r = 5, across the test stream for both models.

**Update time.** The median across the 18 configurations is 223 ns per transaction for DGIM and 143 ns for the exact counter.

### 8.x.3 Count-Min Sketch vs exact dictionary

**Table S4.** Per-card flagged counts on the GBT stream (6,533 alerts on 926 distinct cards), depth d = 4.

| Width | Update rule | Memory (bits) | Mean overestimate | Max overestimate | Cards exact | Top-10 recall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | standard | 4,096 | 95.4 | 352 | 0% | 0.6 |
| 32 | conservative | 4,096 | 53.6 | 143 | 0.4% | 0.9 |
| 64 | standard | 8,192 | 37.4 | 144 | 0% | 0.9 |
| 64 | conservative | 8,192 | 20.5 | 79 | 2.1% | 1.0 |
| 256 | standard | 32,768 | 3.9 | 29 | 9.8% | 0.9 |
| 256 | conservative | 32,768 | 1.8 | 19 | 29.1% | 1.0 |
| 1,024 | standard | 131,072 | 0.14 | 3 | 89.9% | 1.0 |
| 1,024 | conservative | 131,072 | 0.04 | 3 | 96.9% | 1.0 |
| Exact dictionary | | 59,264 | 0 | 0 | 100% | 1.0 |

**Figure S3** (`fig_count_min_error_vs_memory.png`). Mean overestimate against memory for standard and conservative update, with the exact dictionary's memory marked.

In every configuration and for both models, no card's overestimate exceeded the ε·total bound. Median update times across configurations were 869 ns for standard update, 1,301 ns for conservative update, and 130 ns for the exact dictionary.

### 8.x.4 Distributed Count-Min Sketch

**Table S5.** Per-card transaction counts over all labeled transactions (13,553 distinct cards) at `local[6]`: distributed sketch (w = 2,048, d = 4) vs exact `groupBy` count.

| Rows | Partitions | Exact time | Sketch time | Sketch throughput | Exact shuffle | Sketch transfer |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 590,540 | 6 | 0.34 s | 0.44 s | 1.35 M rows/s | 0.80 MB | 0.39 MB |
| 590,540 | 24 | 0.39 s | 0.43 s | 1.36 M rows/s | 1.68 MB | 1.57 MB |
| 590,540 | 96 | 0.28 s | 0.67 s | 0.88 M rows/s | 2.96 MB | 6.29 MB |
| 2,362,160 | 6 | 0.16 s | 1.43 s | 1.65 M rows/s | 1.07 MB | 0.39 MB |
| 2,362,160 | 96 | 0.43 s | 1.60 s | 1.48 M rows/s | 6.31 MB | 6.29 MB |
| 9,448,640 | 6 | 0.40 s | 5.31 s | 1.78 M rows/s | 1.26 MB | 0.39 MB |
| 9,448,640 | 96 | 0.73 s | 7.35 s | 1.28 M rows/s | 11.47 MB | 6.29 MB |

The exact shuffle counts one 16-byte record per distinct key per partition; the sketch transfer is one 64 KB table per partition.

The distributed sketch was identical to the sequential sketch, and its total matched the row count in every run. Accuracy is the same at every partition count, since the merged sketch does not depend on partitioning:
- top-10 recall 1.0;
- mean overestimate 31.6 per card at 1× (theoretical bound ε·N = 784), maximum 403;
- mean relative overestimate 12.5×, because most cards are rare and absorb collisions from the 13,553 keys sharing 2,048 columns per row.

Replication multiplies every count, and every overestimate, by the replication factor.

### 8.x.5 Micro-batch Scoring Latency

The validation-selected logistic regression and GBT models were refitted using the original large feature set (318 encoded inputs). Test transactions were replayed chronologically in micro-batches to evaluate scoring latency, throughput and prediction consistency.

**Table S6. Micro-batch scoring performance**

| Batch size | LR median latency | LR throughput (tx/s) | GBT median latency | GBT throughput (tx/s) |
|---:|---:|---:|---:|---:|
| 1 | 700 ms | 1.4 | 931 ms | 1.1 |
| 10 | 582 ms | 17.1 | 850 ms | 11.7 |
| 100 | 585 ms | 169 | 844 ms | 117 |
| 1,000 | 613 ms | 1,603 | 830 ms | 1,181 |
| 10,000 | 866 ms | 11,293 | 1,138 ms | 8,544 |

Micro-batch scores matched the corresponding one-shot scores exactly, with 100% classification flag agreement for all evaluated transactions.

Batching substantially improves throughput while maintaining relatively stable processing latency up to 1,000 transactions. This indicates that fixed Spark job overhead dominates smaller batches. Python-record ingestion introduced substantially higher latency, approximately 12–13 seconds per batch of 10 transactions.

**Figure S4** (`results/streaming/fig_scoring_latency.png`). Scoring latency and throughput against batch size.

Batch sizes below 1,000 replayed only the first 100 batches. The experiments were conducted in Spark local mode on a separate Windows machine. Measured latency excludes batch accumulation, initial data loading, incoming record preparation and downstream DGIM and Count-Min processing. These results therefore represent scoring performance rather than end-to-end streaming latency.

---

## 9. Analysis and Discussion — Streaming (subsection)

**DGIM accuracy is governed by r, and the theory is conservative.** Mean relative error is about 11%, 7% and 4% for r = 2, 3 and 5, and is essentially flat across N (Figure S1, left). The maximum observed error (46%, 23% and 13%) stays below the 1/r bound in all 18 configurations. Typical error is about a fifth of the bound. The bound is reached only in the worst case, when the oldest bucket has size 2 and lies almost entirely outside the window; usually the oldest bucket is partly inside, so the half-bucket correction is close to right.

**Memory is where DGIM wins, and the gap widens with N.** The exact counter's theoretical memory grows linearly in N, while DGIM's grows as O(r log² N) bits (Figure S1, right). At N = 1,000, DGIM with r = 5 still uses 44% of the exact counter's memory, which is barely worth the approximation. At N = 20,000, it uses 4.1% with 3.5% mean error. For the multi-stream monitoring setting that motivates the method (one window per merchant, region or channel, or windows of millions of transactions), this is the regime that matters. Raising r from 2 to 5 roughly doubles memory and cuts error by about two thirds, a direct, tunable accuracy–memory trade-off.

**What matters operationally is whether the alarm decision is right.** Disagreements between DGIM and exact alarms occur only when the true count is close to the alarm level. On the GBT stream, at N = 5,000 and above, DGIM with r ≥ 3 has alarm precision and recall of at least 0.93. Small windows with r = 2 are noticeably worse (0.75 / 0.82 on GBT, 0.51 / 0.60 on logistic regression), so short windows call for a larger r. Alarm metrics are not monotone in r (for example, recall at N = 1,000 is 0.92 with r = 3 and 0.86 with r = 5). Each r produces a different error pattern near the level, and alarm agreement depends on the sign of the error near the line, not only its size.

**Case study: an alert burst without a corresponding increase in fraud.** On the GBT stream (Figure S2, bottom), flagged transactions in the last 5,000 jump from a typical level of about 240 to a peak of 1,122 around positions 87,000–93,000. The exact counter, DGIM r = 2 (1,062) and DGIM r = 5 (1,158) all show the spike. However, true fraud in the window at the peak is 118, lower than in a typical window (median 165). Transactions with `card1 = 15775` account for 717 of the 988 alerts in that range. This illustrates how DGIM can detect unusual alert volumes and how frequency analysis can support further investigation. The logistic regression stream shows no comparable spike.

**Score drift between periods.** GBT flags exactly 5% of validation but 5.53% of test transactions, while logistic regression flags 3.91% of test. Thresholds chosen on one period do not transfer exactly to the next, so even a well-calibrated budget drifts. This is a further reason to monitor the alert rate continuously rather than assume it stays at the budget.

**Count-Min: strong for finding heavy hitters, weaker for exact counts at this scale.**
- Overestimates always stayed within the theoretical guarantee.
- Conservative update roughly halved the mean overestimate at every memory size (Figure S3), for about 1.5× the update cost.
- Identifying the top-10 alerted cards needs far less memory than counting every card accurately: with conservative update, top-10 recall is 1.0 from 8,192 bits, 7× less than the exact dictionary, even though individual counts are off by about 20.
- However, only 926 distinct cards are ever flagged in the test stream, so the exact dictionary needs only about 59 Kbit. Count-Min needs comparable memory (64–128 Kbit) to match its per-card accuracy.

The sketch's advantage is that its memory is fixed, whereas the dictionary grows with the number of distinct keys. It pays off for high-cardinality keys (for example card × address × email domain) or production volumes with millions of cards, not at the scale of this dataset.

**Distributed Count-Min: exact merging, fixed communication, but not faster at this cardinality.** Mergeability makes the parallel sketch provably identical to the sequential one, which we confirmed on 590,540 transactions. Its communication is fixed at w · d counters per partition, independent of data size and key cardinality, while the exact `groupBy` shuffle grew 3.9× (2.96 → 11.47 MB) as data grew 16× at 96 partitions. The sketch sends less data only when each partition holds more than about 4,000 distinct keys (64 KB / 16 bytes per key). That holds at 16× with 6 partitions (3.2× less traffic) but not with many small partitions (2.1× more at 1× with 96).

The exact count is also 1.1–13× faster. It runs as code-generated JVM aggregation, while the sketch hashes every key in Python workers, so the comparison partly reflects language overhead rather than the algorithm.

Accuracy shows the other side of the trade-off. Width 2,048 is far below the 13,553 distinct cards, so rare cards are badly overestimated (12.5× on average), while the 10 most frequent cards are always found. At this cardinality, exact distributed counting is the better engineering choice. The sketch becomes the right tool when the key space is too large to shuffle or hold, for example millions of cards or composite keys, or when a long-running stream cannot keep an unbounded table of keys. Its bounded, mergeable state also suits combining per-node or per-time-period summaries.

**Computational cost.** Both summaries cost well under a microsecond per transaction in interpreted Python:
- DGIM is about 1.6× slower than the ring buffer (223 vs 143 ns median), because of deque and object overhead rather than algorithmic cost; both are amortized O(1).
- Count-Min is 7–10× slower than a Python dictionary, because it computes d hash functions in Python while the dictionary uses optimized C hashing.

DGIM sustains about 4 million updates per second per core and Count-Min 0.8–1.2 million, far above the model scoring throughput (46,000–97,000 transactions per second, Table S1). The monitoring layer is therefore not the bottleneck of the pipeline. In a compiled implementation, DGIM's memory advantage would come with a negligible time cost.

**Limitations.**
- The stream is a replay of a static, 118,108-transaction test split, not a live feed; the approach would carry over to a live feed unchanged.
- The windows are count-based (last N transactions), not time-based (last T seconds).
- Memory figures are theoretical bit counts, not measured process memory, since Python object overhead would dominate any measurement.
- Timings are single runs.
- `card1` is an anonymized, partly shared card attribute rather than a guaranteed unique card ID, so per-card counts are approximate even with exact counting.
- Labels are not available in real time in practice. We use them only to analyze the burst after the fact, not inside the monitor.

---

## 10. Conclusions — Streaming Contributions (bullets to merge)

- The group implemented DGIM and Count-Min Sketch (with conservative update and top-k tracking) from scratch, with unit tests that check the theoretical guarantees, and applied them to the alert stream of models trained in Spark.
- On the GBT alert stream, DGIM tracked the number of flagged transactions in the last 20,000 with 3.5% mean error using 4.1% of the exact counter's theoretical memory (r = 5). Its alarm decisions matched exact counting with precision and recall of at least 0.93 for N ≥ 5,000 and r ≥ 3.
- DGIM detected a GBT alert burst that did not correspond to an increase in actual fraud. Analysis showed that most alerts in the affected range were associated with one card-related attribute, demonstrating the potential value of combining alert-rate monitoring with frequency analysis.
- Count-Min identified the top-10 alerted keys using approximately one-seventh of the exact dictionary's theoretical storage. Its bounded-memory advantage becomes more relevant with higher-cardinality key spaces.
- A distributed Count-Min on Spark, built from per-partition sketches merged with a tree reduction, produced a sketch identical to the sequential one on 590,540 transactions, with communication fixed at 64 KB per partition regardless of data size. At this dataset's 13,553 cards, exact distributed counting remained faster and more accurate.
- **Future work:** time-based windows, Spark Structured Streaming for a live source, one DGIM per merchant or region to show the multi-stream memory benefit, and high-cardinality composite keys for Count-Min.

---

## 11. Individual Contributions — row to merge

| Student | Contribution |
| --- | --- |
| Moshood Awari-Yusuf | Streaming simulation (chronological replay of the scored test split); DGIM and exact sliding-window counter; Count-Min Sketch with conservative update and top-k tracking; distributed Count-Min on Spark; unit tests; streaming experiments, figures and analysis |
| Oluwatosin Okuwobi | Scalability and performance analysis; system integration; feature selection correction; model reevaluation and sensitivity analysis; integration and regression testing; defect resolution; technical documentation. |

---

## References — streaming (renumber when merging)

- [S1] M. Datar, A. Gionis, P. Indyk, R. Motwani. "Maintaining Stream Statistics over Sliding Windows." *SIAM Journal on Computing*, 31(6):1794–1813, 2002.
- [S2] J. Leskovec, A. Rajaraman, J. D. Ullman. *Mining of Massive Datasets*, 3rd ed. Cambridge University Press, 2020. Chapter 4, "Mining Data Streams."
- [S3] G. Cormode, S. Muthukrishnan. "An Improved Data Stream Summary: The Count-Min Sketch and its Applications." *Journal of Algorithms*, 55(1):58–75, 2005.
- [S4] C. Estan, G. Varghese. "New Directions in Traffic Measurement and Accounting." *Proc. ACM SIGCOMM*, 2002.
- [S5] A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, G. Bontempi. "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy." *IEEE Transactions on Neural Networks and Learning Systems*, 29(8):3784–3797, 2018.
