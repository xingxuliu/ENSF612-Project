# Scalable Streaming Financial Fraud Detection Using Large-Scale Data Analytics

**ENSF 612 — Engineering Large-Scale Data Analytics Systems — Group 5**

Awari-Yusuf Moshood (30305178) · Oluwatosin Okuwobi (30324874) · Xingxu Liu (30321312) · Ying Tao (30319080)

Source code: https://github.com/xingxuliu/ENSF612-Project

---

## Abstract

Payment processors must find rare fraudulent transactions in a continuous, high-volume stream, using a limited analyst review budget and bounded resources. We build and evaluate a fraud-detection pipeline on the IEEE-CIS Fraud Detection dataset (590,540 labeled e-commerce transactions, 3.5% fraud).

The pipeline has three parts:
- **Detection.** Apache Spark MLlib trains a majority-class baseline, logistic regression and gradient-boosted trees (GBT) on a chronological 60/20/20 split.
- **Scalability.** We measure how cost grows with data volume (up to 4× replication), cores, partitions and feature dimensionality.
- **Monitoring.** The test period is replayed as a stream, and the model's alerts are monitored with our own implementations of DGIM and the Count-Min Sketch, including a distributed Count-Min on Spark.

Main results:
- **Detection.** GBT reaches a test average precision of 0.414, against 0.155 for logistic regression and 0.034 for the baseline, and catches 50% of fraud within a 5% review budget. Feature selection mattered more than class weighting or tuning.
- **Scalability.** Training time grows at most linearly with data. Eight cores give a 3.4× speedup, and the partition count changes GBT training time by 5.6×.
- **Monitoring.** DGIM tracks the number of alerts among the last 20,000 transactions with 3.5% mean error in 4% of the exact counter's memory, and agrees with exact alarms at precision and recall ≥ 0.93 for windows of at least 5,000 transactions (r ≥ 3). Together, DGIM and Count-Min detected and explained a false-alarm burst caused by a single card.

We conclude that approximate stream summaries are a practical, low-cost monitoring layer for fraud models. Their memory advantages, however, appear only at larger windows and key cardinalities than this dataset provides.

---

## 1. Introduction

**Application.** Card-not-present payment fraud costs customers, banks and payment providers billions of dollars a year. Processors score every transaction in real time, and a small analyst team reviews the riskiest ones. Two constraints dominate the design:
- **Fraud is rare** (a few percent of transactions), so a detector must be judged on how much fraud it finds among the alerts analysts can review, not on accuracy.
- **Transactions arrive continuously at high volume**, so training, scoring and monitoring must scale and must summarize the stream in bounded memory.

**Problem.** We design and evaluate a scalable fraud-detection pipeline on the IEEE-CIS dataset [1]. Classifiers are trained with Apache Spark [11, 12]. Later transactions are replayed in time order as a simulated stream, and the model's alerts are monitored with streaming algorithms from the course [2, 3].

**Research questions.**
1. How effectively can machine learning models identify fraudulent transactions in a simulated transaction stream?
2. How do parallel processing, feature selection and increasing workloads affect processing speed, memory usage and scalability?
3. How does DGIM compare with exact sliding-window counting in estimating the number of model-flagged transactions among the most recent N transactions, in terms of estimation error, memory usage and processing cost?

**Contributions.**
- A reproducible Spark pipeline with a chronological split, so every model is trained on the past and evaluated on the future without leakage.
- A comparison of three classifiers over three feature sets (30, 138 and 318 model inputs), with and without class weighting, selected on validation and evaluated once on the test period.
- Eighty timed scalability runs over data volume, cores, partitions and feature dimensionality, measuring training time, throughput, speedup and peak memory.
- Our own implementations of DGIM, the Count-Min Sketch (with conservative update, top-k tracking, and a distributed version on Spark), and their exact baselines. The implementations have unit tests of their theoretical guarantees and are evaluated on the model's alert stream, including a case study in which DGIM and Count-Min together detect and explain a false-alarm burst.

---

## 2. Related Work

**Fraud detection as an imbalanced, drifting problem.** Bolton and Hand [16] describe fraud detection as a problem of rare, adaptive and costly events. He and Garcia [8] survey learning from imbalanced data, including the cost-sensitive reweighting we use. Dal Pozzolo et al. [6, 7] show that realistic fraud detection must account for class imbalance, concept drift, delayed labels and a limited number of alerts investigators can review. They argue that detectors should be evaluated on the alerts analysts can actually check. Our review-budget threshold follows this framing. Gama et al. [18] survey concept drift, which we observe between our validation and test periods.

**Models and metrics.** Gradient boosting [10] and scalable implementations such as XGBoost [14] and LightGBM [15] are the dominant approach for tabular fraud data, including in the IEEE-CIS competition. We use Spark MLlib's GBT [12, 13] for its distributed training. Saito and Rehmsmeier [9] show that precision-recall analysis is more informative than ROC analysis under heavy imbalance, which is why average precision is our primary metric.

**Distributed and streaming fraud systems.** Carcillo et al. [17] built SCARFF, a fraud-detection framework on Spark and Kafka, and studied its scalability, showing that distributed engines are a practical basis for real-time fraud scoring. Spark [11] provides in-memory distributed processing, and MLlib [12] provides the distributed learners we use. Our work differs in focus: rather than a production streaming deployment, we measure how cost scales with data, cores, partitions and features, and we add a memory-bounded monitoring layer *after* the classifier.

**Sliding-window counting.** Datar et al. [2] proved that exactly counting the 1-bits among the last N elements of a stream needs Θ(N) bits. They gave the DGIM algorithm, which keeps the relative error within 1/r using O(r log² N) bits. *Mining of Massive Datasets* [3] presents DGIM as the standard sliding-window method. We apply it to a derived stream (model alerts) and evaluate it against an exact counter on a real, time-ordered transaction stream, including whether it triggers the same operational alarms.

**Frequency sketches.** The Count-Min Sketch [4] estimates per-key counts with additive error ε·N with probability 1 − δ, using O((1/ε) log(1/δ)) counters regardless of the number of distinct keys. Conservative update [5] reduces its overestimation. Count-Min is *mergeable* [19]: sketches of separate parts of the data add up to the sketch of the whole, which enables the distributed version we build. Such sketches are widely used to find heavy hitters in network monitoring. We apply the same idea to identifying the cards behind a surge of fraud alerts.

---

## 3. Dataset and Data Preparation

### 3.1 Source, size and format

We use the labeled training files of the IEEE-CIS Fraud Detection dataset [1]. It was released on Kaggle in 2019 by the IEEE Computational Intelligence Society and contains real e-commerce transactions provided by the payment company Vesta. Both files are UTF-8 CSV with a header row (58 MB compressed, 710 MB uncompressed) and are joined on `TransactionID`.

| File | Size | Rows | Columns | Columns with missing values |
| --- | ---: | ---: | ---: | ---: |
| `train_transaction.csv` | 683.4 MB | 590,540 | 394 | 374 |
| `train_identity.csv` | 26.5 MB | 144,233 | 41 | 38 |

The target `isFraud` is 1 for 20,663 transactions (3.50%). `TransactionDT` gives seconds from an undisclosed reference point and spans 182 days. It is used for ordering and splitting, not as a feature.

**Table 1.** Feature groups.

| Group | Columns | Description |
| --- | --- | --- |
| Amount, product | `TransactionAmt`, `ProductCD` | Payment amount (numeric) and product code (categorical) |
| Card | `card1`–`card6` | Issuer, type and category codes; `card1` identifies cards but is not unique per card |
| Address, distance | `addr1`, `addr2`, `dist1`, `dist2` | Billing region and country codes; distances |
| Email | `P_emaildomain`, `R_emaildomain` | Purchaser and recipient email domains |
| Counts | `C1`–`C14` | Counts such as addresses linked to the card; meaning masked |
| Time deltas | `D1`–`D15` | Days since earlier events; meaning masked |
| Match flags | `M1`–`M9` | Whether entered details match (T/F) |
| Vesta features | `V1`–`V339` | Engineered by Vesta; fully anonymized |
| Identity | `id_01`–`id_38`, `DeviceType`, `DeviceInfo` | Network, browser and device data; only for some transactions |

### 3.2 Data quality

- **Missing values are pervasive.** 374 of 394 transaction columns have missing values, and 174 are more than 50% missing (`dist2` 94%; `D6`–`D9` and `D12`–`D14` 87–93%). The V columns form blocks with identical missingness (about 0%, 13–15%, 29%, 47%, 76–78% or 86%), suggesting separate data sources.
- **Identity data is sparse.** Only 24.4% of transactions (144,233) have an identity record.
- **Keys and labels are clean.** There are no missing or repeated `TransactionID`s, and every transaction has a timestamp and a binary label.
- **Classes are imbalanced.** A model that never predicts fraud is 96.5% accurate.

### 3.3 Cleaning, splitting and transformation

1. **Validation and join.** Both tables are checked for missing and duplicate IDs (exact duplicates would be collapsed; conflicting ones stop the pipeline). A left join on `TransactionID` keeps every transaction, and a `has_identity` flag records whether a match exists.
2. **Chronological split.** Transactions are sorted by `TransactionDT` and cut at the 60% and 80% positions; transactions sharing a boundary timestamp go to the later split. This replaces the random split in our proposal, which would have let models learn from transactions that happen after the ones they are evaluated on.

| Split | `TransactionDT` range | Rows | Fraud | Fraud rate | Identity coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 86,400 – 8,745,772 | 354,324 | 11,988 | 3.38% | 27.5% |
| Validation | 8,745,798 – 12,192,842 | 118,108 | 4,611 | 3.90% | 19.6% |
| Test | 12,192,900 – 15,811,131 | 118,108 | 4,064 | 3.44% | 20.1% |

3. **Model inputs** (Spark ML stages fitted on the training split only, so no validation or test statistics leak in):
   - numeric columns are imputed with the training median;
   - categorical columns are indexed, with an extra index for unseen or missing values, and one-hot encoded;
   - everything is assembled into one feature vector.

### 3.4 Feature sets

To study feature dimensionality, we define three nested feature sets. Columns are selected by missingness, not by their relationship to the label, so the selection cannot overfit.

| Set | Columns | Model inputs | Rule |
| --- | ---: | ---: | --- |
| Small | 12 | 30 | Original hand-picked set: `TransactionAmt`, `C1`, `C2`, `D1`, `dist1`, `V1`, `ProductCD`, `card4`, `card6`, `M4`, `DeviceType`, `has_identity` |
| Medium | 45 | 138 | All non-V transaction columns with ≤ 60% missing (amount, card, address, `dist1`, `C1`–`C14`, eight D columns, email domain, `M1`–`M9`), plus `DeviceType` and `has_identity` |
| Large | 225 | 318 | Medium plus the 180 V columns with ≤ 50% missing |

### 3.5 Limitations and biases

- **Anonymized features.** The C, D, M and V columns are masked, which limits domain-driven feature engineering and interpretation.
- **Competition-only labels.** The competition's test files (about 507,000 transactions) have no public labels, so all of our data comes from the 590,540 labeled transactions.
- **Label definition.** According to the provider, a reported chargeback labels the transaction as fraud, and later transactions linked to the same account, email or address are also labeled for a period afterwards. Labels therefore describe entities as much as transactions, and unreported fraud appears as legitimate.
- **One provider, six months, undisclosed geography.** The fraud rate already moves between splits (3.38%, 3.90%, 3.44%).
- **Modest scale.** At 710 MB the data fits on one machine, so we study scalability experimentally (Section 4.5) rather than claim that the dataset requires a cluster.

---

## 4. Methodology

### 4.1 System architecture

```
 raw CSVs ──► validate, join, chronological split (Spark SQL)
                 │
                 ├── train (60%) ──► Spark ML pipeline: impute, encode, assemble, classifier
                 │                         │
                 ├── validation (20%) ──► model selection (AP), freeze alert thresholds
                 │                         │
                 └── test (20%) ─────────► score in TransactionDT order ──► alert stream
                                                                    │
                       ┌────────────────────────────────────────────┴───────────────┐
                       ▼                                                            ▼
            DGIM vs exact window count                          Count-Min vs exact per-card count
           (alerts among the last N transactions)               (cards generating the alerts)

 scalability harness: one fresh Spark JVM per run, varying data size, cores, partitions and features
```

The batch side (Spark SQL and MLlib) is distributed across Spark tasks. The monitoring side processes one transaction at a time, as a live monitor would. The distributed Count-Min (Section 4.4) shows how the sketch moves to the batch side.

### 4.2 Classifiers and class imbalance

- **Majority-class baseline.** It always predicts "legitimate", with the training fraud rate as its score. It shows what accuracy rewards when fraud is rare.
- **Logistic regression** (MLlib, L2-regularized, 50 iterations, internal standardization). A linear model that is cheap to train and score.
- **Gradient-boosted trees** [10] (MLlib, learning rate 0.1). An additive ensemble of shallow trees that captures nonlinear effects and interactions among the anonymized columns. MLlib grows each tree level by level. For each level, it aggregates split statistics over binned feature values from all partitions, so cost grows with rows × features × trees × depth.

**Class imbalance.** We compare unweighted training with balanced class weights (fraud ≈ 14.8, legitimate ≈ 0.52; each class carries half the total weight) [8]. We also handle imbalance at decision time through the threshold.

**Thresholds.** Scores become alerts at thresholds fixed on validation and never adjusted on test:
- **Review budget:** the score that flags the top 5% of validation transactions, modelling a fixed analyst capacity;
- **Best F1:** the score that maximizes F1 on validation.

**Selection.** For each model family, the configuration with the highest validation average precision is evaluated once on test.

### 4.3 DGIM for counting alerts in a sliding window

**Why count alerts.** The number of alerts among the last N transactions measures analyst workload, signals attack bursts, and exposes model problems such as score drift or a single entity producing many false alarms. A production monitor would track this count for many streams at once (per merchant, region or channel), so per-stream memory matters.

**Algorithm** [2, 3]. DGIM summarizes the window with *buckets*. Each bucket stores the timestamp of its most recent 1-bit and a size that is a power of two.
- **Update:** a 1-bit creates a size-1 bucket. When r + 1 buckets of one size exist, the two oldest merge into one bucket of twice the size, which keeps the newer timestamp; merges may cascade.
- **Expiry:** buckets older than N steps are dropped.
- **Query:** the estimate is the sum of bucket sizes minus half the oldest bucket.

**Error bound.** Let the oldest bucket have size 2^j (j ≥ 1). Every smaller size keeps at least r − 1 buckets fully inside the window, so the true count is c ≥ 1 + (r − 1)(2^j − 1), and the estimate is off by at most 2^(j−1). The relative error is therefore at most 2^(j−1) / (1 + (r − 1)(2^j − 1)), which is largest at j = 1, giving **error ≤ 1/r**.

**Cost.** Memory is O(r log² N) bits: at most r buckets for each of about log₂ N sizes, each storing a timestamp modulo N. Updates take amortized O(1) time. The exact baseline is an N-bit ring buffer with a running sum (O(1) time, N bits).

**Parameters.** We use N ∈ {1,000, 5,000, 20,000}, which is about 8.5 hours, 1.8 days and 7 days of test-period traffic, and r ∈ {2, 3, 5}, giving bounds of 50%, 33% and 20%.

### 4.4 Count-Min Sketch and its distributed version

**Sketch** [4]. A d × w array of counters with one hash function per row, from the pairwise-independent family h_i(x) = ((a_i x + b_i) mod p) mod w with p = 2^61 − 1. Adding key x increments one counter per row, and the estimate is the minimum of x's d counters. With w = ⌈e/ε⌉ and d = ⌈ln(1/δ)⌉, the true count ≤ estimate ≤ true count + ε·N with probability 1 − δ, and the sketch never underestimates.

**Variants.**
- **Conservative update** [5] raises only the counters below the new minimum estimate, which reduces overestimation.
- **A top-k tracker** keeps the 10 cards with the largest estimates.

**Streaming use.** We count alerts per `card1` with w ∈ {32, …, 1,024}, d ∈ {2, 4} and both update rules, against an exact dictionary.

**Distributed version.** Count-Min is mergeable [19]: the counter-wise sum of sketches with the same width, depth and hash functions is exactly the sketch of their combined input. On Spark, each partition builds a local sketch (`mapPartitions`), and the local sketches are summed with a tree reduction (`treeReduce`).
- **Communication:** each task sends one fixed w·d table. Spark's exact `groupBy(key).count()` instead shuffles one partial count per distinct key per partition.
- **Exactness:** merging is exact for standard update only. Conservative update depends on arrival order, so merged conservative sketches differ from a sequential sketch.

### 4.5 Scalability design

At 590,540 rows the data fits on one machine, so we define "scaling up" as measuring how cost grows along four axes. These are the questions to answer before moving to larger data or a cluster:
- **Data volume:** 25%, 50% and 100% of the training split, and the split replicated 2× and 4× (1.42 million rows). Replication keeps the distribution fixed, so it isolates volume. It adds no information and is used for cost only.
- **Parallelism:** 1, 2, 4, 6 and 8 local cores; speedup T(1)/T(n).
- **Partitioning:** 2 to 128 input partitions at 6 cores. Partitions are Spark's unit of parallel work and set the number of tasks per stage.
- **Feature dimensionality:** 30, 138 and 318 inputs.

Each axis varies alone, from the default of medium features, `local[6]`, 32 partitions and 1× data, using each model's default hyperparameters.

---

## 5. Implementation

**Languages and libraries.** Python 3.13 with PySpark 4.0.5 (Spark SQL for data preparation; MLlib for imputation, encoding, logistic regression and GBT), scikit-learn for evaluation metrics, NumPy, and matplotlib for figures.

**What the group developed.** All pipeline and experiment code, including the chronological split and data audit, model-selection and evaluation logic, the scalability harness, the stream replay, and all three streaming algorithms: DGIM, Count-Min (standard and conservative update, top-k tracking), and the distributed Count-Min with its merge operation. No streaming or sketching library is used. Existing libraries provide only the classifiers, feature transformers, metrics and plotting.

**Table 2.** Software architecture.

| Module | Responsibility |
| --- | --- |
| `src/data/data_preprocessing.py` | Validation, audit, join, chronological split, Spark session setup |
| `src/models/evaluate_models.py` | Feature sets, class weights, validation grid, test evaluation, thresholds |
| `src/experiments/scalability.py` | Scalability runs, each in a fresh process and JVM, with a memory sampler |
| `src/streaming/score_stream.py` | Trains the stream models, freezes thresholds, scores the test period in time order |
| `src/streaming/dgim.py` | `DGIM`, `ExactWindowCounter` |
| `src/streaming/count_min.py` | `CountMinSketch` (with `merge`), `ExactCounter`, `TopKTracker` |
| `src/streaming/distributed_count_min.py` | Per-partition sketches merged with `treeReduce`; comparison with exact `groupBy` counting |
| `src/streaming/stream_simulation.py` | Replays the alert stream through DGIM and Count-Min |
| `src/streaming/plot_streaming.py`, `src/experiments/plot_results.py` | Figures |
| `tests/` | 14 unit tests |

**Data structures.**
- **DGIM** keeps one double-ended queue of timestamps per bucket size, oldest on the left. New buckets append on the right, merges pop from the left, and the oldest bucket is always at the left of the largest size. A running total gives O(1) full-window queries.
- **The exact window counter** is a `bytearray` ring buffer.
- **Count-Min** stores its table as d Python lists of w integers.

**Design decisions.**
- **Score once, replay many times.** The Spark job writes the scored test stream once, so streaming experiments run in seconds without retraining.
- **Isolated scalability runs.** Each run gets its own process and JVM (4 GB heap), so peak memory belongs to that run. Data is cached before timing, so only `fit` is timed.
- **Crash-safe results.** Each result row is appended to a CSV as soon as it is produced, so a crash never loses finished runs.

**Testing.** Fourteen unit tests check that:
- the exact counter matches brute force;
- DGIM stays within 1/r on random and bursty streams, for full windows and sub-windows;
- DGIM's bucket invariants hold after every update, and its bucket count grows logarithmically;
- Count-Min never underestimates and respects its ε·N bound for all but a δ fraction of keys, and conservative update is never worse;
- the top-k tracker finds the true heavy hitters;
- merging uneven partitions, including an empty one, reproduces the sequential sketch exactly.

At runtime, the distributed experiment also checks that the sketch built on Spark is identical to a sequential one.

**Reproducibility.** The README and `docs/` give the commands for every stage (Appendix B). All results and figures in this report are generated by scripts from the files in `results/`.

---

## 6. Experimental Design

**Environment.** One Apple M1 laptop (8 cores: 4 performance and 4 efficiency; 8 GB memory), macOS, Python 3.13.3, PySpark 4.0.5 in local mode, OpenJDK 17. Local mode runs Spark's task scheduler and partitioned execution with threads in one JVM. It reproduces Spark's parallel-execution behaviour but not the network shuffle costs of a real cluster.

**Detection experiments.**
- **Validation grid:** 20 runs. Each model is trained on each feature set, with and without class weights, at default hyperparameters (logistic regression regularization 0.01; GBT depth 5 with 50 trees). On the large set we also vary logistic regression regularization (0.001, 0.01, 0.1) and GBT shape (depth 5 or 7 with 50 trees; depth 5 with 100 trees).
- **Metrics:** average precision (AP) is the primary metric [9], with ROC-AUC alongside. At each threshold we report precision, recall, F1, accuracy, alert rate and the confusion matrix.

**Scalability experiments.**
- 80 runs: 4 experiments × 2 models × 2 repeats, reporting medians.
- Metrics: training time; training and scoring throughput (scoring over the 118,108 test rows, computed in Spark without collecting results); and peak resident memory of the Spark JVM, sampled every 0.2 s.
- **Noise:** the default configuration appears in all four experiments. Its eight GBT runs range from 54 s to 99 s (coefficient of variation 23%; 14% for logistic regression), while back-to-back repeats differ by 6% (median). Conditions drifted over the roughly two-hour session, so we compare configurations only within an experiment.

**Streaming experiments.**
- **Stream:** the 118,108 test transactions in time order (3.44% fraud). Alerts come from small-feature models trained on the training split, with the top-5% validation threshold. These were the models available when the streaming component was built. DGIM and Count-Min are compared with exact counting on the same alerts, so their conclusions do not depend on which classifier produced the alerts.
- **DGIM:** for every N and r, error is measured on every full window (98,109 to 117,109 windows per configuration). We also measure **alarm agreement**: an alarm fires when a window holds more than 7.5% alerts (1.5× the budget), and we report the precision and recall of DGIM's alarms against the exact counter's.
- **Count-Min:** overestimates per card, the fraction of cards exceeding the ε·N bound, top-10 recall, and memory. Memory uses 32-bit counters; the exact dictionary is counted at 64 bits per entry, a lower bound.
- **Distributed Count-Min:** counts per `card1` over all 590,540 transactions (13,553 distinct cards), replicated 1×, 4× and 16× (up to 9.4 million rows), with 6, 24 and 96 partitions, using a 2,048 × 4 sketch.

---

## 7. Results

### 7.1 Detection performance (RQ1)

**Table 3.** Validation AP at default hyperparameters (full grid in Appendix A).

| Feature set (inputs) | LR | LR, balanced | GBT | GBT, balanced | LR train | GBT train |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small (30) | 0.143 | 0.141 | 0.409 | 0.408 | 9–15 s | 72–73 s |
| Medium (138) | 0.194 | 0.194 | 0.502 | 0.519 | 18–29 s | 106–110 s |
| Large (318) | 0.376 | 0.363 | 0.506 | 0.510 | 51–61 s | 161–166 s |

Tuning on the large set gave the selected configurations:
- **Logistic regression:** regularization 0.001, validation AP 0.386.
- **GBT:** depth 7, 50 trees, no class weights, validation AP 0.542, trained in 228 s.

**Table 4.** Test results of the selected models. Thresholds are fixed on validation.

| Model | AP | ROC-AUC | Threshold | Alert rate | Precision | Recall | F1 | Accuracy |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.034 | 0.500 | — | 0% | — | 0.000 | 0.000 | **0.966** |
| Logistic regression | 0.155 | 0.807 | 5% budget | 6.14% | 0.212 | 0.378 | 0.271 | 0.930 |
| | | | best F1 | 4.37% | 0.240 | 0.305 | 0.269 | |
| GBT | **0.414** | **0.864** | 5% budget | 6.16% | 0.281 | **0.503** | 0.361 | 0.939 |
| | | | best F1 | 3.77% | **0.383** | 0.420 | **0.400** | |

At the 5% budget, GBT finds 2,046 of 4,064 fraud cases with 5,233 false alerts; logistic regression finds 1,536 with 5,719. The most important GBT features are the count columns `C1`, `C13` and `C14`, then `TransactionAmt` and the card and address codes. Only one V column (`V45`) ranks in the top 20.

![Figure 1. Test precision-recall curves.](../results/models/fig_test_pr_curves.png)

### 7.2 Scalability (RQ2)

**Table 5.** Median training time in seconds. Each block varies one setting from the default (medium features, `local[6]`, 32 partitions, 1× data).

| Data volume | 25% | 50% | 100% | 2× | 4× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rows | 88,561 | 177,452 | 354,324 | 708,648 | 1,417,296 |
| Logistic regression | 10.9 | 18.3 | 17.8 | 35.0 | 55.0 |
| GBT | 43.6 | 64.3 | 89.1 | 107.3 | 229.3 |

| Cores | 1 | 2 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression (speedup) | 34.7 (1.0×) | 20.6 (1.7×) | 18.3 (1.9×) | 19.9 (1.7×) | 15.3 (2.3×) |
| GBT (speedup) | 203.3 (1.0×) | 122.8 (1.7×) | 82.0 (2.5×) | 81.3 (2.5×) | 60.6 (3.4×) |

| Partitions | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 13.8 | **10.5** | 12.9 | 13.5 | 15.2 | 18.9 | 23.4 |
| GBT | 46.5 | **30.8** | 36.8 | 43.6 | 56.5 | 103.1 | 171.7 |

| Features (inputs) | 30 | 138 | 318 |
| --- | ---: | ---: | ---: |
| LR train / scoring throughput / peak memory | 8.6 s / 177k rows/s / 1.29 GB | 14.9 s / 108k / 1.72 GB | 53.9 s / 27k / 1.97 GB |
| GBT train / scoring throughput / peak memory | 48.4 s / 98k rows/s / 1.80 GB | 59.2 s / 67k / 1.89 GB | 130.9 s / 29k / 2.04 GB |

![Figure 2. Training time vs data size.](../results/scalability/fig_data_size.png)

![Figure 3. Parallel speedup.](../results/scalability/fig_cores.png)

![Figure 4. Training time vs partition count.](../results/scalability/fig_partitions.png)

### 7.3 DGIM vs exact counting (RQ3)

The stream models flag 4,616 test transactions (logistic regression, 3.91%) and 6,533 (GBT, 5.53%). The small-feature models score test AP 0.137 and 0.327.

**Table 6.** DGIM on the GBT alert stream (all configurations in Appendix A). Logistic regression results are within one percentage point of mean error.

| N | r | Bound | Mean error | Max error | DGIM bits | Exact bits | DGIM / exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 2 | 0.50 | 0.111 | 0.460 | 224 | 1,010 | 22.2% |
| 1,000 | 5 | 0.20 | 0.042 | 0.125 | 448 | 1,010 | 44.4% |
| 5,000 | 2 | 0.50 | 0.113 | 0.374 | 306 | 5,013 | 6.1% |
| 5,000 | 5 | 0.20 | 0.037 | 0.121 | 663 | 5,013 | 13.2% |
| 20,000 | 2 | 0.50 | 0.114 | 0.415 | 380 | 20,015 | 1.9% |
| 20,000 | 5 | 0.20 | 0.035 | 0.110 | 817 | 20,015 | 4.1% |

**Table 7.** DGIM alarm agreement with exact counting on the GBT stream, shown as precision / recall.

| N | Exact alarm windows | r = 2 | r = 3 | r = 5 |
| ---: | ---: | --- | --- | --- |
| 1,000 | 11,647 | 0.75 / 0.82 | 0.83 / 0.92 | 0.89 / 0.86 |
| 5,000 | 7,313 | 0.85 / 0.99 | 0.96 / 0.99 | 0.95 / 1.00 |
| 20,000 | 20,164 | 0.97 / 0.99 | 1.00 / 0.93 | 1.00 / 0.98 |

Median update time is 223 ns per transaction for DGIM and 143 ns for the ring buffer.

![Figure 5. DGIM error and memory against window size (GBT stream).](../results/streaming/fig_dgim_error_vs_memory.png)

![Figure 6. Alerts among the last 5,000 transactions: exact count vs DGIM.](../results/streaming/fig_dgim_timeline.png)

### 7.4 Count-Min Sketch

**Table 8.** Alerts per card on the GBT stream (6,533 alerts on 926 cards), depth 4.

| Width | Update | Memory (bits) | Mean overestimate | Max | Top-10 recall |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | standard | 8,192 | 37.4 | 144 | 0.9 |
| 64 | conservative | 8,192 | 20.5 | 79 | 1.0 |
| 256 | standard | 32,768 | 3.9 | 29 | 0.9 |
| 256 | conservative | 32,768 | 1.8 | 19 | 1.0 |
| 1,024 | conservative | 131,072 | 0.04 | 3 | 1.0 |
| Exact dictionary | — | 59,264 | 0 | 0 | 1.0 |

No card exceeded the ε·N bound in any configuration. Median update times were 869 ns for standard update, 1,301 ns for conservative update, and 130 ns for the dictionary.

![Figure 7. Count-Min overestimate against memory.](../results/streaming/fig_count_min_error_vs_memory.png)

**Distributed Count-Min.** The sketch built on Spark was identical, counter for counter, to a sequential sketch of all 590,540 transactions. It recovered the top-10 cards in every run, with a mean overestimate of 31.6 per card at 1× (bound ε·N = 784).

**Table 9.** Distributed sketch vs exact `groupBy` count (full table in Appendix A).

| Rows | Partitions | Exact time | Sketch time | Exact shuffle | Sketch transfer |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 590,540 | 6 | 0.34 s | 0.44 s | 0.80 MB | 0.39 MB |
| 590,540 | 96 | 0.28 s | 0.67 s | 2.96 MB | 6.29 MB |
| 9,448,640 | 6 | 0.40 s | 5.31 s | 1.26 MB | 0.39 MB |
| 9,448,640 | 96 | 0.73 s | 7.35 s | 11.47 MB | 6.29 MB |

---

## 8. Analysis and Discussion

### 8.1 Detection

**Accuracy is the wrong metric.** The baseline is the most accurate model (96.6%) and catches no fraud. Each false alert costs the real models accuracy, yet GBT catches half of all fraud within the budget.

**GBT clearly beats logistic regression.** Its test AP is 2.7× that of logistic regression and 12× the baseline's, and it keeps about 85% precision up to 20% recall (Figure 1). The fraud signal lies in nonlinear interactions between columns, such as count features whose effect depends on product and card type. Trees capture these, and a linear model cannot.

**Feature selection matters more than tuning or weighting.**
- Moving GBT from the small to the medium set adds about 0.10 validation AP; tuning adds 0.04.
- The medium set reaches 96% of the best GBT validation AP with 43% of the inputs and less than half the training time of the best large-set configuration.
- Logistic regression benefits most from the V columns, which contain pre-engineered nonlinear transformations it cannot learn itself.
- Balanced class weights changed AP by at most ±0.017. Ranking metrics are insensitive to reweighting, and our thresholds are chosen on validation anyway. Weighting would matter only for a fixed 0.5 cutoff.

**Drift between periods.** Test AP is lower than validation AP: GBT 0.542 → 0.414 and logistic regression 0.386 → 0.155, while the small-feature logistic regression is stable (0.143 → 0.137).
- **Part of the drop is mechanical.** Validation has more fraud (3.90% vs 3.44%), and AP scales with the fraud rate.
- **The rest is drift** [18] over the roughly six weeks between the two periods. It hits the 318-input linear model hardest.
- **Alert rates drift too.** Thresholds that flag 5% of validation flag 6.1–6.2% of test.

A deployed system therefore needs periodic retraining and recalibration, and live monitoring of the alert rate, which is the role of the streaming layer.

### 8.2 Scalability

**Cost grows at most linearly with data.** Sixteen times more rows took 5.0× (logistic regression) and 5.3× (GBT) longer. Throughput rises with size (GBT: 4.0k → 6.2k rows/s from 1× to 4×) because fixed per-job costs are spread over more rows: scheduling, and the per-iteration synchronization of L-BFGS and of tree building. From 2× to 4×, GBT time doubles, so it has reached its linear regime, consistent with one pass over the rows per tree level. Peak memory rose only from 1.6 to 1.9 GB at 4×, thanks to Spark's compressed columnar cache.

**Parallel speedup is limited.** On 8 cores, speedup is 3.4× for GBT and 2.3× for logistic regression. By Amdahl's law, that implies about 20% and 36% effectively serial work. Logistic regression is more serial because each L-BFGS iteration ends with an update on the driver. The M1 has only 4 performance cores, and the flat speedup from 4 to 6 cores is consistent with extra tasks landing on slower efficiency cores. The step from 6 to 8 cores is within the measurement drift.

**Partitioning is the most important setting.** GBT trains in 31 s with 4 partitions and 172 s with 128 (5.6× slower). The 32-partition default inherited from the original scripts is 1.8× slower than the best.
- **Too many partitions:** each tree level is a Spark stage with one task per partition, and each task returns split statistics for every feature. Scheduling and merge costs grow with the partition count, over 50 trees × several levels.
- **Too few partitions:** with 2 partitions, cores sit idle.
- **The optimum (4) equals the number of performance cores.** Each stage waits for its slowest task, so tasks on efficiency cores become stragglers.

The practical rule is about one partition per fast core, or a few per core on a cluster.

**Features are the costliest axis per unit of benefit.** Going from 30 to 318 inputs raises training time 6.3× (logistic regression) and 2.7× (GBT), and cuts scoring throughput by 70–85%. GBT's large per-stage overhead dilutes its per-feature cost. For GBT, the medium set is the best accuracy–cost trade-off.

**Projection.** At 100× the training data (35 million rows), linear extrapolation gives about 1.5–2 hours per GBT fit, and the data would exceed this laptop's memory. The code runs on a cluster by changing only the Spark master URL. At that scale, partitions should be sized per core, and network shuffle would add to the per-stage overhead that the partition experiment exposes.

### 8.3 Streaming: DGIM and Count-Min

**DGIM accuracy depends on r, not N, and stays well inside the theoretical bound.** Mean error is about 11%, 7% and 4% for r = 2, 3 and 5 at every N (Figure 5). The maximum (46%, 23%, 13%) never exceeds 1/r. Typical error is about a fifth of the bound, because the worst case needs the oldest bucket to lie almost entirely outside the window.

**DGIM's memory advantage grows with N.** At N = 1,000, DGIM with r = 5 uses 44% of the exact counter's memory, barely worth approximating. At N = 20,000 it uses 4.1% with 3.5% error. Raising r from 2 to 5 doubles memory and cuts error by two thirds, a tunable trade-off. The advantage matters when monitoring many streams, or windows of millions of transactions.

**Alarm decisions are what matter operationally.** DGIM and exact alarms disagree only when the true count is near the alarm level. Larger windows smooth the count, so it spends less time near the level, and for N ≥ 5,000 with r ≥ 3 agreement is at least 0.93. Short windows need a larger r: at N = 1,000 with r = 2, agreement drops to 0.75 / 0.82.

**Case study: an alert burst that is not fraud** (Figure 6, bottom). Around stream positions 87,000–93,000, GBT alerts in the last 5,000 rise from a typical 240 to 1,122. The exact counter, DGIM r = 2 (1,062) and DGIM r = 5 (1,158) all show the spike. Yet true fraud in the window is 118, below the median of 165. One card (`card1 = 15775`) produced 717 of the 988 alerts. DGIM detects that the alert rate has left the budget, and Count-Min's top-k tracker names the card, so an analyst can handle one entity instead of 988 alerts. Logistic regression shows no such spike, so this is a GBT-specific failure on one card.

**Count-Min finds heavy hitters cheaply, but exact counting is competitive at this scale.**
- Conservative update halves the overestimate at equal memory.
- The top-10 alerted cards are recovered from 8 Kbit, 7× less than the exact dictionary, even though individual counts are off by about 20.
- However, only 926 cards are ever flagged, so the exact dictionary costs just 59 Kbit, and matching its per-card accuracy needs comparable memory.

The sketch's fixed memory pays off at high cardinality (millions of cards, or composite card × device × email keys), not here.

**The distributed sketch is exact, but slower than exact counting here.** Merging was verified to be exact. The sketch's communication is fixed at 64 KB per partition, while the exact shuffle grew 3.9× as data grew 16× (96 partitions). The sketch sends less only when partitions hold more than about 4,000 distinct keys: 3.2× less traffic at 16× with 6 partitions, but 2.1× more at 1× with 96. Exact `groupBy` is also 1.1–13× faster, partly because it runs as generated JVM code while the sketch hashes in Python. With width 2,048 and 13,553 cards, rare cards are heavily overestimated (12.5× on average). Exact distributed counting is the better choice at this cardinality. The sketch suits key spaces too large to shuffle or hold.

**The monitoring layer is cheap.** DGIM (about 4 million updates per second) and Count-Min (0.8–1.2 million) are far faster than model scoring (46,000–97,000 transactions per second), so they are not a bottleneck even in interpreted Python.

### 8.4 Limitations

- **Single machine.** All experiments ran on one laptop in local mode, so cluster network costs are not measured, and timing drifted up to 23% across the session.
- **Replicated data.** Replication tests cost, not learning from genuinely more data.
- **Stream models.** The streaming experiments use the small-feature models, not the best ones.
- **Replayed stream.** The stream is a replay with count-based windows, not a live feed with time-based windows.
- **Memory measurement.** Memory figures for the streaming structures are theoretical bit counts, and the JVM peak memory reflects heap growth policy as well as data.
- **Anonymized data.** Features are anonymized, `card1` is not a unique card ID, and labels follow the provider's chargeback-based definition.

---

## 9. Conclusions and Future Work

**RQ1 (detection).** Gradient-boosted trees detect fraud far better than logistic regression and the baseline: test AP 0.414, 50% of fraud caught within a 5% review budget, and 38% precision at the best-F1 threshold. Accuracy is misleading at a 3.4% fraud rate. Feature selection outweighed tuning and class weighting. Performance drops between periods, showing that retraining and monitoring are needed.

**RQ2 (scalability).** Spark training cost grows at most linearly with data volume, and memory stays modest at 4× the data. Parallel speedup is 2.3–3.4× on 8 cores, limited by serial work and the M1's mix of core types. The partition count is the most important setting, worth 5.6× for GBT. Feature dimensionality has a steep cost, and the medium feature set gives the best trade-off.

**RQ3 (DGIM).** DGIM estimates alert counts with error governed by r (about 11% at r = 2, 4% at r = 5), always within the 1/r bound, using as little as 2–4% of the exact counter's memory at N = 20,000. It reproduces exact alarm decisions for windows of 5,000 or more. Its memory advantage grows with window size and number of streams, so it pays off at production scale, not for single small windows.

**Contributions.** The project delivers:
- a leakage-free, reproducible Spark pipeline;
- systematic detection and scalability experiments;
- our own tested implementations of DGIM, Count-Min (including conservative update, top-k tracking, and a distributed version on Spark that is exactly equal to the sequential sketch);
- a demonstration that DGIM and Count-Min together detect and explain a false-alarm burst.

**Future work.**
- Run on a multi-node cluster to measure network shuffle costs.
- Use time-based windows and Spark Structured Streaming over a live source.
- Monitor one DGIM per merchant or region, to show the multi-stream memory benefit.
- Use high-cardinality composite keys for Count-Min.
- Run the streaming layer on the best models.
- Detect drift with automatic retraining.

---

## 10. Individual Contributions

| Student | Contribution |
| --- | --- |
| Awari-Yusuf Moshood | Streaming simulation and stream scoring; DGIM and exact sliding-window counting; Count-Min Sketch with conservative update, top-k tracking and distributed Spark version; unit tests; model-evaluation pipeline (feature sets, class weighting, tuning, test evaluation); scalability experiment harness and analysis; report integration |
| Oluwatosin Okuwobi | [to be completed by the group] |
| Xingxu Liu | Repository setup; data loading, validation and audit; chronological split and preprocessing; initial baseline, logistic regression and GBT scripts; preprocessing documentation |
| Ying Tao | [to be completed by the group] |

---

## References

[1] IEEE Computational Intelligence Society and Vesta Corporation. *IEEE-CIS Fraud Detection*. Kaggle, 2019. https://www.kaggle.com/competitions/ieee-fraud-detection/data

[2] M. Datar, A. Gionis, P. Indyk, R. Motwani. "Maintaining Stream Statistics over Sliding Windows." *SIAM Journal on Computing*, 31(6):1794–1813, 2002.

[3] J. Leskovec, A. Rajaraman, J. D. Ullman. *Mining of Massive Datasets*, 3rd ed. Cambridge University Press, 2020. Chapter 4.

[4] G. Cormode, S. Muthukrishnan. "An Improved Data Stream Summary: The Count-Min Sketch and its Applications." *Journal of Algorithms*, 55(1):58–75, 2005.

[5] C. Estan, G. Varghese. "New Directions in Traffic Measurement and Accounting." *Proc. ACM SIGCOMM*, 2002.

[6] A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, G. Bontempi. "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy." *IEEE Transactions on Neural Networks and Learning Systems*, 29(8):3784–3797, 2018.

[7] A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. "Calibrating Probability with Undersampling for Unbalanced Classification." *IEEE Symposium Series on Computational Intelligence*, 2015.

[8] H. He, E. A. Garcia. "Learning from Imbalanced Data." *IEEE Transactions on Knowledge and Data Engineering*, 21(9):1263–1284, 2009.

[9] T. Saito, M. Rehmsmeier. "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLOS ONE*, 10(3):e0118432, 2015.

[10] J. H. Friedman. "Greedy Function Approximation: A Gradient Boosting Machine." *Annals of Statistics*, 29(5):1189–1232, 2001.

[11] M. Zaharia et al. "Apache Spark: A Unified Engine for Big Data Processing." *Communications of the ACM*, 59(11):56–65, 2016.

[12] X. Meng et al. "MLlib: Machine Learning in Apache Spark." *Journal of Machine Learning Research*, 17(34):1–7, 2016.

[13] Apache Software Foundation. *Classification and Regression — Spark MLlib*. https://spark.apache.org/docs/latest/ml-classification-regression.html

[14] T. Chen, C. Guestrin. "XGBoost: A Scalable Tree Boosting System." *Proc. ACM SIGKDD*, 785–794, 2016.

[15] G. Ke et al. "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *Advances in Neural Information Processing Systems 30*, 2017.

[16] R. J. Bolton, D. J. Hand. "Statistical Fraud Detection: A Review." *Statistical Science*, 17(3):235–255, 2002.

[17] F. Carcillo, A. Dal Pozzolo, Y.-A. Le Borgne, O. Caelen, Y. Mazzer, G. Bontempi. "SCARFF: A Scalable Framework for Streaming Credit Card Fraud Detection with Spark." *Information Fusion*, 41:182–194, 2018.

[18] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, A. Bouchachia. "A Survey on Concept Drift Adaptation." *ACM Computing Surveys*, 46(4):44, 2014.

[19] P. K. Agarwal, G. Cormode, Z. Huang, J. M. Phillips, Z. Wei, K. Yi. "Mergeable Summaries." *ACM Transactions on Database Systems*, 38(4):26, 2013.

---

## Appendix A. Additional Results

**Table A1.** Full validation grid (`results/models/validation_runs.csv`).

| Model | Features | Weights | Hyperparameters | Train time | Validation AP | ROC-AUC |
| --- | --- | --- | --- | ---: | ---: | ---: |
| LR | small | none | reg 0.01 | 14.8 s | 0.143 | 0.798 |
| LR | small | balanced | reg 0.01 | 8.6 s | 0.141 | 0.800 |
| LR | medium | none | reg 0.01 | 29.1 s | 0.194 | 0.822 |
| LR | medium | balanced | reg 0.01 | 17.9 s | 0.194 | 0.828 |
| LR | large | none | reg 0.001 | 73.9 s | **0.386** | 0.849 |
| LR | large | none | reg 0.01 | 61.3 s | 0.376 | 0.847 |
| LR | large | none | reg 0.1 | 53.9 s | 0.331 | 0.831 |
| LR | large | balanced | reg 0.001 | 52.8 s | 0.374 | 0.852 |
| LR | large | balanced | reg 0.01 | 51.2 s | 0.363 | 0.852 |
| LR | large | balanced | reg 0.1 | 46.7 s | 0.327 | 0.847 |
| GBT | small | none | depth 5, 50 trees | 73.3 s | 0.409 | 0.849 |
| GBT | small | balanced | depth 5, 50 trees | 72.2 s | 0.408 | 0.855 |
| GBT | medium | none | depth 5, 50 trees | 106.1 s | 0.502 | 0.881 |
| GBT | medium | balanced | depth 5, 50 trees | 109.9 s | 0.519 | 0.899 |
| GBT | large | none | depth 5, 50 trees | 166.5 s | 0.506 | 0.881 |
| GBT | large | none | depth 7, 50 trees | 227.7 s | **0.542** | 0.893 |
| GBT | large | none | depth 5, 100 trees | 307.3 s | 0.530 | 0.890 |
| GBT | large | balanced | depth 5, 50 trees | 161.3 s | 0.510 | 0.898 |
| GBT | large | balanced | depth 7, 50 trees | 321.7 s | 0.519 | 0.898 |
| GBT | large | balanced | depth 5, 100 trees | 237.8 s | 0.524 | 0.902 |

**Table A2.** DGIM on the GBT stream, all configurations (`results/streaming/dgim_results.csv`).

| N | r | Mean error | p95 error | Max error | Mean abs. error | Max buckets | DGIM bits | DGIM / exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 2 | 0.111 | 0.235 | 0.460 | 6.0 | 16 | 224 | 22.2% |
| 1,000 | 3 | 0.068 | 0.149 | 0.234 | 3.7 | 22 | 308 | 30.5% |
| 1,000 | 5 | 0.042 | 0.089 | 0.125 | 2.3 | 32 | 448 | 44.4% |
| 5,000 | 2 | 0.113 | 0.235 | 0.374 | 30.8 | 18 | 306 | 6.1% |
| 5,000 | 3 | 0.068 | 0.141 | 0.217 | 17.9 | 26 | 442 | 8.8% |
| 5,000 | 5 | 0.037 | 0.078 | 0.121 | 9.9 | 39 | 663 | 13.2% |
| 20,000 | 2 | 0.114 | 0.238 | 0.415 | 131.9 | 20 | 380 | 1.9% |
| 20,000 | 3 | 0.070 | 0.136 | 0.207 | 79.3 | 28 | 532 | 2.7% |
| 20,000 | 5 | 0.035 | 0.070 | 0.110 | 39.6 | 43 | 817 | 4.1% |

On the logistic regression stream, the exact count exceeds the alarm level only for N = 1,000 (2,255 windows). There, DGIM's alarm precision / recall is 0.51 / 0.60 (r = 2), 0.82 / 0.87 (r = 3) and 0.85 / 0.67 (r = 5).

**Table A3.** Distributed Count-Min vs exact `groupBy`, all runs (`results/streaming/distributed_count_min.csv`).

| Rows | Partitions | Exact time | Sketch time | Sketch throughput | Exact shuffle | Sketch transfer |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 590,540 | 6 | 0.34 s | 0.44 s | 1.35 M rows/s | 0.80 MB | 0.39 MB |
| 590,540 | 24 | 0.39 s | 0.43 s | 1.36 M rows/s | 1.68 MB | 1.57 MB |
| 590,540 | 96 | 0.28 s | 0.67 s | 0.88 M rows/s | 2.96 MB | 6.29 MB |
| 2,362,160 | 6 | 0.16 s | 1.43 s | 1.65 M rows/s | 1.07 MB | 0.39 MB |
| 2,362,160 | 24 | 0.23 s | 1.36 s | 1.74 M rows/s | 2.70 MB | 1.57 MB |
| 2,362,160 | 96 | 0.43 s | 1.60 s | 1.48 M rows/s | 6.31 MB | 6.29 MB |
| 9,448,640 | 6 | 0.40 s | 5.31 s | 1.78 M rows/s | 1.26 MB | 0.39 MB |
| 9,448,640 | 24 | 0.81 s | 6.41 s | 1.47 M rows/s | 4.28 MB | 1.57 MB |
| 9,448,640 | 96 | 0.73 s | 7.35 s | 1.28 M rows/s | 11.47 MB | 6.29 MB |

Additional figures: `results/models/fig_feature_sets.png` (validation AP by feature set and weighting) and `results/scalability/fig_features.png` (training time and memory by feature count).

## Appendix B. Reproducing the Experiments

Requirements: Python 3.13, JDK 17, `pip install -r requirements.txt`, and the processed split CSVs extracted under `data/processed/` (see `README.md`).

```
python -m src.data.data_preprocessing                 # validate, join, split (optional: outputs are provided)
python -m unittest discover -s tests -t .             # 14 unit tests
python -m src.models.evaluate_models                  # detection experiments (~40 min)
python -m src.experiments.scalability                 # 80 scalability runs (~1 h 40 min)
python -m src.experiments.plot_results                # detection and scalability figures
python -m src.streaming.score_stream                  # stream models, thresholds, scored test stream
python -m src.streaming.stream_simulation             # DGIM and Count-Min experiments (~10 s)
python -m src.streaming.distributed_count_min         # distributed Count-Min experiment
python -m src.streaming.plot_streaming                # streaming figures
```

## Appendix C. Response to Proposal Feedback

| Feedback | Where addressed |
| --- | --- |
| Build components ourselves, not only library models; more course techniques | DGIM, Count-Min (conservative update, top-k) and distributed Count-Min written by the group (Sections 4.3–4.4, 5) |
| Justify DGIM on model-flagged counts | Section 4.3 (operational alert-rate signal); alarm agreement and burst case study (Sections 7.3, 8.3) |
| Leakage risk in the split | Chronological split; thresholds and preprocessing fitted without test data (Section 3.3) |
| Hardware and Spark setup | Section 6 |
| Dataset size on disk and limitations | Sections 3.1 and 3.5 |
| What "scaling up" means for a modest dataset | Section 4.5; replication up to 4× (training) and 16× (Count-Min) |
| Academic references | Section 2 and References [2]–[12], [14]–[19] |
| Schedule owners, integration and reporting | Section 10 |
