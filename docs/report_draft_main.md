# Final Report — Main Sections (Draft)

*Draft text for the report sections outside the streaming work. Streaming, DGIM and Count-Min sections are in `report_draft_streaming.md`. Numbers in [brackets] are placeholders to fill from `results/` once all experiments are finished.*

---

## 1. Introduction

**Application.** Card-not-present payment fraud costs customers, banks and payment providers billions of dollars a year. Payment processors score every transaction for fraud risk in real time, and a small team of analysts reviews the highest-risk transactions. Two constraints dominate the design of such a system: fraud is rare (a few percent of transactions or less), so a detector must be judged on how many fraud cases it finds among the alerts analysts can review, not on accuracy; and transactions arrive continuously at high volume, so the scoring and monitoring pipeline must scale and must summarize the stream in bounded memory.

**Problem.** We design and evaluate a scalable fraud-detection pipeline on the IEEE-CIS Fraud Detection dataset (590,540 labeled transactions, 3.5% fraud). The pipeline trains classifiers with Apache Spark, replays later transactions in time order as a simulated stream, and monitors the model's alerts with streaming algorithms from the course.

**Research questions.**
1. How effectively can machine learning models identify fraudulent transactions in a simulated transaction stream?
2. How do parallel processing, feature selection and increasing transaction workloads affect processing speed, memory usage and scalability?
3. How does DGIM compare with exact sliding-window counting in estimating the number of model-flagged transactions among the most recent N transactions, in terms of estimation error, memory usage and processing cost?

**Contributions.**
- A reproducible Spark pipeline with a chronological 60/20/20 split, so that every model is trained on the past and evaluated on the future, with no leakage of future information.
- A comparison of a majority-class baseline, logistic regression and gradient-boosted trees across three feature sets (12, 45 and 225 input columns including `has_identity`, expanding to 30, 138 and 318 model inputs), with and without class weighting, selected on validation and evaluated once on the test period.
- Scalability experiments on data volume (25% of the training data up to 4× replication), cores (1–8), partitions (2–128) and feature dimensionality, measuring training time, throughput, speedup and peak memory.
- Our own implementations of DGIM and the Count-Min Sketch, applied to the model's alert stream, with unit tests of their theoretical guarantees and an evaluation against exact baselines, including a case study in which the two summaries together detect and explain a false-alarm burst.

---

## 4. Dataset and Data Preparation

### 4.1 Source and format

The data is the IEEE-CIS Fraud Detection dataset, released on Kaggle in 2019 by the IEEE Computational Intelligence Society with real e-commerce transactions provided by the payment company Vesta [1]. We use the competition's training files, the only files with public labels:

| File | Size on disk | Rows | Columns | Columns with missing values |
| --- | ---: | ---: | ---: | ---: |
| `train_transaction.csv` | 683.4 MB | 590,540 | 394 | 374 |
| `train_identity.csv` | 26.5 MB | 144,233 | 41 | 38 |

Both are UTF-8 CSV files with a header row (58 MB compressed). They are joined on `TransactionID`. The target `isFraud` is 1 for 20,663 transactions (3.50%).

### 4.2 Features

| Group | Columns | Type | Description |
| --- | --- | --- | --- |
| Time | `TransactionDT` | integer | Seconds from an undisclosed reference time; spans 182 days. Used for ordering and splitting, not as a feature |
| Amount and product | `TransactionAmt`, `ProductCD` | numeric, categorical | Payment amount and product code |
| Card | `card1`–`card6` | numeric codes, categorical | Card attributes (issuer, type, category); `card1` is a card-level identifier code but is not unique per card |
| Address and distance | `addr1`, `addr2`, `dist1`, `dist2` | numeric | Billing region and country codes; distances between addresses |
| Email | `P_emaildomain`, `R_emaildomain` | categorical | Purchaser and recipient email domains |
| Counts | `C1`–`C14` | numeric | Counts such as the number of addresses linked to the card; exact meaning masked |
| Time deltas | `D1`–`D15` | numeric | Days since previous events (e.g., previous transaction); meaning masked |
| Match flags | `M1`–`M9` | categorical (T/F) | Whether entered details match, e.g., name and address |
| Vesta features | `V1`–`V339` | numeric | Engineered by Vesta (ranks, counts, entity relations); fully anonymized |
| Identity | `id_01`–`id_38`, `DeviceType`, `DeviceInfo` | mixed | Network, browser and device information, available for only some transactions |

### 4.3 Data quality

- **Missing values are pervasive.** 374 of 394 transaction columns and 38 of 41 identity columns contain missing values. 174 transaction columns are more than 50% missing. `dist2` is 94% missing, and `D6`–`D9`, `D12`–`D14` are 87–93% missing. The V columns come in blocks that share the same missingness pattern (about 0%, 13–15%, 29%, 47%, 76–78% or 86% missing), which suggests each block comes from a different data source.
- **Identity information is sparse.** Only 144,233 transactions (24.4%) have an identity record. A left join keeps every transaction, and a `has_identity` flag records whether a match exists.
- **No duplicates or invalid keys.** The audit found no missing or repeated `TransactionID`s in either table, and every transaction has a timestamp and a valid binary label.
- **Class imbalance.** 3.50% fraud overall. A model that never predicts fraud scores 96.5% accuracy, which is why we evaluate with average precision, precision, recall and F1 instead.

The column-level audit is saved in `results/data_audit/column_audit.csv`.

### 4.4 Cleaning and transformation

1. **Validation and join.** Both tables are checked for missing and repeated IDs; exact duplicates would be collapsed and conflicting duplicates stop the pipeline. A left join on `TransactionID` adds the identity columns and `has_identity`.
2. **Chronological split.** Transactions are ordered by `TransactionDT` and split at the 60% and 80% row positions; transactions sharing a boundary timestamp go to the later split. This replaces the random split in the proposal: a random split would let models learn from transactions that happen after the ones they are evaluated on, inflating results.

| Split | Time range (`TransactionDT`) | Rows | Fraud rows | Fraud rate | Identity coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 86,400 – 8,745,772 | 354,324 | 11,988 | 3.38% | 27.5% |
| Validation | 8,745,798 – 12,192,842 | 118,108 | 4,611 | 3.90% | 19.6% |
| Test | 12,192,900 – 15,811,131 | 118,108 | 4,064 | 3.44% | 20.1% |

3. **Model inputs** (in the Spark ML pipeline, fitted on the training split only):
   - Numeric columns are cast to double and missing values replaced with the training median (`Imputer`).
   - Categorical columns are indexed (`StringIndexer`, with an extra index for unseen or missing values) and one-hot encoded.
   - All inputs are assembled into one feature vector (`VectorAssembler`).

   Because the imputer and encoders are fitted on training data only, no validation or test statistics leak into the model.

### 4.5 Feature sets (feature selection)

To study feature dimensionality (research question 2), we compare three nested feature sets. Selection is by missingness, using the audit, rather than by looking at the target, so it cannot overfit the validation data.

| Set | Numeric | Categorical | Vector size | Rule |
| --- | ---: | ---: | ---: | --- |
| Small | 6 | 5 | 30 | The original hand-picked set: `TransactionAmt`, `C1`, `C2`, `D1`, `dist1`, `V1`, `ProductCD`, `card4`, `card6`, `M4`, `DeviceType`, plus `has_identity` |
| Medium | 30 | 14 | 138 | All non-V transaction columns with ≤ 60% missing: amount, card, address, `dist1`, `C1`–`C14`, eight D columns, `ProductCD`, `card4`, `card6`, `P_emaildomain`, `DeviceType`, `M1`–`M9` |
| Large | 210 | 14 | 318 | Medium plus the 180 V columns with ≤ 50% missing |

The vector size is larger than the column count because each categorical column expands into one indicator per category.

### 4.6 Limitations and biases

- **Anonymized features.** The meaning of the C, D, M and V columns and of most identity columns is masked. This limits domain-driven feature engineering and makes model behaviour hard to interpret.
- **Labels only for the competition's training file.** The competition's test files (about 507,000 transactions) have no public labels, so all of our training, validation and test data comes from the 590,540 labeled transactions.
- **Label definition.** According to the data provider, a transaction is labeled fraud when a chargeback is reported. Later transactions linked to the same account, email or billing address are also labeled fraud for a period afterwards. Labels therefore describe entities as much as individual transactions, and some fraud may be unreported (labeled legitimate).
- **Single provider and period.** The data covers six months from one payment processor, with undisclosed geography. Fraud patterns change over time, and the fraud rate already moves between our splits (3.38%, 3.90%, 3.44%).
- **Modest scale.** At 710 MB and 590,540 rows the data fits on one machine. We therefore treat scalability experimentally: we measure how cost grows as we subsample and replicate the data and vary cores and partitions (Section [7]), rather than claiming the dataset itself requires a cluster.

---

## 5.1 Methodology — Classification Models

All models are Spark ML pipelines: the preprocessing stages from Section 4.4 followed by a classifier. Every stage is fitted on the training split only.

- **Majority-class baseline.** Always predicts "legitimate" and assigns every transaction the training fraud rate as its score. It shows what accuracy alone rewards when fraud is rare.
- **Logistic regression** (Spark MLlib, L2-regularized, binomial, 50 iterations, features standardized internally). A linear model with cheap training and scoring, which serves as the supervised baseline.
- **Gradient-boosted trees (GBT)** [4] (Spark MLlib, learning rate 0.1). An additive ensemble of shallow regression trees that captures nonlinear effects and feature interactions, such as the anonymized count and time-delta columns. Spark trains each tree in parallel across partitions by aggregating split statistics over binned feature values, so cost grows with rows × features × trees.

**Class imbalance.** We compare unweighted training with *balanced* class weights. Each class receives half of the total weight, so a fraud transaction weighs about 14.8 and a legitimate one about 0.52. We also handle imbalance at decision time through the alert threshold, described next.

**Decision thresholds.** A score becomes an alert at a threshold fixed on validation and never adjusted on test. We use two thresholds:
- **Review budget:** the score that flags the top 5% of validation transactions. This models a fixed analyst capacity, and it is also the threshold used in the streaming experiments.
- **Best F1:** the score that maximizes F1 on validation.

**Model selection.** For each model family, the configuration with the highest validation average precision is selected and then evaluated once on the test split.

## 7.1 Experimental Design — Detection Performance

**Grid.** Each model is trained with each feature set (small, medium, large), with and without class weights:
- Logistic regression uses regularization strength 0.01.
- GBT uses depth 5 and 50 trees.

On the large feature set, which turned out best for both models, we also vary:
- logistic regression regularization strength: 0.001, 0.01, 0.1;
- GBT depth and number of trees: depth 5 or 7 with 50 trees, and depth 5 with 100 trees.

This gives 20 validation runs in total.

**Metrics.**
- **Average precision (AP)**, the area under the precision-recall curve, is the primary metric. Unlike ROC-AUC, it reflects performance on the rare positive class [5].
- ROC-AUC is reported for completeness.
- At each threshold: precision, recall, F1, accuracy, the alert rate, and the confusion matrix.

## 8.1 Results — Detection Performance

**Table 1.** Validation average precision for the default hyperparameters (full grid in `results/models/validation_runs.csv`).

| Feature set (inputs) | LR, no weights | LR, balanced | GBT, no weights | GBT, balanced | LR train time | GBT train time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small (30) | 0.143 | 0.141 | 0.409 | 0.408 | 9–15 s | 72–73 s |
| Medium (138) | 0.194 | 0.194 | 0.502 | 0.519 | 18–29 s | 106–110 s |
| Large (318) | 0.376 | 0.363 | 0.506 | 0.510 | 51–61 s | 161–166 s |

Tuning on the large set raised validation AP to 0.386 for logistic regression (regularization 0.001, no weights) and 0.542 for GBT (depth 7, 50 trees, no weights, 228 s). These two configurations were selected.

**Table 2.** Test-split results of the selected models. Thresholds are fixed on validation.

| Model | Test AP | ROC-AUC | Threshold | Alert rate | Precision | Recall | F1 | Accuracy | TP / FP / FN |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Majority baseline | 0.034 | 0.500 | — | 0% | — | 0.000 | 0.000 | **0.966** | 0 / 0 / 4,064 |
| Logistic regression | 0.155 | 0.807 | 5% budget | 6.14% | 0.212 | 0.378 | 0.271 | 0.930 | 1,536 / 5,719 / 2,528 |
| | | | best F1 | 4.37% | 0.240 | 0.305 | 0.269 | | |
| GBT | **0.414** | **0.864** | 5% budget | 6.16% | 0.281 | **0.503** | 0.361 | 0.939 | 2,046 / 5,233 / 2,018 |
| | | | best F1 | 3.77% | **0.383** | 0.420 | **0.400** | | |

**Figure 1** (`results/models/fig_test_pr_curves.png`). Test precision-recall curves.
**Figure 2** (`results/models/fig_feature_sets.png`). Validation AP by feature set and class weighting.

**Table 3.** Top GBT feature importances (`results/models/gbt_feature_importance.csv`).

| Rank | Feature | Importance | Rank | Feature | Importance |
| ---: | --- | ---: | ---: | --- | ---: |
| 1 | C1 | 0.062 | 6 | C4 | 0.027 |
| 2 | C13 | 0.059 | 7 | card3 | 0.025 |
| 3 | C14 | 0.048 | 8 | addr1 | 0.025 |
| 4 | TransactionAmt | 0.033 | 9 | card2 | 0.022 |
| 5 | card1 | 0.030 | 10 | C11 | 0.020 |

## 9.1 Discussion — Detection Performance

**Accuracy is the wrong metric here.** The majority baseline has the highest accuracy (96.6%) and catches no fraud. Both models have *lower* accuracy, because each alert they raise on a legitimate transaction costs accuracy, yet GBT catches half of all fraud within the review budget. This is why the evaluation uses average precision and budget-based recall.

**GBT clearly outperforms logistic regression.** On test, GBT's AP (0.414) is 2.7 times that of logistic regression (0.155) and 12 times the baseline's (0.034). At the 5% review budget, GBT catches 50% of fraud against 38% for logistic regression. Where GBT is most confident it is very precise: about 85% precision between 5% and 20% recall (Figure 1). The fraud signal sits in nonlinear, interacting features, such as count features whose effect depends on the product and card type, which trees capture and a linear model cannot.

**Feature selection matters more than model tuning.** Going from the small to the medium feature set raises GBT's validation AP by about 0.10. Tuning adds 0.04. The most important features are the count (C) columns, the amount, and card and address codes (Table 3). Only one V column (V45) appears in the top 20. The medium set captures most of the signal: it reaches 96% of the large set's best validation AP for GBT with 43% of the inputs and about 35% less training time at the same hyperparameters. Logistic regression, by contrast, gains most from the large set. The V columns contain pre-engineered nonlinear transformations that a linear model cannot learn itself.

**Class weighting changes little.** Balanced weights moved validation AP by at most ±0.017 and raised ROC-AUC slightly in every case (by up to 0.019). AP and ROC-AUC depend only on how transactions are ranked. Reweighting mainly shifts the score scale and moves where the threshold falls, and our thresholds are already chosen on validation. Weighting would matter for a fixed 0.5 cutoff, which we do not use.

**Performance drops from validation to test, especially with many features.** Selected models lose AP on test: GBT 0.542 → 0.414, logistic regression 0.386 → 0.155. The small-feature logistic regression is stable (0.143 → 0.137). Part of the drop is mechanical: validation has a higher fraud rate (3.90% vs 3.44%), and AP scales with the fraud rate. The rest is temporal drift. Test transactions are about 6 weeks later than validation, and the relationships the 318-input linear model fitted have shifted. The same drift appears in alert rates: thresholds that flag 5% of validation flag about 6.1% of test for both models. A deployed system would therefore need periodic retraining and threshold recalibration, and live monitoring of the alert rate, which is what the streaming component (Section [5.x]) provides.

**Note on the streaming experiments.** The streaming experiments use the original small-feature models (test AP: GBT 0.327, logistic regression 0.137), because those were the models available when the streaming component was built. DGIM and Count-Min are evaluated against exact counting on the same alert stream, so their conclusions do not depend on which classifier produces the alerts.

---

## 5.2 Methodology — Scalability Experiments

At 590,540 rows the dataset fits on one machine, so "scaling up" cannot mean "the data no longer fits". We define it as measuring how cost grows along four axes. These are the questions a team would need answered before moving the pipeline to a larger dataset or a cluster:

1. **Data volume.** We train on 25%, 50% and 100% of the training split, and on the split replicated 2× and 4× (up to 1.42 million rows). Replication keeps the data distribution fixed and isolates the effect of volume on cost. It adds no new information, so it is used only for cost measurements, never for accuracy.
2. **Parallelism.** We run Spark with 1, 2, 4, 6 and 8 local cores on the full training split, and report speedup T(1)/T(n).
3. **Data partitioning.** We vary the input partition count from 2 to 128 at 6 cores. Partitions are Spark's unit of parallel work, so the count sets how many tasks each stage runs.
4. **Feature dimensionality.** We compare the small, medium and large feature sets (30, 138 and 318 model inputs).

Each axis is varied with the others held at the default: medium features, `local[6]`, 32 partitions, 1× data. Both models use their default hyperparameters (logistic regression with regularization 0.01; GBT with depth 5 and 50 trees).

## 7.2 Experimental Design — Scalability

**Isolation.** Each configuration runs in a fresh process with its own Spark JVM and a 4 GB driver heap, so that memory measurements belong to a single run. Input data is read and cached before timing starts, so the reported training time is the time of the `fit` call alone. Every configuration is repeated twice; we report the median.

**Metrics.**
- Training time (wall clock).
- Training throughput (rows per second).
- Scoring throughput on the 118,108-row test split, with every prediction computed in Spark and not collected to the driver.
- Peak resident memory of the Spark JVM, sampled every 0.2 s.

There are 80 runs in total (`results/scalability/scalability_runs.csv`).

**Measurement noise.** The default configuration appears in all four experiments, giving eight GBT runs. Their training times range from 54 s to 99 s (coefficient of variation 23%; 14% for logistic regression), while back-to-back repeats differ by only 6% (median). The variation is therefore drift over the roughly 2-hour session, from other activity on the laptop, not noise within a run. We compare configurations within an experiment, where the runs are adjacent in time, and treat differences under about 25% between experiments as inconclusive.

## 8.2 Results — Scalability

**Table 4.** Median training time in seconds (two repeats). Each block varies one setting from the default.

| Data volume | 25% | 50% | 100% | 2× | 4× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training rows | 88,561 | 177,452 | 354,324 | 708,648 | 1,417,296 |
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

| Feature set (inputs) | Small (30) | Medium (138) | Large (318) |
| --- | ---: | ---: | ---: |
| Logistic regression: train time / scoring throughput / peak memory | 8.6 s / 177k rows/s / 1.29 GB | 14.9 s / 108k / 1.72 GB | 53.9 s / 27k / 1.97 GB |
| GBT: train time / scoring throughput / peak memory | 48.4 s / 98k rows/s / 1.80 GB | 59.2 s / 67k / 1.89 GB | 130.9 s / 29k / 2.04 GB |

**Figures 3–6** (`results/scalability/`): `fig_data_size.png`, `fig_cores.png`, `fig_partitions.png`, `fig_features.png`.

## 9.2 Discussion — Scalability

**Cost grows at most linearly with data volume.** A 16× increase in rows (25% → 4×) raised training time 5.0× for logistic regression and 5.3× for GBT. Throughput *rises* with data size, from 4.0k to 6.2k rows/s for GBT between 1× and 4×, because each Spark job has fixed costs (task scheduling, the per-iteration synchronization of L-BFGS and of tree building) that larger inputs amortize. From 2× to 4×, GBT time roughly doubles (107 → 229 s), so it has reached its linear regime. This matches the algorithm: each boosting round scans every row once per tree level. Peak memory grew only from 1.6 to 1.9 GB at 4× because Spark's cache is columnar and compressed, so memory is not yet the limit.

**Parallel speedup is limited: 3.4× for GBT and 2.3× for logistic regression on 8 cores.** Fitting Amdahl's law to the 8-core speedups suggests that about 20% (GBT) and 36% (logistic regression) of the work is effectively serial. Logistic regression is more serial because each L-BFGS iteration ends with a driver-side update before the next distributed gradient pass. GBT parallelizes the expensive part, building split statistics over rows. Two hardware effects also contribute:
- The M1 has only 4 performance cores. The flat speedup between 4 and 6 cores is consistent with extra tasks landing on the slower efficiency cores.
- All cores share one memory bus.

The final step from 6 to 8 cores is within the measurement drift between experiments and should not be over-interpreted.

**Partitioning is the most important setting, and the default was wrong.** GBT trains in 31 s with 4 partitions but 172 s with 128, 5.6× slower. Our default of 32, inherited from the original scripts, is 1.8× slower than the best.
- **Too many partitions:** each boosting round runs several Spark stages, one per tree level. Every stage launches one task per partition, and each task returns split statistics for all features. Scheduling cost and the volume of statistics to merge both grow with the partition count, multiplied by 50 trees × several levels.
- **Too few partitions:** with 2 partitions, only 2 of 6 cores have work.
- **The optimum, 4, equals the number of performance cores.** Each stage waits for its slowest task, so tasks scheduled on efficiency cores become stragglers.

A rule of thumb for this workload is one partition per fast core, or a few per core on a cluster, so that per-task work stays large relative to scheduling overhead.

**Feature dimensionality has the largest cost per unit of benefit.** Going from 30 to 318 inputs (10.6×) raises training time 6.3× for logistic regression and 2.7× for GBT, and cuts scoring throughput by 85% and 70%. Both models do work proportional to the number of inputs in every pass over the data. Logistic regression's cost grows faster partly because its fixed overhead is small, so per-input work dominates sooner, and because the optimizer may need more of its 50 allowed iterations to converge with more inputs. GBT's per-stage scheduling overhead is large (see the partition results), so per-input work is a smaller share of its total time. Combined with Section 9.1, the medium set is the best trade-off for GBT: about 96% of the best validation AP at less than half the large set's training time.

**Projection to larger data.** Extrapolating linearly, 100× the training data (35 million rows) would take about 1.5–2 hours per GBT fit on this laptop and would no longer fit in memory. The pipeline needs no code change to run on a cluster, only a different Spark master URL. Our results suggest three things to watch at that scale:
- Set partitions to roughly 2–3 per core, not a fixed number.
- Prefer the medium feature set.
- Expect GBT to scale better than logistic regression with more cores, since less of its work is serial.

Network shuffle costs, absent in local mode, would add to the per-stage overhead identified in the partition experiment, making the partition setting even more important.

---

## 7.x Computational environment (for the Experimental Design section)

All experiments ran on one machine:

| Component | Configuration |
| --- | --- |
| Hardware | Apple M1 (8 cores: 4 performance + 4 efficiency), 8 GB unified memory |
| OS | macOS |
| Software | Python 3.13.3, PySpark 4.0.5, OpenJDK 17 (Amazon Corretto 17.0.6), scikit-learn 1.9.1 for metrics, NumPy 2.5.5, matplotlib |
| Spark mode | Local mode: driver and executors in one JVM. Default `local[6]` with 8 shuffle partitions and 32 input partitions. The driver heap is set to 4 GB for model evaluation and scalability runs |

Local mode runs Spark's parallel engine with threads instead of separate machines. The partitioning and parallel-execution behaviour we measure is the same as on a cluster, but it excludes network shuffle costs, which a multi-node cluster would add.

---

## References (main, renumber when merging)

- [1] IEEE Computational Intelligence Society and Vesta Corporation. IEEE-CIS Fraud Detection, Kaggle, 2019. https://www.kaggle.com/competitions/ieee-fraud-detection/data
- [2] Apache Software Foundation. Spark MLlib: Classification and Regression. https://spark.apache.org/docs/latest/ml-classification-regression.html
- [3] M. Zaharia et al. "Apache Spark: A Unified Engine for Big Data Processing." *Communications of the ACM*, 59(11):56–65, 2016.
- [4] J. H. Friedman. "Greedy Function Approximation: A Gradient Boosting Machine." *Annals of Statistics*, 29(5):1189–1232, 2001.
- [5] T. Saito, M. Rehmsmeier. "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLOS ONE*, 10(3):e0118432, 2015.
- [6] A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. "Calibrating Probability with Undersampling for Unbalanced Classification." *IEEE Symposium Series on Computational Intelligence (SSCI)*, 2015.
- [7] H. He, E. A. Garcia. "Learning from Imbalanced Data." *IEEE Transactions on Knowledge and Data Engineering*, 21(9):1263–1284, 2009.
