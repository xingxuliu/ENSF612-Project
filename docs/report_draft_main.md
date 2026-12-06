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
- A reproducible Spark pipeline with a chronological 60/20/20 split, training-only preprocessing and a corrected training-only feature selection policy.
- A comparison of a majority-class baseline, logistic regression and gradient-boosted trees across three feature sets, with and without class weighting, including a sensitivity analysis of the feature selection policy.
- Scalability experiments on data volume, cores, partitions and feature dimensionality, measuring training time, throughput, speedup, parallel efficiency and peak JVM memory.
- Custom implementations of DGIM and Count-Min Sketch, including conservative updates, approximate top-k tracking and distributed sketch aggregation, evaluated against exact counting baselines.
- Micro-batch scoring latency experiments and an alert-burst case study demonstrating the operational value of stream monitoring.
- Integration testing and documented component interfaces to verify data consistency, chronological ordering, model configuration traceability and compatibility between pipeline components.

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

- **Missing values are pervasive.** 374 of 394 transaction columns and 38 of 41 identity columns contain missing values. 174 transaction columns are more than 50% missing. `dist2` is 94% missing, and `D6`–`D9`, `D12`–`D14` are 87–93% missing. The V columns come in blocks that share the same missingness pattern (about 0%, 13–15%, 29%, 47%, 76–78% or 86% missing).
- **Identity information is sparse.** Only 144,233 transactions (24.4%) have an identity record. A left join keeps every transaction, and a `has_identity` flag records whether a match exists.
- **No duplicates or invalid keys.** The audit found no missing or repeated `TransactionID`s in either table, and every transaction has a timestamp and a valid binary label.
- **Class imbalance.** 3.50% fraud overall. A model that never predicts fraud scores 96.5% accuracy, which is why we evaluate with average precision, precision, recall and F1 instead.

The column-level audit is saved in `results/data_audit/column_audit.csv`.

### 4.4 Cleaning and transformation

1. **Validation and join.** Both tables are checked for missing and repeated IDs; exact duplicates would be collapsed and conflicting duplicates stop the pipeline. A left join on `TransactionID` adds the identity columns and `has_identity`.
2. **Chronological split.** Transactions are ordered by `TransactionDT` and split at the 60% and 80% row positions; transactions sharing a boundary timestamp go to the later split. This clarifies the splitting methodology in the proposal and ensures that models are trained on earlier transactions and evaluated on later transactions.

| Split | Time range (`TransactionDT`) | Rows | Fraud rows | Fraud rate | Identity coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 86,400 – 8,745,772 | 354,324 | 11,988 | 3.38% | 27.5% |
| Validation | 8,745,798 – 12,192,842 | 118,108 | 4,611 | 3.90% | 19.6% |
| Test | 12,192,900 – 15,811,131 | 118,108 | 4,064 | 3.44% | 20.1% |

3. **Model inputs** (in the Spark ML pipeline, fitted on the training split only):
   - Numeric columns are cast to double and missing values replaced with the training median (`Imputer`).
   - Categorical columns are indexed (`StringIndexer`, with an extra index for unseen or missing values) and one-hot encoded.
   - All inputs are assembled into one feature vector (`VectorAssembler`).

   Because the imputer and encoders are fitted on training data only, their fitted statistics do not use validation or test data. Feature selection is addressed separately in Section 4.5.

### 4.5 Feature sets (feature selection)

To study feature dimensionality (research question 2), we compare three nested feature sets. The original feature policy uses missing-value statistics from the full labeled dataset. Although this selection does not use fraud labels, it incorporates information about the validation and test feature distributions.

A corrected training-only policy calculates missing-value statistics exclusively from the training split. The predefined small feature set remains unchanged.

| Set | Original columns | Training-only columns | Original encoded inputs | Training-only encoded inputs |
| --- | ---: | ---: | ---: | ---: |
| Small | 12 | 12 | 30 | 30 |
| Medium | 45 | 40 | 138 | Not evaluated |
| Large | 225 | 209 | 318 | 294 |

Column counts include `has_identity`.

The small set contains six numeric and five categorical features, plus `has_identity`. The medium set uses selected non-V features with a maximum missingness threshold of 60%, while the large set adds V features with at most 50% missingness.

The training-only policy removes `dist1`, `M5`, `M7`, `M8`, `M9` and eleven additional V features (`V1`–`V11`) from the large set.

The vector size is larger than the column count because categorical features are one-hot encoded. Historical and corrected feature configurations are evaluated separately.

### 4.6 Limitations and biases

- **Anonymized features.** The meaning of the C, D, M and V columns and of most identity columns is masked. This limits domain-driven feature engineering and makes model behaviour hard to interpret.
- **Labels only for the competition's training file.** The competition's test files (about 507,000 transactions) have no public labels, so all of our training, validation and test data comes from the 590,540 labeled transactions.
- **Label definition.** According to the data provider, a transaction is labeled fraud when a chargeback is reported. Later transactions linked to the same account, email or billing address are also labeled fraud for a period afterwards. Labels therefore describe entities as much as individual transactions, and some fraud may be unreported (labeled legitimate).
- **Single provider and period.** The data covers six months from one payment processor, with undisclosed geography. Fraud patterns change over time, and the fraud rate already moves between our splits (3.38%, 3.90%, 3.44%).
- **Modest scale.** At 710 MB and 590,540 rows the data fits on one machine. We therefore treat scalability experimentally: we measure how cost grows as we subsample and replicate the data and vary cores and partitions (Section [7]), rather than claiming the dataset itself requires a cluster.
- **Feature provenance.** The construction of the anonymized features is not fully disclosed, so their availability at transaction time and potential use of historical or future information cannot be independently verified.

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

**Model selection.** For each model family, the configuration with the highest validation average precision is selected and evaluated on the chronological test split. The corrected large-feature evaluation follows the same selection procedure but reuses the historical test split; it is therefore not a fresh independent holdout evaluation.

## 7.1 Experimental Design — Detection Performance

**Grid.** Each model is trained with each feature set (small, medium, large), with and without class weights:
- Logistic regression uses regularization strength 0.01.
- GBT uses depth 5 and 50 trees.

On the large feature set, which turned out best for both models, we also vary:
- logistic regression regularization strength: 0.001, 0.01, 0.1;
- GBT depth and number of trees: depth 5 or 7 with 50 trees, and depth 5 with 100 trees.

The original feature policy was evaluated across 20 validation configurations. An additional 12 large-feature configurations were evaluated using the corrected training-only policy. The corrected evaluation retained the same hyperparameter grid and class-weighting options.

**Metrics.**
- **Average precision (AP)** summarizes precision across recall levels and is the primary metric because it emphasizes detection performance for the rare positive class [5].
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

**Figure 1** (`results/models/fig_test_pr_curves.png`). Test precision-recall curves under the original feature policy.

**Figure 2** (`results/models/fig_feature_sets.png`). Validation AP by feature set and class weighting under the original feature policy.

**Table 3.** Top GBT feature importances (`results/models/gbt_feature_importance.csv`).

| Rank | Feature | Importance | Rank | Feature | Importance |
| ---: | --- | ---: | ---: | --- | ---: |
| 1 | C1 | 0.062 | 6 | C4 | 0.027 |
| 2 | C13 | 0.059 | 7 | card3 | 0.025 |
| 3 | C14 | 0.048 | 8 | addr1 | 0.025 |
| 4 | TransactionAmt | 0.033 | 9 | card2 | 0.022 |
| 5 | card1 | 0.030 | 10 | C11 | 0.020 |

### Corrected Training-Only Feature Selection

The original feature policy uses full-dataset missing-value statistics. To address this methodological limitation, all 12 large-feature configurations were evaluated using missing-value statistics calculated exclusively from the training split.

The selected configurations remained unchanged: logistic regression with regularization 0.001 and GBT with depth 7 and 50 trees, both without class weighting.

| Metric | Original LR | Corrected LR | Original GBT | Corrected GBT |
| --- | ---: | ---: | ---: | ---: |
| Encoded inputs | 318 | 294 | 318 | 294 |
| Validation AP | 0.38648 | 0.38065 | 0.54222 | 0.54260 |
| Test AP | 0.15458 | 0.14906 | 0.41395 | 0.39391 |
| Test ROC-AUC | 0.80695 | 0.80573 | 0.86433 | 0.86246 |
| Test alert rate | 6.143% | 6.088% | 6.163% | 6.241% |
| Test precision | 0.2117 | 0.2108 | 0.2811 | 0.2856 |
| Test recall | 0.3780 | 0.3730 | 0.5034 | 0.5180 |
| Test F1 | 0.2714 | 0.2694 | 0.3608 | 0.3682 |

Threshold-dependent metrics use the validation-derived 5% review-budget threshold.

Training-only feature selection reduces the encoded dimensionality by 7.55%. Validation AP decreases by 1.51% for logistic regression and increases by approximately 0.07% for GBT. Test AP decreases by 3.57% and 4.84%, respectively.

Despite the reduction in test AP, corrected GBT identifies 2,105 fraudulent transactions compared with 2,046 under the original policy, while generating 33 additional false positives. Its recall and F1 improve, although the test review workload also increases.

The corrected results preserve the main finding that GBT outperforms logistic regression. However, the historical test split is reused, so this comparison is not a fresh independent holdout evaluation.

### Feature Selection Sensitivity

A separate sensitivity experiment compares the selected large-feature configurations under both feature policies.

| Metric | Logistic regression | GBT |
| --- | ---: | ---: |
| Original training time (s) | 139.34 | 751.39 |
| Training-only training time (s) | 80.01 | 331.47 |
| Observed training time reduction | 42.58% | 55.89% |

The corrected feature set shows lower observed training costs while maintaining similar validation AP. However, these timings are based on single runs and may be affected by caching, warm-up and system variability. The entire reduction cannot be attributed solely to feature removal.

Corrected evaluation results are stored in `results/models/training_only/large_grid/`, and sensitivity results are stored in `results/models/feature_selection_sensitivity.csv`.

## 9.1 Discussion — Detection Performance

**Accuracy is the wrong metric here.** The majority baseline has the highest accuracy (96.6%) and catches no fraud. Both models have *lower* accuracy, because each alert they raise on a legitimate transaction costs accuracy, yet GBT catches half of all fraud within the review budget. This is why the evaluation uses average precision and budget-based recall.

**GBT clearly outperforms logistic regression.** Under the original feature policy, GBT's test AP (0.414) is approximately 2.7 times that of logistic regression (0.155) and 12 times the majority baseline's (0.034). At the validation-derived review-budget threshold, GBT catches approximately 50% of test fraud against 38% for logistic regression. GBT also outperforms logistic regression under the corrected training-only policy. These results are consistent with the ability of tree ensembles to capture nonlinear relationships and feature interactions, although specific interactions were not independently investigated.

**Feature selection matters more than model tuning.** Going from the small to the medium feature set raises unweighted GBT validation AP from 0.409 to 0.502. Tuning the large-feature model raises AP from 0.506 to 0.542. The most important features include the count (C) columns, transaction amount, card and address codes (Table 3). Only one V column (V45) appears in the top 20. Under the same unweighted default hyperparameters, the medium feature set achieves approximately 99% of the large set's GBT validation AP with 43% of the encoded inputs. Logistic regression gains substantially more from the large feature set. However, the anonymized nature of the V columns prevents a definitive explanation of their contribution.

**Class weighting changes little.** Balanced weights moved validation AP by at most ±0.017 and raised ROC-AUC slightly in the original experiments. Neither selected model uses class weighting. This suggests that balanced weighting provides limited ranking improvement under the tested configurations, particularly when decision thresholds are already selected on validation.

**Performance drops from validation to test, especially with many features.** Under the original feature policy, selected models lose AP on test: GBT 0.542 → 0.414 and logistic regression 0.386 → 0.155. The small-feature logistic regression is more stable (0.143 → 0.137). Differences in fraud prevalence (3.90% versus 3.44%) and temporal changes in feature distributions may contribute to this decline, although their individual effects have not been isolated. Thresholds that flag 5% of validation transactions flag approximately 6.1% of test transactions for both selected models. These observations motivate periodic model evaluation, threshold recalibration and continuous alert-rate monitoring.

**Note on the streaming experiments.** The DGIM and Count-Min replay experiments use the original small-feature models (test AP: GBT 0.327, logistic regression 0.137), because those were the models available when the streaming component was built. Approximate counting is evaluated against exact counting on the same alert stream. The separate micro-batch scoring latency experiments use the selected original large-feature models with 318 encoded inputs. Neither experiment uses the corrected training-only large-feature configuration.

---

## 5.2 Methodology — Scalability Experiments

At 590,540 rows the dataset fits on one machine, so "scaling up" cannot mean "the data no longer fits". We define it as measuring how cost grows along four axes. These are the questions a team would need answered before moving the pipeline to a larger dataset or a cluster:

1. **Data volume.** We train on 25%, 50% and 100% of the training split, and on the split replicated 2× and 4× (up to 1.42 million rows). Replication keeps the data distribution fixed and isolates the effect of volume on cost. It adds no new information, so it is used only for cost measurements, never for accuracy.
2. **Parallelism.** We run Spark with 1, 2, 4, 6 and 8 configured local cores on the full training split and report speedup T(1)/T(n) and parallel efficiency T(1)/(n × T(n)).
3. **Data partitioning.** We vary the input partition count from 2 to 128 at 6 cores. Partitions are Spark's unit of parallel work, so the count sets how many tasks each stage runs.
4. **Feature dimensionality.** We compare the small, medium and large feature sets (30, 138 and 318 model inputs).

Each axis is varied with the others held at the default: medium features, `local[6]`, 32 partitions and 1× data. Both models use fixed hyperparameters (logistic regression with regularization 0.01; GBT with depth 5 and 50 trees), without class weighting. All scalability experiments retain the original feature policy.

## 7.2 Experimental Design — Scalability

**Isolation.** Each configuration runs in a fresh process with its own Spark JVM and a 4 GB driver heap, so that memory measurements belong to a single run. Input data is read and cached before timing starts, so the reported training time is the time of the `fit` call alone. Every configuration is repeated twice; we report the median.

**Metrics.**
- Training time (wall clock).
- Training throughput (rows per second).
- Scoring throughput on the 118,108-row test split, with every prediction computed in Spark and not collected to the driver.
- Peak resident memory of the Spark JVM during training and scoring, sampled every 0.2 s. This excludes Python process memory and does not represent total system memory consumption.

There are 80 runs in total (`results/scalability/scalability_runs.csv`).

**Measurement variability.** The default configuration appears in all four experiments, giving eight GBT runs. Their training times range from 54 s to 99 s, with a coefficient of variation of 23% for GBT and 14% for logistic regression. Back-to-back repeats differ by only 6% at the median. This indicates variability across the experimental session, although its causes were not independently measured. Comparisons therefore emphasize configurations within each experiment, and small differences between experiments should be interpreted cautiously.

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

**Training cost grows sublinearly over the tested data-volume range.** A 16× increase in rows (25% to 4×) raises training time approximately 5.0× for logistic regression and 5.3× for GBT. GBT training throughput increases from approximately 4.0k to 6.2k rows/s between 1× and 4×, consistent with fixed processing overhead being amortized across larger workloads.

From 2× to 4×, GBT training time increases from approximately 107 to 229 s. Peak JVM memory remains below 2 GB at 4× replication. These observations describe the tested workload range and do not establish scaling behaviour beyond it.

**Parallel speedup is limited: 3.4× for GBT and 2.3× for logistic regression on 8 configured Spark cores.** Parallel efficiency is calculated as speedup divided by the number of configured cores.

| Configured cores | LR speedup | LR efficiency | GBT speedup | GBT efficiency |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.000 | 100.00% | 1.000 | 100.00% |
| 2 | 1.683 | 84.15% | 1.655 | 82.77% |
| 4 | 1.891 | 47.28% | 2.480 | 61.99% |
| 6 | 1.748 | 29.13% | 2.500 | 41.67% |
| 8 | 2.271 | 28.39% | 3.355 | 41.94% |

Applying Amdahl's law to the eight-core speedups suggests effective serial fractions of approximately 20% for GBT and 36% for logistic regression. These are illustrative estimates rather than measured serial execution fractions.

Synchronization, scheduling overhead, shared memory bandwidth and the M1's heterogeneous performance and efficiency cores may contribute to the observed sublinear speedup. Their individual effects were not isolated experimentally.

Parallel efficiency measures speedup relative to configured Spark processing slots, not actual CPU utilization.

**Partitioning substantially affects training performance.** GBT trains in approximately 31 s with 4 partitions but 172 s with 128 partitions, a 5.6× increase. The default configuration of 32 partitions takes approximately 1.8× longer than the best observed configuration.

- **Too many partitions:** additional tasks increase scheduling and aggregation overhead, particularly during iterative tree construction.
- **Too few partitions:** insufficient tasks can limit the utilization of available processing resources.
- **Best observed configuration:** four partitions produce the lowest median training time for both models under the tested workload.

The results demonstrate the importance of tuning partition counts for the workload and available hardware rather than assuming that more partitions improve performance.

**Feature dimensionality affects computational cost.** Increasing the original feature set from 30 to 318 encoded inputs raises training time by 6.3× for logistic regression and 2.7× for GBT, while reducing scoring throughput by approximately 85% and 70%, respectively.

The following comparison combines validation AP from the original model evaluation with median performance measurements from the scalability experiments, using matching unweighted model configurations.

| Model | Feature set | Validation AP | Training time (s) | Scoring throughput (rows/s) |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | Small | 0.14253 | 8.61 | 177,047 |
| Logistic regression | Medium | 0.19370 | 14.92 | 108,158 |
| Logistic regression | Large | 0.37611 | 53.92 | 27,406 |
| GBT | Small | 0.40851 | 48.37 | 97,839 |
| GBT | Medium | 0.50229 | 59.18 | 67,108 |
| GBT | Large | 0.50597 | 130.94 | 29,108 |

For GBT, moving from medium to large increases validation AP by only 0.73%, while training time increases by approximately 121% and scoring throughput decreases by 57%. The medium feature set therefore offers a favourable cost-quality trade-off under the tested fixed configurations.

For logistic regression, the same transition increases validation AP by approximately 94%, but training time increases by 261% and scoring throughput decreases by 75%.

The quality and computational measurements come from separate experiments with matching feature policies and hyperparameters. This comparison does not establish the computational cost of the corrected training-only models or the tuned GBT configuration.

**Projection to larger data.** Extrapolating linearly, 100× the training data (35 million rows) would take about 1.5–2 hours per GBT fit on this laptop and would no longer fit in memory. The pipeline needs no code change to run on a cluster, only a different Spark master URL. Our results suggest three things to watch at that scale:
- Set partitions to roughly 2–3 per core, not a fixed number.
- Prefer the medium feature set.
- Expect GBT to scale better than logistic regression with more cores, since less of its work is serial.

Network shuffle costs, absent in local mode, would add to the per-stage overhead identified in the partition experiment, making the partition setting even more important.

---

## 7.x Computational environment (for the Experimental Design section)

The original model evaluation and scalability experiments ran on the following machine:

| Component | Configuration |
| --- | --- |
| Hardware | Apple M1 (8 cores: 4 performance + 4 efficiency), 8 GB unified memory |
| OS | macOS |
| Software | Python 3.13.3, PySpark 4.0.5, OpenJDK 17 (Amazon Corretto 17.0.6), scikit-learn 1.9.1 for metrics, NumPy 2.5.5, matplotlib |
| Spark mode | Local mode: driver and executors in one JVM. Default `local[6]` with 8 shuffle partitions and 32 input partitions. The driver heap is set to 4 GB for model evaluation and scalability runs |

Local mode runs Spark's parallel engine using threads on a single machine. The experiments measure local parallelism and partitioning behaviour but exclude inter-machine communication costs.

The separate micro-batch scoring latency experiments were conducted on Windows 11 using an AMD processor with 16 logical CPUs, Python 3.13.18, PySpark 4.0.5, OpenJDK 17, Spark `local[6]` and a 4 GB driver heap. These specifications are documented in `docs/streaming_latency.md` and `results/streaming/frozen_model.json`.

Absolute performance measurements across the two environments are not directly comparable.

---

## 6.x Integration and Regression Testing (for the Implementation section)

Integration testing verified dataset consistency, chronological separation, transaction uniqueness, feature selection policies, model configuration traceability, streaming handoffs and scalability measurements.

Runtime verification confirmed that all 590,540 transactions were retained after preprocessing and that both models successfully generated chronologically ordered scored streams containing 118,108 transactions each.

**Table. Regression testing results**

| Test suite | Tests | Passed |
|---|---:|---:|
| Count-Min Sketch | 7 | 7 |
| DGIM | 7 | 7 |
| Scoring latency utilities | 15 | 15 |
| Integration | 11 | 11 |
| **Total** | **40** | **40** |

The regression suite completed in 16.438 seconds on December 5, 2026, with no failures, errors or skipped tests.

Integration testing also identified and resolved two issues: Spark filesystem path handling and the use of full-dataset missing-value statistics for historical feature selection. The latter was addressed through a training-only feature audit, explicit feature selection policies and corrected model evaluation.

Verification covered component interfaces, saved experimental artifacts and selected Spark runtime operations. Full retraining and scalability experiments were not repeated as part of regression testing.

## References (main, renumber when merging)

- [1] IEEE Computational Intelligence Society and Vesta Corporation. IEEE-CIS Fraud Detection, Kaggle, 2019. https://www.kaggle.com/competitions/ieee-fraud-detection/data
- [2] Apache Software Foundation. Spark MLlib: Classification and Regression. https://spark.apache.org/docs/latest/ml-classification-regression.html
- [3] M. Zaharia et al. "Apache Spark: A Unified Engine for Big Data Processing." *Communications of the ACM*, 59(11):56–65, 2016.
- [4] J. H. Friedman. "Greedy Function Approximation: A Gradient Boosting Machine." *Annals of Statistics*, 29(5):1189–1232, 2001.
- [5] T. Saito, M. Rehmsmeier. "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets." *PLOS ONE*, 10(3):e0118432, 2015.
- [6] A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. "Calibrating Probability with Undersampling for Unbalanced Classification." *IEEE Symposium Series on Computational Intelligence (SSCI)*, 2015.
- [7] H. He, E. A. Garcia. "Learning from Imbalanced Data." *IEEE Transactions on Knowledge and Data Engineering*, 21(9):1263–1284, 2009.
