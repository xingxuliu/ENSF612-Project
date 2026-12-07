# Spark Scalability Experiments

`src/experiments/scalability.py` measures training and scoring cost under four
controlled workload axes. Feature eligibility always uses training missingness.

| Axis | Settings |
|---|---|
| Data | 25%, 50%, 100% training rows; 2x/4x replication |
| Local task threads | 1, 2, 4, 6, 8 |
| Input partitions | 2, 4, 8, 16, 32, 64, 128 |
| Feature set | Small, medium, large |

Each setting runs twice for LR and GBT, giving 80 measurements. Defaults are
medium features, local[6], 32 input partitions and 1x training data. LR uses
regParam=0.01 and maxIter=50. GBT uses depth=5, maxIter=50, stepSize=0.1 and
seed=42. Both are unweighted. These fixed parameters isolate workload effects;
they are not replaced by the model-selection grid winners.

Each measurement launches a fresh Python process and JVM with a 4 GiB driver
heap. Input caches are materialized before timing. Fit time includes learned
preprocessing and classifier fitting. Scoring time covers transform and an
aggregation of class-1 scores to force execution. JVM RSS is sampled every 0.2 s
through psutil during fitting and scoring; Python memory is not included. RSS includes native JVM allocations and can
exceed the configured Java heap size.

`peak_jvm_rss_mb` stores MiB (bytes/1,048,576) despite its compact field name.
Plots converting it by another factor of 1,024 display GiB. Throughput is rows
divided by elapsed seconds; speedup is single-thread time divided by parallel
time, and parallel efficiency is speedup divided by thread count.

## Reproduction and limits

```bash
python -m src.experiments.scalability
python -m src.experiments.plot_results --parts scalability
```

Results append to `results/scalability/scalability_runs.csv`; back up or move
that CSV before a new full run. Hardware and package versions are recorded in
`results/environment.json`. Figures show medians of the two measurements.

`local[n]` means n local task threads, not n machines. Replication increases
processing load without adding independent observations or information, and
cannot demonstrate improved generalization. Subsamples can omit rare categories, changing the learned one-hot dimension;
`num_features` records it. Replication keeps the category vocabulary unchanged.
Fixed launch/cache overhead can produce sublinear time growth. Scheduling and partition overhead can make more
partitions slower. Two repeats give limited evidence of timing stability;
results describe this machine, not general cluster scalability.

Feature-cost comparisons use validation AP from the matching unweighted fixed
configuration in `results/models/validation_runs.csv`. They do not mix a tuned
model's quality with a different model's fitting cost. The benchmark is a local
systems experiment rather than a production deployment benchmark.

## Recorded results

All 80 measurements completed on the Windows machine described in
`results/environment.json`. Times below are medians of two runs.

| Training scale | Training rows | LR fit (s) | GBT fit (s) |
|---|---:|---:|---:|
| 0.25x | 88,561 | 28.36 | 153.81 |
| 0.5x | 177,452 | 28.14 | 152.61 |
| 1x | 354,324 | 31.01 | 169.83 |
| 2x | 708,648 | 37.09 | 202.92 |
| 4x | 1,417,296 | 50.47 | 245.45 |

The approximately 16-fold row increase takes 1.78x as long for LR
and 1.60x for GBT. Fixed overhead and the workload range limit
what can be inferred about asymptotic complexity from this result.

| Local task threads | LR fit (s) | LR speedup | GBT fit (s) | GBT speedup |
|---:|---:|---:|---:|---:|
| 1 | 74.81 | 1.00x | 434.12 | 1.00x |
| 2 | 45.15 | 1.66x | 259.10 | 1.68x |
| 4 | 35.54 | 2.10x | 217.02 | 2.00x |
| 6 | 33.41 | 2.24x | 190.25 | 2.28x |
| 8 | 34.12 | 2.19x | 193.13 | 2.25x |

At eight task threads, efficiency is 27.4% for LR and 28.1% for GBT.
This is shared-memory local Spark execution, not a multi-machine speedup.

| Input partitions | LR fit (s) | GBT fit (s) |
|---:|---:|---:|
| 2 | 23.31 | 84.35 |
| 4 | 19.92 | 68.78 |
| 8 | 23.45 | 88.57 |
| 16 | 26.97 | 115.32 |
| 32 | 32.67 | 179.79 |
| 64 | 47.05 | 298.31 |
| 128 | 71.07 | 547.80 |

The lowest observed median fit time uses 4 partitions for LR and
4 for GBT. This identifies the best setting in this sweep only.
It does not establish one partition count for other machines or larger data.

| Feature set | Encoded inputs | LR fit (s) / validation AP | GBT fit (s) / validation AP |
|---|---:|---:|---:|
| small | 30 | 21.21 / 0.14253 | 157.05 / 0.40850 |
| medium | 125 | 32.99 / 0.19177 | 177.77 / 0.49714 |
| large | 294 | 60.60 / 0.37040 | 223.07 / 0.50219 |

Moving from 30 to 294 inputs increases median fit time by 2.86x
for LR and 1.42x for GBT. The quality column uses matching
fixed hyperparameters, rather than the tuned grid winners.

The largest sampled JVM RSS is 4,823.2 MiB. It includes JVM overhead
outside the Java heap and is not total application memory. Across the 40
paired settings, the median absolute fit-time difference is 4.1%
and the maximum is 22.4% of the pair mean. Run order, JIT, cache
and shared-machine conditions can affect these timings; two repeats cannot
separate their effects.
