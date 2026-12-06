# Scalability Experiments

`src/experiments/scalability.py` measures how training and scoring cost grow along four axes. Each axis is varied while the others stay at the default: medium features, `local[6]`, 32 partitions, 1× data.

| Experiment | Settings |
| --- | --- |
| `data_size` | 25%, 50%, 100% of the training split; split replicated 2× and 4× (up to 1.42 million rows) |
| `cores` | `local[1]`, `[2]`, `[4]`, `[6]`, `[8]` |
| `partitions` | 2, 4, 8, 16, 32, 64, 128 |
| `features` | small (30 inputs), medium (138), large (318) |

How each run is set up:
- Logistic regression and GBT run twice per setting using fixed hyperparameters and no class weighting.
- Logistic regression: regParam=0.01, maxIter=50.
- GBT: maxDepth=5, maxIter=50, stepSize=0.1, seed=42.
- All scalability experiments use the original feature policy to preserve comparability with historical measurements.
- Each run executes in a **fresh process and Spark JVM** with a 4 GB driver heap, so peak memory belongs to that run alone. Memory is the resident set size of the JVM, sampled every 0.2 s.
- Input data is cached before the timer starts. Training time covers only the `fit` call.
- Scoring throughput is measured over the 118,108-row test split.

Results: `results/scalability/scalability_runs.csv` (80 runs) and `fig_data_size.png`, `fig_cores.png`, `fig_partitions.png`, `fig_features.png`.

## Key results (medians, Apple M1, 8 GB)

- **Data volume:** 16× more rows took 5.0× (LR) and 5.3× (GBT) longer. Throughput rises with size as fixed per-job costs amortize. Peak memory stays under 2 GB at 4×.
- **Cores:** speedup on 8 cores is 3.4× for GBT and 2.3× for LR. It flattens between 4 and 6 cores (the M1 has 4 performance and 4 efficiency cores). At 8 cores, parallel efficiency is 41.94% for GBT and 28.39% for LR, calculated as single-core training time divided by parallel training time and the number of cores.
- **Partitions:** 4 partitions produced the lowest observed training times. GBT takes 31 s at 4 partitions, compared with 172 s at 128 and 57 s at the default of 32. Increasing partition counts can introduce additional task scheduling overhead.
- **Features:** going from 30 to 318 inputs raises training time 6.3× (LR) and 2.7× (GBT), and cuts scoring throughput by 70–85%.
- **Timing noise:** the default configuration varied by 23% (GBT) across the roughly 2-hour session, while back-to-back repeats agreed within 6%. Compare settings within one experiment.
## Computational cost versus model quality

The comparison combines median scalability measurements with validation average precision from matching unweighted model configurations using the original feature policy.

| Model | Features | Validation AP | Training time (s) | Scoring throughput (rows/s) | Peak JVM RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR | 30 | 0.14253 | 8.61 | 177,047 | 1,286 |
| LR | 138 | 0.19370 | 14.92 | 108,158 | 1,718 |
| LR | 318 | 0.37611 | 53.92 | 27,406 | 1,972 |
| GBT | 30 | 0.40851 | 48.37 | 97,839 | 1,804 |
| GBT | 138 | 0.50229 | 59.18 | 67,108 | 1,893 |
| GBT | 318 | 0.50597 | 130.94 | 29,108 | 2,035 |

Increasing from 138 to 318 features improves LR validation AP by 94.17% but increases training time by 261.39%. For GBT, validation AP improves by only 0.73% while training time increases by 121.26%.

The medium feature set therefore offers a better cost-quality trade-off for GBT under the fixed hyperparameters tested.

Model quality and computational cost were measured in separate experiments using matching model configurations. These historical results do not represent the corrected training-only feature policy.

The full analysis is in `report_draft_main.md`, Sections 5.2, 7.2, 8.2 and 9.2.

## Running

```
.venv/bin/python -m src.experiments.scalability                        # all 80 runs, about 1 h 40 min
.venv/bin/python -m src.experiments.scalability --experiments cores --models gbt --repeats 1
.venv/bin/python -m src.experiments.plot_results --parts scalability
```

Results are appended to the CSV. Before a full rerun, move or rename the existing `results/scalability/scalability_runs.csv` to prevent mixing previous and new experimental results.
