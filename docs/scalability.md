# Scalability Experiments

`src/experiments/scalability.py` measures how training and scoring cost grow along four axes. Each axis is varied while the others stay at the default: medium features, `local[6]`, 32 partitions, 1× data.

| Experiment | Settings |
| --- | --- |
| `data_size` | 25%, 50%, 100% of the training split; split replicated 2× and 4× (up to 1.42 million rows) |
| `cores` | `local[1]`, `[2]`, `[4]`, `[6]`, `[8]` |
| `partitions` | 2, 4, 8, 16, 32, 64, 128 |
| `features` | small (30 inputs), medium (138), large (318) |

How each run is set up:
- Logistic regression and GBT (default hyperparameters) run twice per setting.
- Each run executes in a **fresh process and Spark JVM** with a 4 GB driver heap, so peak memory belongs to that run alone. Memory is the resident set size of the JVM, sampled every 0.2 s.
- Input data is cached before the timer starts. Training time covers only the `fit` call.
- Scoring throughput is measured over the 118,108-row test split.

Results: `results/scalability/scalability_runs.csv` (80 runs) and `fig_data_size.png`, `fig_cores.png`, `fig_partitions.png`, `fig_features.png`.

## Key results (medians, Apple M1, 8 GB)

- **Data volume:** 16× more rows took 5.0× (LR) and 5.3× (GBT) longer. Throughput rises with size as fixed per-job costs amortize. Peak memory stays under 2 GB at 4×.
- **Cores:** speedup on 8 cores is 3.4× for GBT and 2.3× for LR. It flattens between 4 and 6 cores (the M1 has 4 performance and 4 efficiency cores).
- **Partitions:** the optimum is 4. GBT takes 31 s at 4 partitions vs 172 s at 128 and 57 s at the default of 32. Each boosting round runs one stage per tree level, and per-stage task overhead grows with the partition count.
- **Features:** going from 30 to 318 inputs raises training time 6.3× (LR) and 2.7× (GBT), and cuts scoring throughput by 70–85%.
- **Timing noise:** the default configuration varied by 23% (GBT) across the roughly 2-hour session, while back-to-back repeats agreed within 6%. Compare settings within one experiment.

The full analysis is in `report_draft_main.md`, Sections 5.2, 7.2, 8.2 and 9.2.

## Running

```
.venv/bin/python -m src.experiments.scalability                        # all 80 runs, about 1 h 40 min
.venv/bin/python -m src.experiments.scalability --experiments cores --models gbt --repeats 1
.venv/bin/python -m src.experiments.plot_results --parts scalability
```

Results are appended to the CSV, so delete `results/scalability/scalability_runs.csv` before a full rerun.
