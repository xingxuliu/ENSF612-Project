# Reservoir Sampling: Estimating Missed Fraud

The model flags the top 5% of transactions, and analysts review those, so the frauds it catches are known. The other 95% are never reviewed, so the frauds it **misses** (false negatives) are invisible, and so is the model's real recall. This experiment keeps a fixed-size uniform sample of the unflagged transactions with **reservoir sampling**, audits only that sample, and scales the result up to an estimate of missed fraud, with a confidence interval. The test labels are known for every transaction, so each estimate is checked against the true count, the same pattern as DGIM against exact counting.

**Result in brief.** On the GBT stream the model misses 2,401 of 4,064 test frauds (recall 0.409). Auditing 5,000 of the 111,575 unflagged transactions (4.5%) estimates the missed count within 7.7% on average, and the 95% interval contains the true count in 94% of repeated samples.

| File | Purpose |
| --- | --- |
| `src/streaming/reservoir.py` | Reservoir sampler, one-reservoir-per-week variant, missed-fraud and recall estimators |
| `src/streaming/reservoir_simulation.py` | Replays the scored test stream, runs both experiments, draws the figures |
| `tests/test_reservoir.py` | Unit tests: sample size, equal inclusion probability, seeding, windows, estimator values |
| `results/streaming/reservoir_results.csv` | One reservoir over the whole stream: accuracy per model and sample size k |
| `results/streaming/reservoir_windows.csv` | One reservoir per week: estimate vs truth per model and week |
| `results/streaming/fig_reservoir_error_vs_k.png` | Error and interval coverage against k |
| `results/streaming/fig_reservoir_weekly.png` | Weekly estimates against the true weekly count |

## Method

**Input.** `results/streaming/stream_<model>.csv` from `score_stream.py`: the 118,108 test transactions in arrival order (`TransactionDT`, then `TransactionID`), each with a score and a `flagged` bit at the threshold fixed on validation. These are the same alert streams that DGIM and Count-Min replay, from the original small-feature logistic regression and GBT models (30 encoded inputs). The small feature set is identical under both feature policies of `evaluate_models.py`, so these streams are unaffected by the training-only feature correction.

**Reservoir sampling** (fixed-size sampling, Lecture 7, Streams P1; known in the literature as Algorithm R, Vitter 1985). The reservoir holds at most k transactions (the slides call the sample size s):

1. The first k unflagged transactions fill the reservoir.
2. When unflagged transaction n arrives (n > k), it is kept with probability k/n, and then replaces a reservoir member chosen uniformly at random.

After n transactions, each one seen so far is in the reservoir with probability k/n (proved by induction in the lecture). Each update is O(1), memory is k entries, and the stream length need not be known in advance. The implementation draws one uniform slot in [0, n) and replaces that slot when it falls inside the reservoir, which does both steps with one random number. The reservoir stores each transaction's position in the stream; "auditing" looks up `isFraud` for the k sampled positions, standing in for analyst review.

**Estimators.** With f frauds found among the k audited transactions and N unflagged transactions seen in total:

- Estimated missed frauds = (f / k) × N.
- 95% interval: the Wilson score interval for f / k with the finite-population correction (N − k) / (N − 1), times N. The interval is then clipped to what the audit already proves: at least f, and at most N minus the legitimate transactions found.
- Estimated recall = TP / (TP + estimated missed), where TP is known exactly from the reviewed alerts. A recall interval follows directly from the missed-fraud interval; it is not saved separately.

**Experiments.**

1. **One reservoir over the whole test stream**, for k ∈ {100, 500, 1,000, 2,000, 5,000}, repeated with 1,000 random seeds per setting (seeds 0–999, the same for both models). Recorded: mean and spread of the estimates, relative error, interval coverage and width, how often a sample contains no fraud, estimated recall, and update time.
2. **One reservoir per week** (tumbling windows of 7 × 86,400 s of `TransactionDT`, starting at the first test transaction), k = 1,000 per week, 1,000 seeds. The test period spans 41.9 days, so there are six windows; the last covers 6.9 days.

## Results

### One reservoir over the whole stream (`reservoir_results.csv`)

"90% range" is the 5th to 95th percentile over the 1,000 repeated samples. "CI width" is the width of a single audit's 95% interval, averaged over the samples.

**GBT:** 111,575 unflagged transactions, 2,401 of them fraud (2.15%); TP 1,663; true recall 0.409.

| k | Audited | Mean estimate | 90% range | Mean relative error | CI coverage | Mean CI width | Samples with no fraud | Estimated recall, 90% range |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.09% | 2,264 | 0 – 4,463 | 51.7% | 95.1% | 7,014 | 12.2% | 0.27 – 1.00 |
| 500 | 0.45% | 2,421 | 1,339 – 3,570 | 23.8% | 96.1% | 2,916 | 0% | 0.32 – 0.55 |
| 1,000 | 0.90% | 2,403 | 1,562 – 3,347 | 17.9% | 94.2% | 2,024 | 0% | 0.33 – 0.52 |
| 2,000 | 1.79% | 2,394 | 1,841 – 2,957 | 11.5% | 95.1% | 1,414 | 0% | 0.36 – 0.47 |
| 5,000 | 4.48% | 2,383 | 2,008 – 2,767 | 7.7% | 94.3% | 876 | 0% | 0.38 – 0.45 |

**Logistic regression:** 113,492 unflagged transactions, 3,153 of them fraud (2.78%); TP 911; true recall 0.224.

| k | Audited | Mean estimate | 90% range | Mean relative error | CI coverage | Mean CI width | Samples with no fraud | Estimated recall, 90% range |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.09% | 3,119 | 0 – 6,810 | 48.0% | 93.6% | 7,926 | 7.1% | 0.12 – 1.00 |
| 500 | 0.44% | 3,161 | 1,816 – 4,540 | 20.8% | 97.2% | 3,328 | 0% | 0.17 – 0.33 |
| 1,000 | 0.88% | 3,146 | 2,156 – 4,086 | 14.7% | 95.7% | 2,321 | 0% | 0.18 – 0.30 |
| 2,000 | 1.76% | 3,176 | 2,554 – 3,859 | 10.6% | 95.2% | 1,634 | 0% | 0.19 – 0.26 |
| 5,000 | 4.41% | 3,151 | 2,724 – 3,586 | 6.8% | 94.0% | 1,012 | 0% | 0.20 – 0.25 |

Each update took 0.31–0.45 µs per unflagged transaction in pure Python (best of 5 passes per k), and memory is k stored positions instead of the 111,575–113,492 an exhaustive audit would label.

![Error and interval coverage against k](../results/streaming/fig_reservoir_error_vs_k.png)

### One reservoir per week (`reservoir_windows.csv`, GBT)

| Week | Flagged | True missed | Mean estimate | 90% range | CI coverage | True recall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 723 | 450 | 452.0 | 321 – 607 | 95.2% | 0.297 |
| 2 | 869 | 395 | 400.5 | 268 – 556 | 95.0% | 0.404 |
| 3 | 985 | 348 | 348.2 | 225 – 487 | 93.9% | 0.379 |
| 4 | 1,088 | 464 | 465.9 | 320 – 620 | 95.2% | 0.374 |
| 5 | 1,961 | 371 | 365.1 | 251 – 503 | 94.6% | 0.501 |
| 6 (6.9 days) | 907 | 373 | 375.8 | 263 – 493 | 94.5% | 0.480 |

For logistic regression, the weekly mean estimates are within 1% of the true counts (432–583 missed per week), coverage is 94.8–96.0%, and true weekly recall ranges from 0.196 to 0.277.

![Weekly missed-fraud estimate against the true count](../results/streaming/fig_reservoir_weekly.png)

## Findings

**The estimate is unbiased, and the interval is honest.** From k = 500 up, the mean estimate is within 1% of the true missed count for both models, and the 95% interval contains the truth in 94–97% of repeated samples. The weekly reservoirs behave the same way (93.9–96.0%).

**Error falls as 1/√k, so audit size is the main trade-off.** Ten times the audit (k = 500 to 5,000) cuts the mean error about 3.1 times (23.8% to 7.7% for GBT), close to √10 ≈ 3.16. Missed fraud is rare among unflagged transactions (2–3%), so a small audit finds only a few frauds: at k = 100 the sample holds 2–3 frauds on average and contains none in 7–12% of samples. A useful audit for this stream needs roughly k ≥ 1,000, i.e. about 1% of unflagged transactions.

**Recall estimates need a larger k than missed-count estimates.** Recall = TP / (TP + missed) is not linear in the missed count, and a sample with no fraud gives an estimated recall of 1.0. At k = 100, the mean estimated GBT recall is 0.50 against a true 0.41, although the missed-count estimate itself is close (2,264 vs 2,401). From k = 1,000 up, the mean estimated recall is within 0.01 of the truth for both models.

**A single recall figure hides change over time.** GBT's weekly recall rises from 0.30 in week 1 to 0.50 in week 5, and the weekly reservoirs track it. This is the monitoring view that pairs with the DGIM alert-count timeline: DGIM says how many alerts there are, and the reservoir says how much fraud gets past them.

**The week-5 alert burst did not increase missed fraud.** Week 5 is the GBT false-alarm burst described in [streaming.md](streaming.md): flags nearly double to 1,961, and `card1 = 15775` alone produces 939 of them, none fraudulent. Missed fraud that week stays at its usual level (371 true, 365 estimated). The alert threshold is fixed, so the burst adds alerts on top of the others and costs analyst time, not detection. DGIM and Count-Min alone could not show this; the reservoir audit can.

## Limitations

- **Labels are known in this simulation.** A real audit sees labels late (chargebacks can take weeks) and analysts can make mistakes. The experiment assumes a perfect, immediate audit.
- **Small-feature models only.** The streams come from the original small-feature models (test AP: GBT 0.327, logistic regression 0.137), not the validation-selected large-feature models or the training-only configurations. A stronger model misses fewer frauds, which makes missed fraud rarer and the estimate noisier at a given k.
- **Uniform sampling is not the most efficient design for a rare event.** Misses are likely concentrated just below the threshold, so separate reservoirs per score band (stratified sampling) should tighten the interval for the same audit size. This was not implemented.
- **Single machine, pure Python.** A distributed version would keep one reservoir per partition and merge them with weights proportional to each partition's count; this was not implemented.
- **Repeated samples are correlated across models.** Both models use seeds 0–999 over largely the same unflagged transactions, so their deviations from 95% coverage tend to move together.
- **Timing.** Update times were measured on the Windows PC (AMD, Python 3.13.18), not the Apple M1 used for most other experiments, and include only the Python update loop. They are not comparable with throughput figures from the other experiments.
- **Windows** start at the first test transaction rather than on calendar boundaries, and the last week covers 6.9 days.

## Running

Run from the repository root. The scored streams are not tracked in Git; generate them once with `score_stream` (Spark, JDK 17, the extracted processed CSVs; about 4 minutes on the Windows PC). The reservoir experiment needs no Spark and took about 11 minutes for both models with 1,000 seeds.

```
python -m unittest tests.test_reservoir
python -m src.streaming.score_stream                        # only if stream_<model>.csv is missing
python -m src.streaming.reservoir_simulation
python -m src.streaming.reservoir_simulation --plot-only    # redraw the figures only
```

Options: `--models`, `--seeds` (default 1,000), `--no-plot`. Outputs go to `results/streaming/`.

## References

- J. S. Vitter. "Random Sampling with a Reservoir." *ACM Transactions on Mathematical Software* 11(1), 1985.
- E. B. Wilson. "Probable Inference, the Law of Succession, and Statistical Inference." *Journal of the American Statistical Association* 22(158), 1927.
- J. Leskovec, A. Rajaraman, J. D. Ullman. *Mining of Massive Datasets*, 3rd ed., Cambridge University Press, Chapter 4 (sampling data in a stream).
