# Reservoir Sampling for Missed Fraud

## Motivation and input

A score threshold calibrated on validation determines which test transactions
receive alerts. The experiment assumes alerts are reviewed, so true positives
are known. Unflagged fraud remains invisible without an additional audit.
A reservoir samples unflagged transactions uniformly without knowing the final
stream length. It uses the same fixed-small-model streams as DGIM and Count-Min.
Offline labels simulate a perfect analyst audit and provide ground truth for
checking estimates; labels never influence the sampling decision.

## Algorithm and estimates

This is the fixed-size sampling algorithm taught as reservoir sampling (Lecture 7,
Streams P1; Mining of Massive Datasets, Chapter 4), known in the literature as
Algorithm R (Vitter, 1985). The slides call the sample size s; the code calls it k.

The reservoir keeps the first k eligible records. For the n-th record, n>k,
select a uniform integer slot from 0 to n-1; replace that slot if it is below k.
Every eligible record has inclusion probability k/n after n arrivals. Updates
cost O(1) and one reservoir stores O(k) records.

If f of the k sampled records are fraudulent and N unflagged records were seen,
the estimated missed-fraud count is N*f/k. The estimator is unbiased for uniform
sampling. Estimated recall is TP/(TP+estimated missed); this nonlinear estimate
need not be unbiased, especially when the sample contains no fraud.

Intervals use Wilson's proportion interval with a finite-population variance
adjustment (N-k)/(N-1), scaled by N and clipped to counts proved by the audit.
This is an approximate adaptation, not an exact without-replacement coverage
guarantee. Empirical coverage is measured over repeated samples. Small audits
of rare fraud can find no positive cases and have wide intervals.

## Experiments

1. A reservoir over the whole unflagged stream: k=100,500,1,000,2,000,5,000,
   with 1,000 seeds per setting and model.
2. A reservoir per seven-day tumbling window, k=1,000, also over 1,000 seeds.
   Windows begin at the first test timestamp; they are not calendar weeks.

The weekly offline harness retains completed reservoirs for reporting, using
O(k*W) stored records across W windows. A single active-window sampler needs O(k)
state if completed results are emitted and discarded. Results include missed
count error, interval coverage/width, zero-fraud audit frequency, estimated recall
and update time. The audit adds reviews beyond the model-alert budget. A
per-week reservoir can require up to W*k audits across W weeks, so it does not
have the same total review cost as one global reservoir of size k. Timings
cover the sampler update loop, not analyst review.

## Execution and outputs

```bash
python -m unittest tests.test_reservoir -v
python -m src.streaming.score_stream
python -m src.streaming.reservoir_simulation
```

Scoring is only needed when the scored CSVs are absent. The sampling experiment
uses no Spark and writes `reservoir_results.csv`, `reservoir_windows.csv`,
`fig_reservoir_error_vs_k.png` and `fig_reservoir_weekly.png` under
`results/streaming/`. `--plot-only` redraws figures from saved results.

A real audit has label delays, costs and mistakes that this simulation does not
model. The sampling experiment estimates missed fraud for the fixed monitoring
models; it does not evaluate the selected-model latency pipeline.

## Recorded results

### One reservoir over the whole stream

Over 1,000 seeds per setting. The 90% range is the 5th-95th percentile of the
estimates; CI width is the mean width of one audit's 95% interval.

GBT: 111,575 unflagged rows, 2,401 missed frauds (2.15%), TP=1,663, recall 0.409.

| k | Audited | Mean estimate | 90% range | Mean relative error | Coverage | CI width | No-fraud samples |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.09% | 2,264 | 0-4,463 | 51.7% | 95.1% | 7,014 | 12.2% |
| 500 | 0.45% | 2,421 | 1,339-3,570 | 23.8% | 96.1% | 2,916 | 0% |
| 1,000 | 0.90% | 2,403 | 1,562-3,347 | 17.9% | 94.2% | 2,024 | 0% |
| 2,000 | 1.79% | 2,394 | 1,841-2,957 | 11.5% | 95.1% | 1,414 | 0% |
| 5,000 | 4.48% | 2,383 | 2,008-2,767 | 7.7% | 94.3% | 876 | 0% |

LR: 113,492 unflagged rows, 3,153 missed frauds (2.78%), TP=911, recall 0.224.

| k | Audited | Mean estimate | 90% range | Mean relative error | Coverage | CI width | No-fraud samples |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.09% | 3,119 | 0-6,810 | 48.0% | 93.6% | 7,926 | 7.1% |
| 500 | 0.44% | 3,161 | 1,816-4,540 | 20.8% | 97.2% | 3,328 | 0% |
| 1,000 | 0.88% | 3,146 | 2,156-4,086 | 14.7% | 95.7% | 2,321 | 0% |
| 2,000 | 1.76% | 3,176 | 2,554-3,859 | 10.6% | 95.2% | 1,634 | 0% |
| 5,000 | 4.41% | 3,151 | 2,724-3,586 | 6.8% | 94.0% | 1,012 | 0% |

Sampler updates took 0.18-0.39 microseconds per unflagged row in Python (best of
five passes per k) on the machine in `results/environment.json`.

![Error and interval coverage against k](../results/streaming/fig_reservoir_error_vs_k.png)

### One reservoir per seven-day window (GBT, k=1,000)

| Window | Flagged | True missed | Mean estimate | 90% range | Coverage | True recall |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 723 | 450 | 452.0 | 321-607 | 95.2% | 0.297 |
| 2 | 869 | 395 | 400.5 | 268-556 | 95.0% | 0.404 |
| 3 | 985 | 348 | 348.2 | 225-487 | 93.9% | 0.379 |
| 4 | 1,088 | 464 | 465.9 | 320-620 | 95.2% | 0.374 |
| 5 | 1,961 | 371 | 365.1 | 251-503 | 94.6% | 0.501 |
| 6 (6.9 days) | 907 | 373 | 375.8 | 263-493 | 94.5% | 0.480 |

For LR, weekly mean estimates are within 1% of the true counts (432-583 missed
per window), coverage is 94.8-96.0% and true weekly recall is 0.196-0.277.

![Weekly missed-fraud estimate against the true count](../results/streaming/fig_reservoir_weekly.png)

## Findings

- **Unbiased counts, near-nominal coverage.** From k=500, mean estimates are
  within 1% of the true missed count for both models; coverage is 94-97% for the
  whole stream and 93.9-96.0% per window, near rather than exactly 95%.
- **Error falls roughly as 1/sqrt(k).** Ten times the audit (k=500 to 5,000)
  cuts GBT mean error 3.1 times (23.8% to 7.7%), close to sqrt(10)=3.16. Missed
  fraud is 2-3% of unflagged rows, so k=100 finds 2-3 frauds on average and none
  in 7-12% of samples. Useful estimates here need roughly k>=1,000 (about 1% of
  unflagged rows).
- **Derived recall needs a larger audit.** At k=100 the mean estimated GBT recall
  is 0.501 against 0.409, although the missed-count estimate is close (2,264 vs
  2,401); a no-fraud sample implies recall 1.0. From k=1,000, mean estimated
  recall is within 0.01 of the truth for both models.
- **One recall figure hides change over time.** GBT's weekly recall moves from
  0.30 in window 1 to 0.50 in window 5, and the weekly reservoirs track it. DGIM
  counts alerts; the reservoir estimates how much fraud passes them.
- **The window-5 alert burst did not raise missed fraud.** GBT flags 1,961 rows
  in window 5, and `card1` 15775 alone produces 939 of them, none fraudulent.
  Missed fraud stays typical (371 true, 365.1 estimated). With a fixed threshold,
  the burst adds review load rather than displacing detected fraud.

## Limitations

- The audit is simulated with known labels: no label delay, cost or reviewer
  error.
- Streams come from the fixed small-feature models (test AP: GBT 0.327, LR
  0.137), not the validation-selected large-feature models.
- Uniform sampling is inefficient for rare fraud. Stratifying by score band,
  where misses likely concentrate below the threshold, could narrow intervals
  for the same audit size; it was not implemented.
- Sampling runs in one Python process. A distributed version would merge
  per-partition reservoirs with weights proportional to partition counts; it was
  not implemented.
- Both models use seeds 0-999 over largely the same unflagged rows, so their
  coverage deviations are correlated.
