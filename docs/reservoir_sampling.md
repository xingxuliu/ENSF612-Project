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

Whole-stream reservoirs with k=5,000, over 1,000 seeds:

| Model | Unflagged rows | True missed | Mean estimate | Mean relative error | Interval coverage |
|---|---:|---:|---:|---:|---:|
| logistic_regression | 113,492 | 3,153 | 3,151.2 | 6.79% | 94.0% |
| gbt | 111,575 | 2,401 | 2,383.0 | 7.65% | 94.3% |

Larger audits reduce count error, but require more reviews. The observed
coverage is near, rather than exactly equal to, the nominal 95%. The GBT
sample mean recall at k=5,000 is 0.4124 against a true 0.4092. A missed-count
estimator can be unbiased while its derived recall estimate remains biased.
All fixed-model detection metrics refer to the small-feature monitoring models.
