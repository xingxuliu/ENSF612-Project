# Streaming Simulation, DGIM and Count-Min Sketch

The group wrote these components itself; no library supplies them:

| File | Purpose |
| --- | --- |
| `src/streaming/dgim.py` | DGIM approximate sliding-window counter and an exact ring-buffer baseline (see [dgim.md](dgim.md)) |
| `src/streaming/count_min.py` | Count-Min Sketch (standard and conservative update), an exact dictionary baseline, and a top-k tracker |
| `src/streaming/score_stream.py` | Spark step: trains the models, fixes the alert threshold on validation, and scores the test split |
| `src/streaming/stream_simulation.py` | Replays the scored test split as a stream and runs the DGIM and Count-Min experiments |
| `src/streaming/plot_streaming.py` | Draws the figures from the result CSVs |
| `tests/test_dgim.py`, `tests/test_count_min.py` | Unit tests for correctness and the error bounds |

## Pipeline

1. **Train (Spark MLlib, `local[6]`).** Logistic regression and gradient-boosted trees (GBT) are trained on the train split, using the same features and settings as `src/models/`.
2. **Fix the alert threshold on validation.** The threshold is the score that flags the top 5% of validation transactions, the same review budget the model scripts use. It is then frozen, so no test information reaches it.
3. **Score the test split.** The 118,108 test transactions are sorted by `TransactionDT` (ties broken by `TransactionID`). Each gets a score and `flagged = score >= threshold`.
4. **Replay.** Transactions arrive one at a time. Each flag bit updates DGIM and the exact window counter. Each flagged transaction's `card1` updates the Count-Min Sketch and the exact dictionary.

The test split is the stream, so every statistic below comes from data that no model or threshold ever saw.

## Why count model-flagged transactions in a sliding window

The alert rate over the last N transactions is an operational signal:

- **Analyst workload.** Alerts beyond the review budget pile up as unreviewed cases.
- **Attacks.** A fraud burst raises the alert rate.
- **Model problems.** Drift, or a single noisy entity such as a merchant, card or bot, can trigger many false alarms.

A monitor would track this rate for many streams at once (per merchant, region or channel). Exact counting costs N bits per stream; DGIM costs O(log² N) bits. Count-Min then answers the follow-up question, "which card is causing the alerts?", in fixed memory however many cards there are.

## Results

### Model scoring (test split, `results/streaming/stream_models.csv`)

| Model | Train time | Scoring throughput | Validation threshold | Test flag rate | Test AP | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 8.9 s | 97,325 tx/s | 0.1048 | 3.91% | 0.137 | 0.197 | 0.224 | 0.210 |
| GBT | 57.1 s | 46,315 tx/s | 0.1014 | 5.53% | 0.327 | 0.255 | 0.409 | 0.314 |

The test fraud rate is 3.44%. GBT flags 5.53% of test transactions even though its threshold flagged exactly 5% of validation. This is score drift between periods, the kind of change a window monitor should catch.

### DGIM vs exact counting (`results/streaming/dgim_results.csv`)

GBT alert stream, with error measured on every full window:

| N | r | Mean rel. error | p95 | Max | Bound (1/r) | Max buckets | DGIM bits | Exact bits | Memory ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 2 | 0.111 | 0.235 | 0.460 | 0.500 | 16 | 224 | 1,010 | 22.2% |
| 1,000 | 5 | 0.042 | 0.089 | 0.125 | 0.200 | 32 | 448 | 1,010 | 44.4% |
| 5,000 | 2 | 0.113 | 0.235 | 0.374 | 0.500 | 18 | 306 | 5,013 | 6.1% |
| 5,000 | 5 | 0.037 | 0.078 | 0.121 | 0.200 | 39 | 663 | 5,013 | 13.2% |
| 20,000 | 2 | 0.114 | 0.238 | 0.415 | 0.500 | 20 | 380 | 20,015 | 1.9% |
| 20,000 | 3 | 0.070 | 0.136 | 0.207 | 0.333 | 28 | 532 | 20,015 | 2.7% |
| 20,000 | 5 | 0.035 | 0.070 | 0.110 | 0.200 | 43 | 817 | 20,015 | 4.1% |

- **Error depends on r, not N.** Mean error is about 11% at r = 2, 7% at r = 3 and 4% at r = 5. The maximum always stays under the 1/r bound. Logistic regression gives the same pattern.
- **Memory grows with log N for DGIM and with N for exact counting.** At N = 20,000, DGIM with r = 5 uses 4% of the exact counter's memory and averages 3.5% error.
- **Update time is about 225 ns for DGIM and about 145 ns for exact, in Python.** Both are amortized O(1). The difference comes from Python object overhead for the bucket deques, not from algorithmic cost. The ring buffer is a single array write, while DGIM sometimes cascades merges.

**Alarm agreement.** The alarm fires when the window holds more than 7.5% flagged transactions (1.5× the budget). For GBT it fires in thousands of windows. Treating the exact counter's alarms as ground truth, DGIM's alarms score as follows:

| N | r = 2 precision / recall | r = 3 | r = 5 |
| ---: | --- | --- | --- |
| 1,000 | 0.75 / 0.82 | 0.83 / 0.92 | 0.89 / 0.86 |
| 5,000 | 0.85 / 0.99 | 0.96 / 0.99 | 0.95 / 1.00 |
| 20,000 | 0.97 / 0.99 | 1.00 / 0.93 | 1.00 / 0.98 |

Disagreements happen only when the true count is near the alarm line. Larger windows smooth the count, so agreement improves with N. Logistic regression flags only 3.9% of test transactions, so its exact count never crosses the line for N ≥ 5,000. Precision and recall are undefined there and left blank in the CSV.

**Case study: the GBT alert burst** (`fig_dgim_timeline.png`, around positions 87,000–93,000). Flags in the last 5,000 jump from a typical level of about 240 to 1,122. Exact counting, DGIM r = 2 (1,062) and DGIM r = 5 (1,158) all show the spike. True fraud in the window is lower than usual (118 vs a median of 165), so the burst is a false-alarm storm. One card (`card1 = 15775`) produces 717 of the 988 alerts in that stretch, and the Count-Min top-k tracker identifies it.

### Count-Min Sketch vs exact dictionary (`results/streaming/count_min_results.csv`)

The stream is GBT flagged transactions keyed by `card1`: 6,533 alerts on 926 distinct cards. Depth is 4:

| Width | Update | Memory (bits) | Mean overestimate | Max overestimate | Cards exact | Top-10 recall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | standard | 8,192 | 37.4 | 144 | 0% | 0.9 |
| 64 | conservative | 8,192 | 20.5 | 79 | 2% | 1.0 |
| 128 | conservative | 16,384 | 6.6 | 56 | 6% | 1.0 |
| 256 | standard | 32,768 | 3.9 | 29 | 10% | 0.9 |
| 256 | conservative | 32,768 | 1.8 | 19 | 29% | 1.0 |
| 1,024 | conservative | 131,072 | 0.04 | 3 | 97% | 1.0 |
| Exact dictionary | | 59,264 | 0 | 0 | 100% | 1.0 |

- **Overestimates stay within the guarantee.** Count-Min never underestimates. No card exceeded the ε·total additive bound in any configuration.
- **Conservative update roughly halves the error at the same memory.**
- **Top-k identification is the strong use case.** Top-10 alerted cards are recovered fully from 8 Kbit with conservative update, 7× less memory than the exact dictionary, even though individual counts are off.
- **At this scale the exact dictionary is competitive.** It needs only about 59 Kbit because just 926 cards ever get flagged. Count-Min memory is fixed by (width, depth), while the dictionary grows with the number of distinct keys. The sketch therefore pays off at higher cardinality, for example keys combining card, address and email domain, or production volumes with millions of cards. This is a limitation of the dataset and should be discussed in the report.

## Running

```
.venv/bin/python -m unittest discover -s tests -t .                    # unit tests
.venv/bin/python -m src.streaming.score_stream                         # Spark: train, threshold, score test
.venv/bin/python -m src.streaming.stream_simulation                    # replay experiments
.venv/bin/python -m src.streaming.plot_streaming                       # figures
```

`score_stream` needs JDK 17 and the extracted `data/processed/*/processed_data.csv` files. It took a few minutes on an Apple M1 (8 cores, 8 GB RAM) and writes `stream_<model>.csv` and `stream_models.csv`. The replay and plots take about 10 seconds and need no Spark. All outputs go to `results/streaming/`.

## References

- M. Datar, A. Gionis, P. Indyk, R. Motwani. "Maintaining Stream Statistics over Sliding Windows." *SIAM Journal on Computing* 31(6), 2002.
- J. Leskovec, A. Rajaraman, J. D. Ullman. *Mining of Massive Datasets*, 3rd ed., Cambridge University Press, Chapter 4.
- G. Cormode, S. Muthukrishnan. "An Improved Data Stream Summary: The Count-Min Sketch and its Applications." *Journal of Algorithms* 55(1), 2005.
- C. Estan, G. Varghese. "New Directions in Traffic Measurement and Accounting." *ACM SIGCOMM*, 2002 (conservative update).
