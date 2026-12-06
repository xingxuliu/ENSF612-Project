# DGIM Sliding-Window Counting

`src/streaming/dgim.py` implements two counters for the question "how many of the last N transactions did the model flag?"

- `ExactWindowCounter` keeps a ring buffer of the last N bits and a running sum. Updates and full-window queries are O(1), and it needs N bits of memory.
- `DGIM` is the approximate counter of Datar, Gionis, Indyk and Motwani (2002), as described in *Mining of Massive Datasets* (Leskovec, Rajaraman and Ullman), Section 4.6. It was written by the group, not taken from a library.

## How DGIM works here

Each bucket stores the timestamp of its most recent 1-bit, and its size is a power of two. Buckets are kept in one queue per size, `levels[k]` for size 2^k, oldest first. Going back in time, bucket sizes never decrease.

- **Update.** A 1-bit creates a size-1 bucket. When a size has r + 1 buckets, the two oldest merge into one bucket of twice the size, which keeps the newer timestamp. The merge can cascade to larger sizes. A 0-bit only advances time.
- **Expiry.** A bucket leaves the window when its timestamp is at or before `time - N`. Only the oldest bucket, which is in the largest level, can expire at each step.
- **Query.** The estimate is the sum of all bucket sizes minus half the size of the oldest bucket, unless that bucket has size 1. A running total makes full-window queries O(1). `estimate(k)` answers for any sub-window k ≤ N.

## Parameters and guarantees

| Parameter | Meaning |
| --- | --- |
| `window_size` (N) | Number of most recent transactions counted |
| `max_buckets_per_size` (r) | Buckets allowed per size before merging (r ≥ 2) |

- **Relative error is at most 1/r.** With r = 2 this is the textbook 50%. Every size below the largest keeps r − 1 or r buckets, so the 1s fully inside the window outweigh the uncertainty of the oldest bucket. The worst case is when the oldest bucket has size 2.
- **Memory is O(r log N) buckets.** Each bucket stores a timestamp mod N in log2 N bits and the log of its size in log2 log2 N bits, which gives O(r log² N) bits in total. Exact counting needs N bits. These are theoretical storage estimates, not measured Python memory consumption.
- **Update time is amortized O(1).** The worst case for a single update is O(log N), when merges cascade.

A spot check with N = 10,000 over 50,000 random bits:

| r | Flag rate | Max error | Bound | Mean error | Max buckets | Bits (DGIM vs exact) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 3.5% | 0.333 | 0.500 | 0.112 | 16 | 216 vs 10,014 |
| 3 | 3.5% | 0.250 | 0.333 | 0.082 | 22 | 324 vs 10,014 |
| 5 | 3.5% | 0.167 | 0.200 | 0.051 | 32 | 504 vs 10,014 |

## Tests

```
.venv/bin/python -m unittest tests.test_dgim -v
```

The tests check four things:
- The exact counter matches a brute-force count.
- DGIM stays within the 1/r bound for full and sub-windows. The streams cover several values of N, r and flag density, plus a bursty stream that imitates an attack.
- After every update, the bucket invariants hold: bucket counts per size, ordering by age, the running total, and expiry.
- The bucket count grows logarithmically.
