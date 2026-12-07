# DGIM Sliding-Window Counts

`src/streaming/dgim.py` implements DGIM and an exact ring-buffer baseline. Each
transaction contributes a bit: 1 for a model alert and 0 otherwise. A query asks
how many alerts occur among the last N transactions. N is a count, not a duration.

## Representation and estimate

A bucket stores a power-of-two count of ones and the timestamp of its newest one.
Buckets are organized by size and time. A new one creates a size-1 bucket. If a
size has more than r buckets, its oldest two merge, retaining the newer timestamp.
Buckets whose newest one has left the window expire.

The estimate sums included buckets and counts half the oldest uncertain bucket
(except a size-1 bucket, whose inclusion is known). With r >= 2 the textbook
relative-error bound is 1/r. More buckets per size trade memory for accuracy.
The implementation tracks the running sum for O(1) full-window estimates.
Updates can trigger O(log N) merge steps; there are O(r log N) buckets.
Storing O(log N)-bit timestamps gives O(r log-squared N) logical bits.

The exact baseline maintains a running count and bytearray ring buffer. Its
updates and full-window queries are O(1). The memory comparison reports a
logical one-bit-per-position baseline, not the actual bytearray or Python heap.
DGIM bit counts also exclude Python object overhead.

## Experiments and tests

`stream_simulation.py` compares both counters on identical model alert streams
for N=1,000, 5,000, 20,000 and r=2,3,5. It reports error over complete windows,
logical memory, update time and agreement of an alarm at a 7.5% window alert rate.
An alarm agreement score measures agreement with exact alert counting, not
fraud detection precision or recall.

```bash
python -m unittest tests.test_dgim -v
python -m src.streaming.stream_simulation
python -m src.streaming.plot_streaming
```

Tests cover zero/one, random and bursty streams, bucket invariants, expiration,
sub-window queries and an exact brute-force reference.
