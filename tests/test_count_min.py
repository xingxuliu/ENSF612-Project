# test_count_min.py
import math
import random
import unittest

from src.streaming.count_min import CountMinSketch, ExactCounter, TopKTracker


def zipf_keys(length, distinct, seed):
    # Skewed key frequencies, like a few cards generating most alerts.
    rng = random.Random(seed)
    weights = [1 / (rank + 1) for rank in range(distinct)]
    keys = rng.sample(range(1_000, 100_000), distinct)
    return rng.choices(keys, weights=weights, k=length)


class CountMinSketchTest(unittest.TestCase):
    def test_never_underestimates_and_respects_bound(self):
        keys = zipf_keys(20_000, 2_000, seed=1)
        for conservative in (False, True):
            sketch = CountMinSketch.from_error(epsilon=0.01, delta=0.01, seed=3, conservative=conservative)
            exact = ExactCounter()
            for key in keys:
                sketch.add(key)
                exact.add(key)
            additive, delta = sketch.error_bound()
            violations = 0
            for key, truth in exact.counts.items():
                estimate = sketch.estimate(key)
                self.assertGreaterEqual(estimate, truth)
                violations += estimate - truth > additive
            # The bound may fail for at most a delta fraction of keys (with slack).
            self.assertLessEqual(violations / len(exact.counts), 2 * delta)

    def test_conservative_update_is_tighter(self):
        keys = zipf_keys(20_000, 2_000, seed=2)
        plain = CountMinSketch(64, 3, seed=5)
        conservative = CountMinSketch(64, 3, seed=5, conservative=True)
        exact = ExactCounter()
        for key in keys:
            plain.add(key)
            conservative.add(key)
            exact.add(key)
        plain_error = sum(plain.estimate(k) - v for k, v in exact.counts.items())
        conservative_error = sum(conservative.estimate(k) - v for k, v in exact.counts.items())
        for key, truth in exact.counts.items():
            self.assertLessEqual(conservative.estimate(key), plain.estimate(key))
            self.assertGreaterEqual(conservative.estimate(key), truth)
        self.assertLess(conservative_error, plain_error)

    def test_exact_when_no_collisions(self):
        sketch = CountMinSketch(10_000, 4, seed=0)
        for key in range(10):
            sketch.add(key, key + 1)
        for key in range(10):
            self.assertEqual(sketch.estimate(key), key + 1)

    def test_from_error_dimensions(self):
        sketch = CountMinSketch.from_error(epsilon=0.001, delta=0.05)
        self.assertEqual(sketch.width, math.ceil(math.e / 0.001))
        self.assertEqual(sketch.depth, math.ceil(math.log(20)))
        self.assertEqual(sketch.memory_bits(), sketch.width * sketch.depth * 32)


class MergeTest(unittest.TestCase):
    def test_merged_partitions_equal_sequential_sketch(self):
        keys = zipf_keys(20_000, 2_000, seed=6)
        sequential = CountMinSketch(256, 4, seed=9)
        for key in keys:
            sequential.add(key)

        # Uneven partitions, as Spark may produce, including an empty one.
        bounds = [0, 7, 7, 5_000, 12_345, 20_000]
        partials = []
        for start, end in zip(bounds, bounds[1:]):
            sketch = CountMinSketch(256, 4, seed=9)
            for key in keys[start:end]:
                sketch.add(key)
            partials.append(sketch)
        merged = partials[0]
        for sketch in partials[1:]:
            merged.merge(sketch)

        self.assertEqual(merged.table, sequential.table)
        self.assertEqual(merged.total, sequential.total)

    def test_merge_rejects_incompatible_sketches(self):
        with self.assertRaises(ValueError):
            CountMinSketch(64, 4, seed=1).merge(CountMinSketch(64, 4, seed=2))
        with self.assertRaises(ValueError):
            CountMinSketch(64, 4, seed=1).merge(CountMinSketch(128, 4, seed=1))
        with self.assertRaises(ValueError):
            CountMinSketch(64, 4, seed=1, conservative=True).merge(CountMinSketch(64, 4, seed=1, conservative=True))


class TopKTrackerTest(unittest.TestCase):
    def test_finds_heavy_hitters(self):
        keys = zipf_keys(30_000, 3_000, seed=4)
        sketch = CountMinSketch.from_error(epsilon=0.001, delta=0.01, seed=1)
        exact = ExactCounter()
        tracker = TopKTracker(10)
        for key in keys:
            sketch.add(key)
            exact.add(key)
            tracker.offer(key, sketch.estimate(key))
        true_top = {k for k, _ in sorted(exact.counts.items(), key=lambda kv: -kv[1])[:10]}
        found = {k for k, _ in tracker.top()}
        self.assertGreaterEqual(len(true_top & found), 8)


if __name__ == "__main__":
    unittest.main()
