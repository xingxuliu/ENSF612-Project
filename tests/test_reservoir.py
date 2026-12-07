# test_reservoir.py
import math
import random
import unittest

from src.streaming.reservoir import (
    ReservoirSampler,
    TumblingWindowReservoir,
    estimate_missed,
    estimate_recall,
    wilson_interval,
)


class ReservoirSamplerTest(unittest.TestCase):
    def test_keeps_everything_until_full(self):
        sampler = ReservoirSampler(10, seed=0)
        for item in range(7):
            sampler.add(item)
        self.assertEqual(sampler.sample, list(range(7)))
        self.assertEqual(sampler.seen, 7)

    def test_size_never_exceeds_k(self):
        sampler = ReservoirSampler(25, seed=1)
        for item in range(5_000):
            sampler.add(item)
            self.assertLessEqual(len(sampler.sample), 25)
        self.assertEqual(sampler.memory_items(), 25)
        self.assertEqual(sampler.seen, 5_000)
        self.assertEqual(len(set(sampler.sample)), 25)  # no item is kept twice

    def test_every_item_equally_likely(self):
        # After n items each one is in the sample with probability k / n = 0.25.
        k, n, trials = 5, 20, 20_000
        hits = [0] * n
        rng = random.Random(7)
        for _ in range(trials):
            sampler = ReservoirSampler(k, rng=rng)
            for item in range(n):
                sampler.add(item)
            for item in sampler.sample:
                hits[item] += 1
        # One standard deviation is about 0.003, so 0.02 is a loose bound.
        for item, count in enumerate(hits):
            self.assertAlmostEqual(count / trials, k / n, delta=0.02, msg=f"item {item}")

    def test_same_seed_same_sample(self):
        def run(seed):
            sampler = ReservoirSampler(50, seed=seed)
            for item in range(10_000):
                sampler.add(item)
            return sampler.sample

        self.assertEqual(run(3), run(3))
        self.assertNotEqual(run(3), run(4))

    def test_rejects_empty_reservoir(self):
        with self.assertRaises(ValueError):
            ReservoirSampler(0)


class TumblingWindowReservoirTest(unittest.TestCase):
    def test_one_reservoir_per_window(self):
        reservoir = TumblingWindowReservoir(k=3, window_length=10, seed=0)
        timestamps = [100, 101, 105, 109, 110, 115, 130, 131]
        for item, timestamp in enumerate(timestamps):
            reservoir.add(timestamp, item)
        windows = reservoir.windows()
        # The first timestamp sets the window start, so windows are [100, 110), [110, 120), [130, 140).
        self.assertEqual([index for index, _ in windows], [0, 1, 3])
        self.assertEqual([sampler.seen for _, sampler in windows], [4, 2, 2])
        self.assertEqual(windows[1][1].sample, [4, 5])
        self.assertEqual(sum(sampler.seen for _, sampler in windows), len(timestamps))
        for _, sampler in windows:
            self.assertLessEqual(len(sampler.sample), 3)

    def test_rejects_out_of_order(self):
        reservoir = TumblingWindowReservoir(k=3, window_length=10, start_time=0)
        reservoir.add(25, "a")
        with self.assertRaises(ValueError):
            reservoir.add(5, "b")


class EstimatorTest(unittest.TestCase):
    def test_wilson_known_values(self):
        low, high = wilson_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 1.96 ** 2 / (10 + 1.96 ** 2), places=6)  # 0.2775
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=4)
        self.assertAlmostEqual(high, 0.5962, places=4)

    def test_finite_population_correction(self):
        plain = wilson_interval(5, 100)
        corrected = wilson_interval(5, 100, population=200)
        self.assertLess(corrected[1] - corrected[0], plain[1] - plain[0])
        # Very large population: almost no correction.
        huge = wilson_interval(5, 100, population=10 ** 9)
        self.assertAlmostEqual(huge[0], plain[0], places=6)
        self.assertAlmostEqual(huge[1], plain[1], places=6)
        # Whole population sampled: the proportion is known exactly.
        self.assertEqual(wilson_interval(5, 100, population=100), (0.05, 0.05))

    def test_estimate_missed(self):
        estimate, low, high = estimate_missed(1, 4, 1_000)
        self.assertEqual(estimate, 250.0)
        self.assertLess(low, estimate)
        self.assertGreater(high, estimate)
        # Interval never goes below the frauds already found or above what is still possible.
        estimate, low, high = estimate_missed(0, 50, 60)
        self.assertEqual((estimate, low), (0.0, 0.0))
        self.assertLessEqual(high, 10)
        for value in estimate_missed(7, 100, 100):  # whole population audited: exact
            self.assertAlmostEqual(value, 7.0, places=9)
        self.assertEqual(estimate_missed(0, 0, 0), (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            estimate_missed(0, 0, 10)

    def test_estimate_recall(self):
        self.assertEqual(estimate_recall(30, 70), 0.3)
        self.assertEqual(estimate_recall(30, 0), 1.0)
        self.assertTrue(math.isnan(estimate_recall(0, 0)))


if __name__ == "__main__":
    unittest.main()
