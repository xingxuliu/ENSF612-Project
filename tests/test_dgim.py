# test_dgim.py
import math
import random
import unittest

from src.streaming.dgim import DGIM, ExactWindowCounter


def bursty_stream(length, seed):
    # Alternating quiet and burst periods, similar to an alert stream during an attack.
    rng = random.Random(seed)
    bits = []
    while len(bits) < length:
        rate = rng.choice([0.01, 0.05, 0.5, 0.95])
        bits.extend(int(rng.random() < rate) for _ in range(rng.randint(10, 500)))
    return bits[:length]


class ExactWindowCounterTest(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = random.Random(0)
        bits = [int(rng.random() < 0.3) for _ in range(2_000)]
        counter = ExactWindowCounter(100)
        for i, bit in enumerate(bits):
            counter.update(bit)
            window = bits[max(0, i - 99): i + 1]
            self.assertEqual(counter.estimate(), sum(window))
            self.assertEqual(counter.estimate(10), sum(bits[max(0, i - 9): i + 1]))


class DGIMTest(unittest.TestCase):
    def check_stream(self, bits, window_size, r, sub_windows=()):
        dgim = DGIM(window_size, r)
        exact = ExactWindowCounter(window_size)
        bound = DGIM.error_bound(r)
        for bit in bits:
            dgim.update(bit)
            exact.update(bit)
            for k in (window_size, *sub_windows):
                truth = exact.estimate(k)
                estimate = dgim.estimate(k)
                if truth == 0:
                    self.assertEqual(estimate, 0)
                else:
                    self.assertLessEqual(abs(estimate - truth) / truth, bound + 1e-12,
                                         f"t={dgim.time} k={k} r={r} est={estimate} truth={truth}")
            self.check_invariants(dgim)
        return dgim

    def check_invariants(self, dgim):
        previous_newest = None
        for level, timestamps in enumerate(dgim.levels):
            is_largest = level == len(dgim.levels) - 1
            # Each size below the largest keeps r-1 or r buckets; the largest keeps 1..r.
            low = 1 if is_largest else dgim.r - 1
            self.assertTrue(low <= len(timestamps) <= dgim.r, (level, len(timestamps)))
            # Buckets get older as sizes grow.
            if previous_newest is not None and timestamps:
                self.assertLess(timestamps[-1], previous_newest)
            if timestamps:
                previous_newest = timestamps[0]
                self.assertGreater(timestamps[0], dgim.time - dgim.window_size)
        self.assertEqual(dgim.total, sum(len(t) << level for level, t in enumerate(dgim.levels)))
        self.assertEqual(dgim.bucket_count, sum(len(t) for t in dgim.levels))

    def test_all_ones_and_all_zeros(self):
        self.check_stream([1] * 1_000, 64, 2)
        dgim = self.check_stream([0] * 500, 64, 2)
        self.assertEqual(dgim.estimate(), 0)
        self.assertEqual(dgim.bucket_count, 0)

    def test_error_bound_random_streams(self):
        for r in (2, 3, 5):
            for window_size in (1, 7, 100, 1_000):
                for density in (0.035, 0.3, 0.9):
                    rng = random.Random(window_size * 31 + r)
                    bits = [int(rng.random() < density) for _ in range(3 * window_size + 500)]
                    self.check_stream(bits, window_size, r, sub_windows=(max(1, window_size // 3),))

    def test_error_bound_bursty_stream(self):
        for r in (2, 4):
            self.check_stream(bursty_stream(20_000, seed=r), 2_000, r)

    def test_bucket_count_is_logarithmic(self):
        window_size = 10_000
        for r in (2, 3, 5):
            dgim = DGIM(window_size, r)
            for _ in range(3 * window_size):
                dgim.update(1)
            # At most r buckets per size and about log2(N) sizes.
            self.assertLessEqual(dgim.max_bucket_count, r * (math.floor(math.log2(window_size)) + 2))

    def test_memory_smaller_than_exact_for_large_windows(self):
        window_size = 100_000
        dgim = DGIM(window_size, 2)
        exact = ExactWindowCounter(window_size)
        for bit in bursty_stream(window_size, seed=7):
            dgim.update(bit)
            exact.update(bit)
        self.assertLess(dgim.memory_bits(), exact.memory_bits() / 50)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            DGIM(0)
        with self.assertRaises(ValueError):
            DGIM(10, 1)
        with self.assertRaises(ValueError):
            DGIM(10).estimate(11)


if __name__ == "__main__":
    unittest.main()
