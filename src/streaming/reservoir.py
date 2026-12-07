# reservoir.py
"""Reservoir sampling (Algorithm R, Vitter 1985) and the estimators used to turn an audited
sample of unflagged transactions into an estimate of missed fraud.

A validation-calibrated score threshold determines the alerts. The simulation assumes
analysts review alerts, so true positives are known. False negatives among unflagged
records are invisible without an additional audit. A reservoir
keeps a uniform random sample of k unflagged transactions from the stream in O(k) memory
without knowing the stream length; auditing only those k gives an estimate of how many
frauds the model missed.
"""

import math
import random


class ReservoirSampler:
    """Uniform random sample of at most k items from a stream of unknown length.

    The first k items fill the reservoir. Item n (n > k) replaces a random slot with
    probability k / n, so after n items every item is in the sample with probability k / n.
    Each update is O(1); memory is k items.
    """

    def __init__(self, k, seed=None, rng=None):
        if k < 1:
            raise ValueError("k must be at least 1.")
        self.k = k
        self.seen = 0
        self.sample = []
        self._random = (rng or random.Random(seed)).random

    def add(self, item):
        self.seen += 1
        if self.seen <= self.k:
            self.sample.append(item)
            return
        # Uniform slot in [0, seen); it lands inside the reservoir with probability k / seen.
        slot = int(self._random() * self.seen)
        if slot < self.k:
            self.sample[slot] = item

    def memory_items(self):
        return len(self.sample)


class TumblingWindowReservoir:
    """One reservoir per fixed-length time window, e.g. one per week of the stream.

    Items must arrive in timestamp order. When an item falls in a later window, the current
    reservoir is closed and a new one starts. All windows share one random generator, so a
    seed fixes the whole run.
    """

    def __init__(self, k, window_length, seed=None, start_time=None):
        if window_length <= 0:
            raise ValueError("window_length must be positive.")
        self.k = k
        self.window_length = window_length
        self.start_time = start_time
        self._rng = random.Random(seed)
        self.closed = []  # (window index, ReservoirSampler) of finished windows
        self.current = None
        self.current_index = None

    def add(self, timestamp, item):
        if self.start_time is None:
            self.start_time = timestamp
        index = (timestamp - self.start_time) // self.window_length
        if index != self.current_index:
            if self.current_index is not None and index < self.current_index:
                raise ValueError("Items must arrive in timestamp order.")
            if self.current is not None:
                self.closed.append((self.current_index, self.current))
            self.current = ReservoirSampler(self.k, rng=self._rng)
            self.current_index = index
        self.current.add(item)

    def windows(self):
        """(window index, sampler) for every window seen so far, the open one last."""
        if self.current is None:
            return list(self.closed)
        return self.closed + [(self.current_index, self.current)]


def wilson_interval(successes, n, population=None, z=1.96):
    """Wilson score interval for a proportion from a sample of n.

    With `population` (the number of items the sample was drawn from, without replacement),
    the finite-population correction f = (N - n) / (N - 1) scales the variance, so the
    interval shrinks to a point when the whole population is sampled.
    """
    if n < 1:
        raise ValueError("n must be at least 1.")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n.")
    p = successes / n
    correction = 1.0
    if population is not None:
        if population < n:
            raise ValueError("population must be at least n.")
        correction = (population - n) / (population - 1) if population > 1 else 0.0
    z2 = z * z * correction
    denominator = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denominator
    half_width = math.sqrt(z2) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def estimate_missed(frauds_in_sample, sample_size, population, z=1.96):
    """Estimated frauds among `population` unflagged transactions, with a confidence interval.

    The point estimate scales the sample's fraud share up to the population. The interval is
    the Wilson interval times the population, clipped to what the audit already proves: at
    least the frauds found, and at most the population minus the legitimate ones found.
    Returns (estimate, low, high).
    """
    if sample_size == 0:
        if population == 0:
            return 0.0, 0.0, 0.0
        raise ValueError("Cannot estimate from an empty sample.")
    low, high = wilson_interval(frauds_in_sample, sample_size, population, z)
    estimate = frauds_in_sample * population / sample_size
    legitimate = sample_size - frauds_in_sample
    return estimate, max(low * population, frauds_in_sample), min(high * population, population - legitimate)


def estimate_recall(true_positives, missed):
    """Recall when `missed` frauds went unflagged; NaN if there is no fraud at all."""
    total = true_positives + missed
    return true_positives / total if total > 0 else math.nan
