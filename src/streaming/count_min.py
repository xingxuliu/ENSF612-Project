# count_min.py
"""Count-Min Sketch (Cormode and Muthukrishnan, 2005) for per-key counts in a stream.

Used to count model-flagged transactions per card (card1) in fixed memory, and to
track the cards with the most alerts. An exact dictionary serves as the baseline.

With width w = ceil(e / epsilon) and depth d = ceil(ln(1 / delta)), a fixed key in an
insertion-only stream satisfies true <= estimate <= true + epsilon * total with
probability at least 1 - delta over the hash choices; this is not a simultaneous
guarantee for all keys.
"""

import math
import random


MERSENNE_PRIME = (1 << 61) - 1


class CountMinSketch:
    """A d x w array of counters with one pairwise-independent hash per row.

    With `conservative=True` (conservative update), an increment only raises counters
    that are below the new minimum estimate. This never underestimates and usually
    reduces overestimation, at the cost of reading the row minimum on every update.
    """

    def __init__(self, width, depth, seed=0, conservative=False):
        if width < 1 or depth < 1:
            raise ValueError("width and depth must be at least 1.")
        self.width = width
        self.depth = depth
        self.conservative = conservative
        self.table = [[0] * width for _ in range(depth)]
        self.total = 0
        rng = random.Random(seed)
        # h(x) = ((a * x + b) mod p) mod w, a pairwise-independent family.
        self.hashes = [(rng.randrange(1, MERSENNE_PRIME), rng.randrange(0, MERSENNE_PRIME)) for _ in range(depth)]

    @classmethod
    def from_error(cls, epsilon, delta, seed=0, conservative=False):
        return cls(math.ceil(math.e / epsilon), math.ceil(math.log(1 / delta)), seed, conservative)

    def _columns(self, key):
        return [((a * key + b) % MERSENNE_PRIME) % self.width for a, b in self.hashes]

    def add(self, key, count=1):
        columns = self._columns(key)
        self.total += count
        if self.conservative:
            target = min(row[c] for row, c in zip(self.table, columns)) + count
            for row, c in zip(self.table, columns):
                if row[c] < target:
                    row[c] = target
        else:
            for row, c in zip(self.table, columns):
                row[c] += count
        return columns

    def estimate(self, key):
        return min(row[c] for row, c in zip(self.table, self._columns(key)))

    def merge(self, other):
        """Add another sketch built with the same width, depth and seed.

        Counter-wise addition makes Count-Min mergeable: sketches built on disjoint parts
        of a stream sum to exactly the sketch of the whole stream, so the work can be
        split across Spark partitions. This holds for standard update only; merged
        conservative-update sketches still never underestimate but can differ from a
        sketch built in one pass.
        """
        if (self.width, self.depth, self.hashes) != (other.width, other.depth, other.hashes):
            raise ValueError("Only sketches with the same width, depth and hash functions can be merged.")
        if self.conservative or other.conservative:
            raise ValueError("Merging is exact only for standard-update sketches.")
        for row, other_row in zip(self.table, other.table):
            for c, value in enumerate(other_row):
                row[c] += value
        self.total += other.total
        return self

    def error_bound(self):
        """Additive error epsilon * total, holding with probability 1 - delta."""
        epsilon = math.e / self.width
        delta = math.exp(-self.depth)
        return epsilon * self.total, delta

    def memory_bits(self, counter_bits=32):
        return self.width * self.depth * counter_bits


class ExactCounter:
    """Exact per-key counts in a dictionary; memory grows with the number of distinct keys."""

    def __init__(self):
        self.counts = {}
        self.total = 0

    def add(self, key, count=1):
        self.counts[key] = self.counts.get(key, 0) + count
        self.total += count

    def estimate(self, key):
        return self.counts.get(key, 0)

    def memory_bits(self, key_bits=32, counter_bits=32):
        return len(self.counts) * (key_bits + counter_bits)


class TopKTracker:
    """Keeps the k keys with the largest estimated counts seen so far."""

    def __init__(self, k):
        self.k = k
        self.candidates = {}

    def offer(self, key, estimate):
        if key in self.candidates or len(self.candidates) < self.k:
            self.candidates[key] = estimate
            return
        smallest = min(self.candidates, key=self.candidates.get)
        if estimate > self.candidates[smallest]:
            del self.candidates[smallest]
            self.candidates[key] = estimate

    def top(self):
        return sorted(self.candidates.items(), key=lambda item: (-item[1], item[0]))
