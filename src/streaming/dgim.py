# dgim.py
"""Sliding-window counting of 1-bits: the DGIM approximation and an exact baseline.

Both counters consume a stream of bits (1 = transaction flagged by the model) and
answer "how many 1s are among the most recent N bits?".

DGIM (Datar, Gionis, Indyk, Motwani, 2002; MMDS ch. 4.6) keeps O(r log N) buckets.
Each bucket stores the timestamp of its most recent 1 and a power-of-two size.
Allowing up to r buckets of each size bounds the relative error by 1/r.
"""

import math
from collections import deque


class DGIM:
    """DGIM approximate counter over a sliding window of the last `window_size` bits.

    `max_buckets_per_size` is r. When r + 1 buckets of one size exist, the two oldest
    merge into one bucket of twice the size. r = 2 is the textbook configuration with a
    50% worst-case relative error; larger r trades memory for accuracy (error <= 1/r).
    """

    def __init__(self, window_size, max_buckets_per_size=2):
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        if max_buckets_per_size < 2:
            raise ValueError("max_buckets_per_size must be at least 2.")

        self.window_size = window_size
        self.r = max_buckets_per_size
        self.time = 0
        # levels[k] holds timestamps of buckets of size 2**k, oldest on the left.
        self.levels = []
        self.total = 0  # Sum of all bucket sizes, so a full-window query is O(1).
        self.bucket_count = 0
        self.max_bucket_count = 0

    def update(self, bit):
        self.time += 1
        self._expire()

        if bit:
            self._add_bucket(0, self.time)
            self.total += 1
            self._merge_from(0)

        self.max_bucket_count = max(self.max_bucket_count, self.bucket_count)

    def _expire(self):
        # Only the oldest bucket can leave the window per step, and it lives in the
        # largest non-empty level.
        while self.levels and not self.levels[-1]:
            self.levels.pop()
        if self.levels and self.levels[-1][0] <= self.time - self.window_size:
            self.levels[-1].popleft()
            self.total -= 1 << (len(self.levels) - 1)
            self.bucket_count -= 1
            while self.levels and not self.levels[-1]:
                self.levels.pop()

    def _add_bucket(self, level, timestamp):
        if level == len(self.levels):
            self.levels.append(deque())
        self.levels[level].append(timestamp)
        self.bucket_count += 1

    def _merge_from(self, level):
        while level < len(self.levels) and len(self.levels[level]) > self.r:
            self.levels[level].popleft()
            # The merged bucket keeps the timestamp of the newer of the two.
            newer = self.levels[level].popleft()
            self.bucket_count -= 2
            self._add_bucket(level + 1, newer)
            level += 1

    def estimate(self, k=None):
        """Estimate the number of 1s among the last k bits (default: the whole window)."""
        if k is None:
            k = self.window_size
        if not 1 <= k <= self.window_size:
            raise ValueError("k must be between 1 and window_size.")

        if k == self.window_size:
            if not self.levels:
                return 0.0
            oldest_size = 1 << (len(self.levels) - 1)
            return self.total - (oldest_size / 2 if oldest_size > 1 else 0)

        # Walk buckets from newest to oldest until one falls outside the last k bits.
        cutoff = self.time - k
        total = 0
        oldest_size = 0
        for level, timestamps in enumerate(self.levels):
            size = 1 << level
            for timestamp in reversed(timestamps):
                if timestamp <= cutoff:
                    break
                total += size
                oldest_size = size
            else:
                continue
            break
        return total - (oldest_size / 2 if oldest_size > 1 else 0)

    def memory_bits(self):
        """Theoretical storage: each bucket stores a timestamp mod N and log2 of its size."""
        timestamp_bits = max(1, math.ceil(math.log2(self.window_size + 1)))
        size_bits = max(1, math.ceil(math.log2(timestamp_bits + 1)))
        return self.bucket_count * (timestamp_bits + size_bits)

    @staticmethod
    def error_bound(max_buckets_per_size):
        return 1 / max_buckets_per_size


class ExactWindowCounter:
    """Exact count of 1s in the last `window_size` bits using a ring buffer of N bits."""

    def __init__(self, window_size):
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        self.window_size = window_size
        self.buffer = bytearray(window_size)
        self.position = 0
        self.count = 0
        self.time = 0

    def update(self, bit):
        bit = 1 if bit else 0
        self.count += bit - self.buffer[self.position]
        self.buffer[self.position] = bit
        self.position = (self.position + 1) % self.window_size
        self.time += 1

    def estimate(self, k=None):
        if k is None or k == self.window_size:
            return self.count
        if not 1 <= k <= self.window_size:
            raise ValueError("k must be between 1 and window_size.")
        # O(k) scan; only used for spot checks on sub-windows.
        return sum(self.buffer[(self.position - 1 - i) % self.window_size] for i in range(min(k, self.time)))

    def memory_bits(self):
        # One bit per position plus a counter; the bytearray is 8x this in practice.
        return self.window_size + max(1, math.ceil(math.log2(self.window_size + 1)))
