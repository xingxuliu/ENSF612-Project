# latency_utils.py
"""Spark-free helpers for stream_scoring_latency.py, kept separate so they can be unit-tested
without PySpark or Java."""

import math

import numpy as np


def parse_params(text):
    """Parse a params string from validation_runs.csv, e.g. "maxDepth=7;maxIter=50".

    Integers stay integers ("7" -> 7); values written with a decimal point or exponent
    become floats ("0.001" -> 0.001).
    """
    params = {}
    for part in (text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        key, value = part.split("=", 1)
        value = value.strip()
        try:
            params[key.strip()] = int(value)
        except ValueError:
            params[key.strip()] = float(value)
    return params


def select_best_config(rows, family, metric="validation_average_precision"):
    """Best configuration of one model family by validation average precision.

    Ties keep the first row, matching evaluate_models.py, which only replaces the best
    configuration when a later one is strictly better.
    """
    candidates = [row for row in rows if row["model"] == family]
    if not candidates:
        raise ValueError(f"No validation runs for model '{family}'.")
    best = candidates[0]
    for row in candidates[1:]:
        if float(row[metric]) > float(best[metric]):
            best = row
    return {
        "model": family,
        "feature_set": best["feature_set"],
        "class_weighting": best["class_weighting"],
        "weighted": best["class_weighting"] == "balanced",
        "params": parse_params(best["params"]),
        "params_text": best["params"],
        "num_features": int(best["num_features"]),
        "recorded_validation_average_precision": float(best[metric]),
    }


def plan_batches(num_rows, batch_size, max_batches=None):
    """(start, end) row ranges of consecutive micro-batches; the last one may be shorter.

    With max_batches, only the first max_batches batches are returned.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be at least 1.")
    bounds = []
    for start in range(0, num_rows, batch_size):
        if max_batches is not None and len(bounds) == max_batches:
            break
        bounds.append((start, min(start + batch_size, num_rows)))
    return bounds


def effective_warmup(num_batches, warmup):
    """Warm-up batches to exclude: at most `warmup`, and never more than a quarter of the run."""
    return max(0, min(warmup, num_batches // 4))


def latency_summary(batch_seconds, batch_sizes, warmup):
    """Latency and throughput statistics of one replay, excluding warm-up batches."""
    seconds = np.asarray(batch_seconds, dtype=float)
    sizes = np.asarray(batch_sizes, dtype=int)
    if len(seconds) != len(sizes):
        raise ValueError("batch_seconds and batch_sizes must have the same length.")
    if len(seconds) == 0:
        raise ValueError("No batches to summarize.")

    skipped = effective_warmup(len(seconds), warmup)
    measured = seconds[skipped:]
    measured_sizes = sizes[skipped:]
    milliseconds = measured * 1000.0
    transactions = int(measured_sizes.sum())
    busy_seconds = float(measured.sum())
    return {
        "batches_run": int(len(seconds)),
        "warmup_batches": int(skipped),
        "measured_batches": int(len(measured)),
        "transactions_measured": transactions,
        "p50_ms": round(float(np.percentile(milliseconds, 50)), 3),
        "p95_ms": round(float(np.percentile(milliseconds, 95)), 3),
        "p99_ms": round(float(np.percentile(milliseconds, 99)), 3),
        "max_ms": round(float(milliseconds.max()), 3),
        "mean_ms": round(float(milliseconds.mean()), 3),
        "mean_ms_per_transaction": round(busy_seconds * 1000.0 / transactions, 4),
        "throughput_tx_per_s": round(transactions / busy_seconds, 1) if busy_seconds > 0 else math.inf,
        "total_seconds": round(float(seconds.sum()), 3),
    }


def nan_to_none(values):
    """Replace NaN (numpy's missing value) with None (Spark's null)."""
    return [None if value is None or (isinstance(value, float) and math.isnan(value)) else value
            for value in values]


def score_agreement(reference, candidate, threshold):
    """Compare two {TransactionID: score} maps scored by the same model.

    Returns the number of shared transactions, the largest absolute score difference,
    and the fraction of shared transactions that get the same flag at `threshold`.
    """
    unknown = set(candidate) - set(reference)
    if unknown:
        raise ValueError(f"{len(unknown)} candidate transactions are missing from the reference.")
    shared = list(candidate)
    if not shared:
        raise ValueError("No transactions to compare.")
    ref = np.array([reference[key] for key in shared], dtype=float)
    cand = np.array([candidate[key] for key in shared], dtype=float)
    return {
        "compared_transactions": len(shared),
        "max_abs_score_difference": float(np.max(np.abs(ref - cand))),
        "flag_agreement": float(np.mean((ref >= threshold) == (cand >= threshold))),
    }
