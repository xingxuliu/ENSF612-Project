# stream_simulation.py
"""Replay the scored test split as a transaction stream and compare streaming summaries
with exact baselines.

Input: results/streaming/stream_<model>.csv from score_stream.py, already in
TransactionDT order. Each row is one arriving transaction; `flagged` is the model alert.

Experiments
1. DGIM vs exact sliding-window counting of flagged transactions among the last N,
   for several N and r: estimation error, memory, update time, and agreement of a
   window alert-rate alarm.
2. Count-Min Sketch vs an exact dictionary for flagged counts per card (card1):
   overestimation, memory, update time, and recovery of the top-10 alerted cards.
"""

import argparse
import csv
import time

import numpy as np

from src.data.data_preprocessing import ROOT
from src.streaming.count_min import CountMinSketch, ExactCounter, TopKTracker
from src.streaming.dgim import DGIM, ExactWindowCounter


STREAM_DIR = ROOT / "results" / "streaming"
MODEL_NAMES = ("logistic_regression", "gbt")
WINDOW_SIZES = (1_000, 5_000, 20_000)
BUCKET_LIMITS = (2, 3, 5)
# Alarm when more than 1.5x the 5% review budget is flagged within the window.
ALARM_RATE = 0.075
TIMELINE_WINDOW = 5_000
TIMELINE_EVERY = 25
CMS_WIDTHS = (32, 64, 128, 256, 512, 1024)
CMS_DEPTHS = (2, 4)
TOP_K = 10


def load_stream(model):
    path = STREAM_DIR / f"stream_{model}.csv"
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    times = [int(row["TransactionDT"]) for row in rows]
    if times != sorted(times):
        raise ValueError(f"{path.name} is not in TransactionDT order.")
    flags = [int(row["flagged"]) for row in rows]
    labels = [int(row["isFraud"]) for row in rows]
    cards = [int(row["card1"]) for row in rows]
    return flags, labels, cards, times


def time_updates(counter, bits):
    start = time.perf_counter_ns()
    update = counter.update
    for bit in bits:
        update(bit)
    return (time.perf_counter_ns() - start) / len(bits)


def dgim_experiment(model, flags):
    results = []
    for window_size in WINDOW_SIZES:
        alarm_count = ALARM_RATE * window_size
        for r in BUCKET_LIMITS:
            dgim = DGIM(window_size, r)
            exact = ExactWindowCounter(window_size)
            relative_errors = []
            absolute_errors = []
            max_dgim_bits = 0
            alarms = {"tp": 0, "fp": 0, "fn": 0, "exact": 0}

            for step, bit in enumerate(flags, start=1):
                dgim.update(bit)
                exact.update(bit)
                max_dgim_bits = max(max_dgim_bits, dgim.memory_bits())
                if step < window_size:
                    continue  # Evaluate only full windows.
                truth = exact.estimate()
                estimate = dgim.estimate()
                absolute_errors.append(abs(estimate - truth))
                if truth:
                    relative_errors.append(abs(estimate - truth) / truth)
                exact_alarm = truth > alarm_count
                dgim_alarm = estimate > alarm_count
                alarms["exact"] += exact_alarm
                alarms["tp"] += exact_alarm and dgim_alarm
                alarms["fp"] += dgim_alarm and not exact_alarm
                alarms["fn"] += exact_alarm and not dgim_alarm

            relative_errors = np.array(relative_errors)
            # Undefined (blank) when DGIM never alarmed or the exact count never crossed the line.
            raised = alarms["tp"] + alarms["fp"]
            alarm_precision = round(alarms["tp"] / raised, 4) if raised else None
            alarm_recall = round(alarms["tp"] / alarms["exact"], 4) if alarms["exact"] else None
            results.append({
                "model": model,
                "window_size": window_size,
                "r": r,
                "error_bound": DGIM.error_bound(r),
                "evaluated_windows": len(absolute_errors),
                "mean_relative_error": round(float(relative_errors.mean()), 5),
                "p95_relative_error": round(float(np.quantile(relative_errors, 0.95)), 5),
                "max_relative_error": round(float(relative_errors.max()), 5),
                "mean_absolute_error": round(float(np.mean(absolute_errors)), 3),
                "max_buckets": dgim.max_bucket_count,
                "dgim_max_memory_bits": max_dgim_bits,
                "exact_memory_bits": exact.memory_bits(),
                "memory_ratio": round(max_dgim_bits / exact.memory_bits(), 5),
                "dgim_update_ns": round(time_updates(DGIM(window_size, r), flags), 1),
                "exact_update_ns": round(time_updates(ExactWindowCounter(window_size), flags), 1),
                "exact_alarm_windows": alarms["exact"],
                "dgim_alarm_windows": raised,
                "alarm_precision": alarm_precision,
                "alarm_recall": alarm_recall,
            })
            print(results[-1])
    return results


def timeline(model, flags, labels, times):
    dgim_low = DGIM(TIMELINE_WINDOW, BUCKET_LIMITS[0])
    dgim_high = DGIM(TIMELINE_WINDOW, BUCKET_LIMITS[-1])
    exact = ExactWindowCounter(TIMELINE_WINDOW)
    fraud = ExactWindowCounter(TIMELINE_WINDOW)
    rows = []
    for step, (bit, label, moment) in enumerate(zip(flags, labels, times), start=1):
        dgim_low.update(bit)
        dgim_high.update(bit)
        exact.update(bit)
        fraud.update(label)
        if step >= TIMELINE_WINDOW and step % TIMELINE_EVERY == 0:
            rows.append({
                "model": model,
                "step": step,
                "TransactionDT": moment,
                "exact_flagged": exact.estimate(),
                f"dgim_r{BUCKET_LIMITS[0]}": dgim_low.estimate(),
                f"dgim_r{BUCKET_LIMITS[-1]}": dgim_high.estimate(),
                "true_fraud_in_window": fraud.estimate(),
            })
    return rows


def count_min_experiment(model, flags, cards):
    flagged_cards = [card for card, bit in zip(cards, flags) if bit]
    exact = ExactCounter()
    for card in flagged_cards:
        exact.add(card)
    true_top = {card for card, _ in sorted(exact.counts.items(), key=lambda item: (-item[1], item[0]))[:TOP_K]}

    start = time.perf_counter_ns()
    timing = ExactCounter()
    for card in flagged_cards:
        timing.add(card)
    exact_ns = (time.perf_counter_ns() - start) / len(flagged_cards)

    results = []
    for depth in CMS_DEPTHS:
        for width in CMS_WIDTHS:
            for conservative in (False, True):
                sketch = CountMinSketch(width, depth, seed=42, conservative=conservative)
                tracker = TopKTracker(TOP_K)
                start = time.perf_counter_ns()
                for card in flagged_cards:
                    sketch.add(card)
                update_ns = (time.perf_counter_ns() - start) / len(flagged_cards)
                # Top-k tracking is a second pass so it does not distort update timing.
                replay = CountMinSketch(width, depth, seed=42, conservative=conservative)
                for card in flagged_cards:
                    replay.add(card)
                    tracker.offer(card, replay.estimate(card))

                over = np.array([sketch.estimate(card) - count for card, count in exact.counts.items()])
                found_top = {card for card, _ in tracker.top()}
                additive_bound, delta = sketch.error_bound()
                results.append({
                    "model": model,
                    "width": width,
                    "depth": depth,
                    "conservative": conservative,
                    "flagged_transactions": len(flagged_cards),
                    "distinct_flagged_cards": len(exact.counts),
                    "mean_overestimate": round(float(over.mean()), 3),
                    "max_overestimate": int(over.max()),
                    "exact_fraction": round(float(np.mean(over == 0)), 4),
                    "bound_epsilon_total": round(additive_bound, 1),
                    "bound_delta": round(delta, 4),
                    "bound_violation_fraction": round(float(np.mean(over > additive_bound)), 4),
                    "top10_recall": len(true_top & found_top) / TOP_K,
                    "cms_memory_bits": sketch.memory_bits(),
                    "exact_memory_bits": exact.memory_bits(),
                    "cms_update_ns": round(update_ns, 1),
                    "exact_update_ns": round(exact_ns, 1),
                })
                print(results[-1])
    return results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def main(models):
    dgim_rows, timeline_rows, cms_rows = [], [], []
    for model in models:
        flags, labels, cards, times = load_stream(model)
        print(f"{model}: {len(flags):,} transactions, {sum(flags):,} flagged")
        dgim_rows += dgim_experiment(model, flags)
        timeline_rows += timeline(model, flags, labels, times)
        cms_rows += count_min_experiment(model, flags, cards)

    write_csv(STREAM_DIR / "dgim_results.csv", dgim_rows)
    write_csv(STREAM_DIR / "dgim_timeline.csv", timeline_rows)
    write_csv(STREAM_DIR / "count_min_results.csv", cms_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay scored transactions through DGIM and Count-Min.")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    main(parser.parse_args().models)
