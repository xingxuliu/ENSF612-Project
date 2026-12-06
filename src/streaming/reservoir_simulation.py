# reservoir_simulation.py
"""Estimate how many frauds the model missed by auditing a reservoir sample of the
transactions it did not flag, and compare the estimate with the true count.

Input: results/streaming/stream_<model>.csv from score_stream.py, the same alert streams
that stream_simulation.py replays through DGIM and Count-Min. Flagged transactions are
reviewed, so true positives are known; unflagged ones are never reviewed, so missed fraud
(false negatives) is invisible without an audit. Every unflagged transaction is offered to
a reservoir of k slots; analysts audit only those k.

Experiments
1. One reservoir over the whole test stream, for several k and many random seeds:
   error of the missed-fraud and recall estimates, how often the 95% interval contains
   the truth, interval width, update time, and audit cost (k reviews instead of every
   unflagged transaction).
2. One reservoir per week (tumbling windows): weekly missed-fraud estimates next to the
   true weekly count, the monitoring view that pairs with the DGIM alert-count timeline.
"""

import argparse
import csv
import time

import numpy as np

from src.streaming.reservoir import ReservoirSampler, TumblingWindowReservoir, estimate_missed, estimate_recall
from src.streaming.stream_simulation import MODEL_NAMES, STREAM_DIR, load_stream, write_csv


K_VALUES = (100, 500, 1_000, 2_000, 5_000)
SEEDS = 1_000  # 200 left about +-1.5 points of noise in the 95% coverage estimate.
WINDOW_SECONDS = 7 * 24 * 3600  # TransactionDT is in seconds.
WINDOW_K = 1_000
TIMING_REPEATS = 5


def audit(sample, labels):
    """Frauds found when analysts review the sampled transactions."""
    return sum(labels[index] for index in sample)


def summarize(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(np.quantile(values, 0.05)), float(np.quantile(values, 0.95))


def update_ns(k, items):
    # Best of a few passes, so a background hiccup does not dominate.
    best = float("inf")
    for seed in range(TIMING_REPEATS):
        sampler = ReservoirSampler(k, seed=seed)
        add = sampler.add
        start = time.perf_counter_ns()
        for item in items:
            add(item)
        best = min(best, (time.perf_counter_ns() - start) / len(items))
    return best


def uniform_experiment(model, flags, labels, seeds):
    unflagged = [index for index, flag in enumerate(flags) if not flag]
    population = len(unflagged)
    true_missed = audit(unflagged, labels)
    true_positives = sum(label for flag, label in zip(flags, labels) if flag)
    true_recall = estimate_recall(true_positives, true_missed)

    results = []
    for k in K_VALUES:
        estimates, recalls, widths, covered, empty = [], [], [], 0, 0
        for seed in range(seeds):
            sampler = ReservoirSampler(k, seed=seed)
            add = sampler.add
            for index in unflagged:
                add(index)
            found = audit(sampler.sample, labels)
            estimate, low, high = estimate_missed(found, len(sampler.sample), population)
            estimates.append(estimate)
            recalls.append(estimate_recall(true_positives, estimate))
            widths.append(high - low)
            covered += low <= true_missed <= high
            empty += found == 0

        errors = np.abs(np.array(estimates) - true_missed) / true_missed
        mean_estimate, p05_estimate, p95_estimate = summarize(estimates)
        mean_recall, p05_recall, p95_recall = summarize(recalls)
        results.append({
            "model": model,
            "k": k,
            "seeds": seeds,
            "transactions": len(flags),
            "unflagged_transactions": population,
            "audit_fraction": round(k / population, 5),
            "true_positives": true_positives,
            "true_missed": true_missed,
            "true_miss_rate": round(true_missed / population, 5),
            "mean_estimate": round(mean_estimate, 1),
            "p05_estimate": round(p05_estimate, 1),
            "p95_estimate": round(p95_estimate, 1),
            "relative_bias": round((mean_estimate - true_missed) / true_missed, 4),
            "mean_relative_error": round(float(errors.mean()), 4),
            "p95_relative_error": round(float(np.quantile(errors, 0.95)), 4),
            "ci_coverage": round(covered / seeds, 4),
            "mean_ci_width": round(float(np.mean(widths)), 1),
            "zero_fraud_samples": round(empty / seeds, 4),
            "true_recall": round(true_recall, 4),
            "mean_estimated_recall": round(mean_recall, 4),
            "p05_estimated_recall": round(p05_recall, 4),
            "p95_estimated_recall": round(p95_recall, 4),
            "reservoir_memory_items": k,
            "exact_memory_items": population,
            "reservoir_update_ns": round(update_ns(k, unflagged), 1),
        })
        print(results[-1])
    return results


def window_experiment(model, flags, labels, times, seeds):
    origin = times[0]
    exact = {}
    for flag, label, moment in zip(flags, labels, times):
        window = exact.setdefault((moment - origin) // WINDOW_SECONDS, {
            "transactions": 0, "flagged": 0, "true_positives": 0, "unflagged": 0, "missed": 0,
            "first": moment, "last": moment,
        })
        window["transactions"] += 1
        window["last"] = moment
        if flag:
            window["flagged"] += 1
            window["true_positives"] += label
        else:
            window["unflagged"] += 1
            window["missed"] += label

    runs = {index: {"estimates": [], "recalls": [], "covered": 0} for index in exact}
    for seed in range(seeds):
        reservoir = TumblingWindowReservoir(WINDOW_K, WINDOW_SECONDS, seed=seed, origin=origin)
        for index, (flag, moment) in enumerate(zip(flags, times)):
            if not flag:
                reservoir.add(moment, index)
        for window, sampler in reservoir.windows():
            truth = exact[window]
            estimate, low, high = estimate_missed(audit(sampler.sample, labels), len(sampler.sample), sampler.seen)
            run = runs[window]
            run["estimates"].append(estimate)
            run["recalls"].append(estimate_recall(truth["true_positives"], estimate))
            run["covered"] += low <= truth["missed"] <= high

    rows = []
    for window in sorted(exact):
        truth, run = exact[window], runs[window]
        if not run["estimates"]:
            continue  # A window with no unflagged transactions has nothing to audit.
        mean_estimate, p05_estimate, p95_estimate = summarize(run["estimates"])
        mean_recall, p05_recall, p95_recall = summarize(run["recalls"])
        rows.append({
            "model": model,
            "window": int(window) + 1,
            "start_day": round(window * WINDOW_SECONDS / 86_400, 1),
            "days_covered": round((truth["last"] - truth["first"]) / 86_400, 2),
            "transactions": truth["transactions"],
            "flagged": truth["flagged"],
            "unflagged": truth["unflagged"],
            "sample_size": min(WINDOW_K, truth["unflagged"]),
            "true_positives": truth["true_positives"],
            "true_missed": truth["missed"],
            "mean_estimate": round(mean_estimate, 1),
            "p05_estimate": round(p05_estimate, 1),
            "p95_estimate": round(p95_estimate, 1),
            "ci_coverage": round(run["covered"] / seeds, 4),
            "true_recall": round(estimate_recall(truth["true_positives"], truth["missed"]), 4),
            "mean_estimated_recall": round(mean_recall, 4),
            "p05_estimated_recall": round(p05_recall, 4),
            "p95_estimated_recall": round(p95_recall, 4),
        })
        print(rows[-1])
    return rows


def read_rows(name):
    with (STREAM_DIR / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_accuracy(rows):
    from src.streaming.plot_streaming import MODEL_LABELS, SERIES, TEXT_SECONDARY, plt

    models = [model for model in MODEL_LABELS if any(row["model"] == model for row in rows)]
    fig, (error_ax, coverage_ax) = plt.subplots(1, 2, figsize=(8, 3.2))
    for color, model in zip(SERIES, models):
        data = sorted((row for row in rows if row["model"] == model), key=lambda row: int(row["k"]))
        ks = [int(row["k"]) for row in data]
        error_ax.plot(ks, [float(row["mean_relative_error"]) for row in data], color=color, lw=2, marker="o",
                      ms=6, markeredgecolor="white", label=f"{MODEL_LABELS[model]}, mean")
        error_ax.plot(ks, [float(row["p95_relative_error"]) for row in data], color=color, lw=1.2, ls="--",
                      label=f"{MODEL_LABELS[model]}, 95th percentile")
        coverage_ax.plot(ks, [float(row["ci_coverage"]) for row in data], color=color, lw=2, marker="o",
                         ms=6, markeredgecolor="white", label=MODEL_LABELS[model])

    coverage_ax.axhline(0.95, color=TEXT_SECONDARY, lw=1, ls="--", label="Nominal 95%")
    coverage_ax.legend(loc="lower right", fontsize=7)
    lowest = min(float(row["ci_coverage"]) for row in rows)
    coverage_ax.set_ylim(min(0.85, lowest - 0.02), 1.0)
    for ax in (error_ax, coverage_ax):
        ax.set_xscale("log")
        ax.set_xticks(K_VALUES, [f"{k:,}" for k in K_VALUES])
        ax.minorticks_off()
        ax.set_xlabel("Audited unflagged transactions k (log scale)")
    error_ax.set_ylim(bottom=0)
    error_ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    error_ax.set_ylabel("Relative error, missed frauds")
    error_ax.set_title("Error falls roughly as 1 / sqrt(k)", loc="left", fontsize=9)
    error_ax.legend(loc="upper right", fontsize=7)
    coverage_ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    coverage_ax.set_ylabel("Intervals containing the truth")
    coverage_ax.set_title("95% interval coverage", loc="left", fontsize=9)
    fig.suptitle("Missed-fraud estimate from a reservoir audit of unflagged transactions",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(STREAM_DIR / "fig_reservoir_error_vs_k.png")
    plt.close(fig)


def plot_windows(rows):
    from src.streaming.plot_streaming import MODEL_LABELS, SERIES, TEXT_PRIMARY, plt

    models = [model for model in MODEL_LABELS if any(row["model"] == model for row in rows)]
    fig, axes = plt.subplots(len(models), 1, figsize=(7.5, 2.6 * len(models)), sharex=True, squeeze=False)
    for ax, model in zip(axes[:, 0], models):
        data = [row for row in rows if row["model"] == model]
        weeks = [int(row["window"]) for row in data]
        mean = np.array([float(row["mean_estimate"]) for row in data])
        low = mean - np.array([float(row["p05_estimate"]) for row in data])
        high = np.array([float(row["p95_estimate"]) for row in data]) - mean
        ax.errorbar(weeks, mean, yerr=[low, high], color=SERIES[0], fmt="o", ms=6, capsize=4, lw=1.5,
                    markeredgecolor="white", label=f"Reservoir estimate, k = {WINDOW_K:,} per week (5th-95th pct.)")
        ax.plot(weeks, [int(row["true_missed"]) for row in data], color=TEXT_PRIMARY, ls="none", marker="_",
                ms=18, mew=2, label="True missed frauds")
        ax.set_ylim(bottom=0)
        ax.set_title(MODEL_LABELS[model], loc="left", fontsize=9)
        ax.set_ylabel("Missed frauds")
    data = [row for row in rows if row["model"] == models[-1]]
    # Flag a short final week, which covers only part of seven days.
    labels = [f"Week {row['window']}" + (f"\n({float(row['days_covered']):.1f} days)"
                                         if float(row["days_covered"]) < 6.5 else "") for row in data]
    axes[-1, 0].set_xticks([int(row["window"]) for row in data], labels)
    axes[-1, 0].set_xlabel("Test stream, one reservoir per week (TransactionDT)")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.12), ncols=2, fontsize=7)
    fig.suptitle("Weekly missed-fraud estimate vs truth", x=0.01, y=1.04, ha="left")
    fig.savefig(STREAM_DIR / "fig_reservoir_weekly.png")
    plt.close(fig)


def plot():
    plot_accuracy(read_rows("reservoir_results.csv"))
    plot_windows(read_rows("reservoir_windows.csv"))
    print(f"Figures saved to {STREAM_DIR}")


def main(models, seeds, make_plots=True):
    uniform_rows, window_rows = [], []
    for model in models:
        flags, labels, _, times = load_stream(model)
        print(f"{model}: {len(flags):,} transactions, {len(flags) - sum(flags):,} unflagged")
        uniform_rows += uniform_experiment(model, flags, labels, seeds)
        window_rows += window_experiment(model, flags, labels, times, seeds)

    write_csv(STREAM_DIR / "reservoir_results.csv", uniform_rows)
    write_csv(STREAM_DIR / "reservoir_windows.csv", window_rows)
    if make_plots:
        plot()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimate missed fraud from a reservoir sample of unflagged transactions.")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seeds", type=int, default=SEEDS, help="Random seeds (repeated samples) per setting.")
    parser.add_argument("--no-plot", action="store_true", help="Write the CSVs only.")
    parser.add_argument("--plot-only", action="store_true", help="Redraw the figures from the saved CSVs.")
    args = parser.parse_args()
    if args.plot_only:
        plot()
    else:
        main(args.models, args.seeds, make_plots=not args.no_plot)
