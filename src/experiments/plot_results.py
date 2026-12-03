# plot_results.py
"""Figures for model evaluation (results/models/) and scalability (results/scalability/)."""

import argparse
import csv
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.data_preprocessing import ROOT
from src.streaming.plot_streaming import GRID, MODEL_LABELS, SERIES, TEXT_PRIMARY, TEXT_SECONDARY

MODELS_DIR = ROOT / "results" / "models"
SCALABILITY_DIR = ROOT / "results" / "scalability"
MODEL_COLORS = {"logistic_regression": SERIES[0], "gbt": SERIES[1]}


def read(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def finish(fig, title, path):
    fig.suptitle(title, x=0.01, ha="left", color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


def label_end(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT_SECONDARY)


# ---------------------------------------------------------------- model evaluation

def plot_pr_curves():
    rows = read(MODELS_DIR / "test_pr_curves.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for model in ("gbt", "logistic_regression"):
        data = [row for row in rows if row["model"] == model]
        if not data:
            continue
        ap = float(data[0]["average_precision"])
        ax.plot([float(r["recall"]) for r in data], [float(r["precision"]) for r in data],
                color=MODEL_COLORS[model], lw=2, label=f"{MODEL_LABELS[model]} (AP {ap:.3f})")
    base = [row for row in rows if row["model"] == "majority_baseline"]
    prevalence = float(base[0]["precision"])
    ax.axhline(prevalence, color=TEXT_SECONDARY, lw=1, ls="--", label=f"Majority baseline (AP {prevalence:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    finish(fig, "Precision-recall on the test split", MODELS_DIR / "fig_test_pr_curves.png")


def plot_feature_sets():
    rows = read(MODELS_DIR / "validation_runs.csv")
    default = {"logistic_regression": "regParam=0.01", "gbt": "maxDepth=5;maxIter=50"}
    order = ["small", "medium", "large"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, model in zip(axes, ("logistic_regression", "gbt")):
        for color, weighting in zip(SERIES, ("none", "balanced")):
            points = [next((r for r in rows if r["model"] == model and r["feature_set"] == f
                            and r["class_weighting"] == weighting and r["params"] == default[model]), None)
                      for f in order]
            points = [p for p in points if p]
            if not points:
                continue
            x = [int(p["num_features"]) for p in points]
            y = [float(p["validation_average_precision"]) for p in points]
            label = "Balanced class weights" if weighting == "balanced" else "No class weights"
            ax.plot(x, y, color=color, lw=2, marker="o", ms=6, markeredgecolor="white", label=label)
        ax.set_xscale("log")
        ticks = sorted({int(r["num_features"]) for r in rows})
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_title(MODEL_LABELS[model], loc="left", fontsize=9)
        ax.set_xlabel("Number of input features (log scale)")
    # Set the shared y-limits only after both panels have data.
    axes[0].set_ylim(0, max(float(r["validation_average_precision"]) for r in rows) * 1.1)
    axes[0].set_ylabel("Validation average precision")
    axes[0].legend(loc="upper left")
    finish(fig, "Effect of feature set and class weighting", MODELS_DIR / "fig_feature_sets.png")


# ---------------------------------------------------------------- scalability

def medians(rows, key, value):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], float(row[key]))].append(float(row[value]))
    return {k: statistics.median(v) for k, v in groups.items()}


def plot_data_size(rows):
    data = [r for r in rows if r["experiment"] == "data_size"]
    rows_by = medians(data, "scale", "train_rows")
    time_by = medians(data, "scale", "train_seconds")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, model in zip(axes, ("logistic_regression", "gbt")):
        scales = sorted(s for m, s in time_by if m == model)
        if not scales:
            continue
        x = [rows_by[(model, s)] / 1e3 for s in scales]
        y = [time_by[(model, s)] for s in scales]
        ax.plot(x, y, color=MODEL_COLORS[model], lw=2, marker="o", ms=6, markeredgecolor="white", label="Measured")
        # Proportional reference through the original (1x) dataset.
        if 1.0 in scales:
            x1, y1 = rows_by[(model, 1.0)] / 1e3, time_by[(model, 1.0)]
            ax.plot(x, [y1 * xi / x1 for xi in x], color=TEXT_SECONDARY, lw=1, ls="--", label="Linear in rows")
        ax.set_title(MODEL_LABELS[model], loc="left", fontsize=9)
        ax.set_xlabel("Training rows (thousands)")
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
    axes[0].set_ylabel("Training time (s)")
    axes[0].legend(loc="upper left")
    finish(fig, "Training time vs data size (25% to 4x replicated, local[6])", SCALABILITY_DIR / "fig_data_size.png")


def plot_cores(rows):
    data = [r for r in rows if r["experiment"] == "cores"]
    time_by = medians(data, "cores", "train_seconds")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    all_cores = sorted({c for _, c in time_by})
    ax.plot(all_cores, all_cores, color=TEXT_SECONDARY, lw=1, ls="--", label="Ideal (linear)")
    label_end(ax, all_cores[-1], all_cores[-1], "Ideal")
    for model in ("logistic_regression", "gbt"):
        cores = sorted(c for m, c in time_by if m == model)
        if 1.0 not in cores:
            continue
        speedup = [time_by[(model, 1.0)] / time_by[(model, c)] for c in cores]
        ax.plot(cores, speedup, color=MODEL_COLORS[model], lw=2, marker="o", ms=6, markeredgecolor="white",
                label=MODEL_LABELS[model])
        label_end(ax, cores[-1], speedup[-1], f"{speedup[-1]:.1f}x")
    ax.set_xticks(all_cores, [str(int(c)) for c in all_cores])
    ax.set_xlabel("Spark local cores")
    ax.set_ylabel("Training speedup vs 1 core")
    ax.legend(loc="upper left")
    finish(fig, "Parallel speedup (Apple M1: 4 performance + 4 efficiency cores)", SCALABILITY_DIR / "fig_cores.png")


def plot_partitions(rows):
    data = [r for r in rows if r["experiment"] == "partitions"]
    time_by = medians(data, "partitions", "train_seconds")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, model in zip(axes, ("logistic_regression", "gbt")):
        parts = sorted(p for m, p in time_by if m == model)
        if not parts:
            continue
        ax.plot(parts, [time_by[(model, p)] for p in parts], color=MODEL_COLORS[model], lw=2, marker="o", ms=6,
                markeredgecolor="white")
        ax.set_xscale("log", base=2)
        ax.set_xticks(parts, [str(int(p)) for p in parts])
        ax.minorticks_off()
        ax.set_title(MODEL_LABELS[model], loc="left", fontsize=9)
        ax.set_xlabel("Input partitions (log scale)")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Training time (s)")
    finish(fig, "Training time vs partition count (local[6])", SCALABILITY_DIR / "fig_partitions.png")


def plot_features(rows):
    data = [r for r in rows if r["experiment"] == "features"]
    time_by = medians(data, "num_features", "train_seconds")
    memory_by = medians(data, "num_features", "peak_jvm_rss_mb")
    fig, (time_ax, memory_ax) = plt.subplots(1, 2, figsize=(8, 3.2))
    for model in ("logistic_regression", "gbt"):
        features = sorted(f for m, f in time_by if m == model)
        if not features:
            continue
        for ax, values in ((time_ax, [time_by[(model, f)] for f in features]),
                           (memory_ax, [memory_by[(model, f)] / 1024 for f in features])):
            ax.plot(features, values, color=MODEL_COLORS[model], lw=2, marker="o", ms=6, markeredgecolor="white",
                    label=MODEL_LABELS[model])
    for ax in (time_ax, memory_ax):
        ticks = sorted({f for _, f in time_by})
        ax.set_xscale("log")
        ax.set_xticks(ticks, [str(int(t)) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Number of input features (log scale)")
        ax.set_ylim(bottom=0)
    time_ax.set_ylabel("Training time (s)")
    time_ax.set_title("Training time", loc="left", fontsize=9)
    memory_ax.set_ylabel("Peak Spark JVM memory (GB)")
    memory_ax.set_title("Peak memory", loc="left", fontsize=9)
    time_ax.legend(loc="upper left")
    finish(fig, "Cost of feature dimensionality (local[6], 32 partitions)", SCALABILITY_DIR / "fig_features.png")


def main(parts):
    if "models" in parts:
        plot_pr_curves()
        plot_feature_sets()
    if "scalability" in parts:
        rows = read(SCALABILITY_DIR / "scalability_runs.csv")
        plot_data_size(rows)
        plot_cores(rows)
        plot_partitions(rows)
        plot_features(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot model and scalability results.")
    parser.add_argument("--parts", nargs="+", choices=["models", "scalability"], default=["models", "scalability"])
    main(parser.parse_args().parts)
