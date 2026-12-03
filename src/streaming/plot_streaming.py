# plot_streaming.py
"""Figures for the streaming experiments, from the CSVs written by stream_simulation.py."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.streaming.stream_simulation import STREAM_DIR

# Categorical slots 1-3 of the validated reference palette (all-pairs CVD safe);
# text and the exact reference line use neutral text inks.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
MODEL_LABELS = {"logistic_regression": "Logistic regression", "gbt": "Gradient-boosted trees"}

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT_PRIMARY,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def read(name):
    with (STREAM_DIR / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def models_in(rows):
    return [m for m in MODEL_LABELS if any(row["model"] == m for row in rows)]


def plot_timeline(rows):
    models = models_in(rows)
    fig, axes = plt.subplots(len(models), 1, figsize=(7.5, 2.6 * len(models)), sharex=True, squeeze=False)
    series = [k for k in rows[0] if k.startswith("dgim_r")]
    for ax, model in zip(axes[:, 0], models):
        data = [row for row in rows if row["model"] == model]
        steps = [int(row["step"]) for row in data]
        ax.plot(steps, [int(row["exact_flagged"]) for row in data], color=TEXT_PRIMARY, lw=2, label="Exact count")
        for color, key in zip(SERIES, series):
            ax.plot(steps, [float(row[key]) for row in data], color=color, lw=1.2,
                    label=f"DGIM, r = {key.removeprefix('dgim_r')}")
        ax.set_title(MODEL_LABELS[model], loc="left", fontsize=9)
        ax.set_ylabel("Flagged in last 5,000")
    axes[-1, 0].set_xlabel("Test-stream position (transactions, TransactionDT order)")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.12), ncols=3)
    fig.suptitle("DGIM estimate vs exact sliding-window count", x=0.01, y=1.04, ha="left", color=TEXT_PRIMARY)
    fig.savefig(STREAM_DIR / "fig_dgim_timeline.png")
    plt.close(fig)


def plot_dgim_tradeoff(rows, model="gbt"):
    # Two panels sharing the window-size axis: error (left) and memory (right). Both
    # models give nearly identical curves, so one is shown; the CSV has both.
    data = [row for row in rows if row["model"] == model]
    windows = sorted({int(row["window_size"]) for row in data})
    limits = sorted({int(row["r"]) for row in data})
    fig, (error_ax, memory_ax) = plt.subplots(1, 2, figsize=(8, 3.2))

    for color, r in zip(SERIES, limits):
        points = sorted((int(row["window_size"]), float(row["mean_relative_error"]), int(row["dgim_max_memory_bits"]))
                        for row in data if int(row["r"]) == r)
        n = [p[0] for p in points]
        for ax, values in ((error_ax, [p[1] for p in points]), (memory_ax, [p[2] for p in points])):
            ax.plot(n, values, color=color, lw=2, marker="o", ms=6, markeredgecolor="white", label=f"DGIM, r = {r}")
            ax.annotate(f"r = {r}", (n[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=TEXT_SECONDARY)

    exact = sorted({(int(row["window_size"]), int(row["exact_memory_bits"])) for row in data})
    memory_ax.plot([e[0] for e in exact], [e[1] for e in exact], color=TEXT_PRIMARY, lw=2, ls="--",
                   marker="o", ms=6, markeredgecolor="white", label="Exact counter")
    memory_ax.annotate("Exact", exact[-1], xytext=(6, 0), textcoords="offset points", va="center", color=TEXT_SECONDARY)

    for ax in (error_ax, memory_ax):
        ax.set_xscale("log")
        ax.set_xticks(windows, [f"{w:,}" for w in windows])
        ax.minorticks_off()
        ax.set_xlabel("Window size N (transactions)")
        ax.margins(x=0.2)
    error_ax.set_ylim(bottom=0)
    error_ax.set_ylabel("Mean relative error")
    error_ax.set_title("Error depends on r, not N", loc="left", fontsize=9)
    memory_ax.set_yscale("log")
    memory_ax.set_ylabel("Memory (bits, log scale)")
    memory_ax.set_title("DGIM grows with log N; exact grows with N", loc="left", fontsize=9)
    memory_ax.legend(loc="upper left")
    fig.suptitle(f"DGIM accuracy and memory, {MODEL_LABELS[model].lower()} alert stream",
                 x=0.01, ha="left", color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(STREAM_DIR / "fig_dgim_error_vs_memory.png")
    plt.close(fig)


def plot_count_min(rows):
    models = models_in(rows)
    depth = max(int(row["depth"]) for row in rows)
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.2), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        data = [row for row in rows if row["model"] == model and int(row["depth"]) == depth]
        for color, (conservative, label) in zip(SERIES, [("False", "Standard update"), ("True", "Conservative update")]):
            points = sorted((int(row["cms_memory_bits"]), float(row["mean_overestimate"]))
                            for row in data if row["conservative"] == conservative)
            ax.plot([p[0] for p in points], [p[1] for p in points], color=color, lw=2, marker="o", ms=6,
                    markeredgecolor="white", label=label)
        exact_bits = int(data[0]["exact_memory_bits"])
        ax.axvline(exact_bits, color=TEXT_SECONDARY, lw=1, ls="--")
        ax.annotate(f"Exact dictionary\n({int(data[0]['distinct_flagged_cards']):,} cards)", (exact_bits, ax.get_ylim()[1]),
                    xytext=(4, -4), textcoords="offset points", va="top", fontsize=7, color=TEXT_SECONDARY)
        ax.set_xscale("log")
        ax.set_title(MODEL_LABELS[model], loc="left", fontsize=9)
        ax.set_xlabel("Memory (bits, log scale)")
    axes[0, 0].set_ylabel("Mean overestimate per card")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle(f"Count-Min Sketch (depth {depth}): flagged count per card1", x=0.01, ha="left", color=TEXT_PRIMARY)
    fig.savefig(STREAM_DIR / "fig_count_min_error_vs_memory.png")
    plt.close(fig)


def main():
    plot_timeline(read("dgim_timeline.csv"))
    plot_dgim_tradeoff(read("dgim_results.csv"))
    plot_count_min(read("count_min_results.csv"))
    print(f"Figures saved to {STREAM_DIR}")


if __name__ == "__main__":
    main()
