# stream_scoring_latency.py
"""Streaming scoring latency of the frozen, validation-selected models.

1. Freeze. The best configuration of each model family is read from
   results/models/validation_runs.csv (selected by validation average precision in
   evaluate_models.py) and refit on the train split exactly as evaluate_models.py does.
   The top-5% review-budget threshold is fixed on validation. Spark cannot save models
   on Windows without winutils.exe, so each model is frozen as a recipe (configuration,
   seed and threshold) in results/streaming/frozen_model.json, and the refit is checked
   against the recorded validation average precision.

2. Reference. The whole test split is scored in one Spark job, the batch approach of
   evaluate_models.py and score_stream.py. Its scores are the reference for the checks.

3. Replay. The test split is numbered in arrival order (TransactionDT, then
   TransactionID) and held in Spark's memory, like the buffer of a streaming source.
   Each micro-batch of B transactions is the next slice of that buffer: it is scored by
   the frozen pipeline, its scores return to the driver, and they are flagged at the
   frozen threshold. The wall-clock time of a batch is its latency. Batch sizes of at
   least FULL_STREAM_MIN replay the whole test stream; smaller ones replay the first
   --max-batches batches.

4. Python ingest (comparison). A few batches enter Spark as new DataFrames built from
   Python records (spark.createDataFrame). On Windows this path costs about 10 s per
   batch whatever its size (measured with a diagnostic on the development laptop), which
   is why the replay keeps the stream inside Spark. It is recorded for the report.

Outputs in results/streaming/: frozen_model.json, scoring_latency.csv,
scoring_latency_check.csv and fig_scoring_latency.png.
"""

import os
import sys

# Spark starts its Python workers with `python3` unless told otherwise. On Windows that
# can be a different interpreter, which fails with PYTHON_VERSION_MISMATCH. Point the
# workers at the interpreter running this script; this must happen before Spark starts.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

import argparse
import csv
import json
import platform
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, LongType, StringType, StructField, StructType
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from src.data.data_preprocessing import PROCESSED_DIR, ROOT, start_spark
from src.models.evaluate_models import (
    BINARY_FEATURE,
    REVIEW_BUDGET,
    add_class_weights,
    budget_threshold,
    collect_scores,
    feature_columns,
    feature_stages,
    make_classifier,
    read_split,
)
from src.streaming.latency_utils import (
    latency_summary,
    nan_to_none,
    plan_batches,
    score_agreement,
    select_best_config,
)


MODELS_DIR = ROOT / "results" / "models"
OUTPUT_DIR = ROOT / "results" / "streaming"
MODEL_NAMES = ("gbt", "logistic_regression")
MODEL_LABELS = {"gbt": "GBT", "logistic_regression": "Logistic regression"}
DEFAULT_BATCH_SIZES = (1, 10, 100, 1_000, 10_000)
FULL_STREAM_MIN = 1_000  # batch sizes at or above this replay the whole test stream
DEFAULT_MAX_BATCHES = 100  # smaller batch sizes replay this many batches
DEFAULT_WARMUP = 5  # first batches of each replay excluded from the statistics
DRIVER_MEMORY = "4g"  # same as evaluate_models.py
PYTHON_INGEST_BATCH = 10  # batch size of the Python-ingest comparison
DEFAULT_PYTHON_INGEST_BATCHES = 10  # about 10 s each on Windows

LATENCY_FIELDS = [
    "model", "mode", "ingest", "batch_size", "full_stream", "batches_run", "warmup_batches",
    "measured_batches", "transactions_measured", "p50_ms", "p95_ms", "p99_ms", "max_ms",
    "mean_ms", "mean_ms_per_transaction", "throughput_tx_per_s", "total_seconds",
]
CHECK_FIELDS = [
    "model", "mode", "ingest", "batch_size", "compared_transactions", "max_abs_score_difference",
    "flag_agreement", "flagged_transactions", "flag_rate", "average_precision", "precision",
    "recall", "recorded_test_average_precision",
]


# ---------------------------------------------------------------- freezing

def load_csv(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def git_commit():
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(spark):
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "spark": spark.version,
        "spark_master": spark.sparkContext.master,
        "spark_driver_memory": spark.conf.get("spark.driver.memory", None),
    }


def load_splits(spark, feature_set, fraud_rate):
    # The same reads, weight column and caching as evaluate_models.main(), so the refit
    # sees the same rows in the same partitions.
    train = add_class_weights(read_split(spark, "train", feature_set, policy="original"), fraud_rate).cache()
    validation = read_split(spark, "validation", feature_set, policy="original").cache()
    return train, validation


def freeze_model(config, train, validation):
    """Refit the selected configuration and fix its review-budget threshold on validation."""
    pipeline = Pipeline(stages=feature_stages(config["feature_set"], policy="original")
                        + [make_classifier(config["model"], config["params"], config["weighted"])])
    start = time.perf_counter()
    model = pipeline.fit(train)
    train_seconds = time.perf_counter() - start

    labels, scores = collect_scores(model, validation)
    threshold = budget_threshold(scores)
    refit_ap = float(average_precision_score(labels, scores))
    recorded_ap = config["recorded_validation_average_precision"]
    card = {
        "model": config["model"],
        "feature_set": config["feature_set"],
        "model_inputs": model.stages[-1].numFeatures,
        "class_weighting": config["class_weighting"],
        "params": config["params"],
        "seed": 42 if config["model"] == "gbt" else None,  # GBT seed in evaluate_models.make_classifier
        "threshold": threshold,
        "threshold_rule": f"top {REVIEW_BUDGET:.0%} of validation scores",
        "validation_flag_rate": round(float(np.mean(scores >= threshold)), 6),
        "recorded_validation_average_precision": recorded_ap,
        "refit_validation_average_precision": round(refit_ap, 5),
        "refit_difference": round(refit_ap - recorded_ap, 5),
        "train_seconds": round(train_seconds, 2),
    }

    numeric, categorical = feature_columns(config["feature_set"], policy="original")
    card.update({
        "feature_policy": "original",
        "numeric_features": numeric,
        "categorical_features": categorical,
        "binary_feature": "has_identity",
    })

    print(f"{config['model']}: refit in {train_seconds:.1f} s, validation AP {refit_ap:.5f} "
          f"(recorded {recorded_ap:.5f}), threshold {threshold:.6f}")
    return model, card


# ---------------------------------------------------------------- test stream

def stream_schema(feature_set):
    numeric, categorical = feature_columns(feature_set, policy="original")
    return StructType(
        [
            StructField("TransactionID", LongType()),
            StructField("TransactionDT", LongType()),
            StructField("isFraud", IntegerType()),
            StructField(BINARY_FEATURE, IntegerType()),
        ]
        + [StructField(name, DoubleType()) for name in numeric]
        + [StructField(name, StringType()) for name in categorical]
    )


def read_test(spark, feature_set, ordered=True):
    """The test split with the stream's columns, typed as in read_split (optionally in arrival order)."""
    numeric, categorical = feature_columns(feature_set, policy="original")
    path = PROCESSED_DIR / "test" / "processed_data.csv"
    data = (
        spark.read.option("header", True)
        .option("escape", '"')
        .option("multiLine", True)
        .csv(str(path))
    )
    test = data.select(
        F.col("TransactionID").cast("long").alias("TransactionID"),
        F.col("TransactionDT").cast("long").alias("TransactionDT"),
        F.col("isFraud").cast("int").alias("isFraud"),
        F.col(BINARY_FEATURE).cast("int").alias(BINARY_FEATURE),
        *[F.col(name).cast("double").alias(name) for name in numeric],
        *categorical,
    )
    return test.orderBy("TransactionDT", "TransactionID") if ordered else test


class SparkStream:
    """The incoming transactions inside Spark, numbered 1..n in arrival order.

    The numbered rows are range-partitioned, sorted and cached, so a micro-batch is a
    filter on `arrival` that touches one small, contiguous part of the cache.
    """

    def __init__(self, spark, feature_set):
        order = Window.orderBy("TransactionDT", "TransactionID")  # one-off global numbering
        numbered = read_test(spark, feature_set).withColumn("arrival", F.row_number().over(order))
        self.frame = (
            numbered.repartitionByRange(spark.sparkContext.defaultParallelism, "arrival")
            .sortWithinPartitions("arrival")
            .cache()
        )
        self.count = self.frame.count()
        pairs = self.frame.select("TransactionID", "isFraud").collect()
        self.label_by_id = {row["TransactionID"]: row["isFraud"] for row in pairs}
        print(f"Spark stream: {self.count:,} transactions numbered in arrival order and cached")

    def __len__(self):
        return self.count

    def batch(self, start, end):
        """Transactions start..end-1 (0-based), i.e. arrival numbers start+1..end."""
        return self.frame.where(F.col("arrival").between(start + 1, end))


class PythonRecords:
    """The incoming transactions as Python records on the driver, in arrival order.

    Numeric columns are stored as one float array (NaN = missing) and categorical columns
    as an object array, which takes far less memory than one Python tuple per row.
    """

    def __init__(self, spark, feature_set):
        numeric, categorical = feature_columns(feature_set, policy="original")
        self.schema = stream_schema(feature_set)
        ordered = read_test(spark, feature_set)
        count = ordered.count()
        self.ids = np.empty(count, dtype=np.int64)
        self.times = np.empty(count, dtype=np.int64)
        self.labels = np.empty(count, dtype=np.int64)
        self.has_identity = np.empty(count, dtype=np.int64)
        self.numeric = np.full((count, len(numeric)), np.nan)
        self.categorical = np.empty((count, len(categorical)), dtype=object)

        first_categorical = 4 + len(numeric)
        shared_strings = {}
        for i, row in enumerate(ordered.toLocalIterator()):
            self.ids[i], self.times[i], self.labels[i], self.has_identity[i] = row[0], row[1], row[2], row[3]
            self.numeric[i] = [np.nan if value is None else value for value in row[4:first_categorical]]
            self.categorical[i] = [None if value is None else shared_strings.setdefault(value, value)
                                   for value in row[first_categorical:]]
        if np.any(np.diff(self.times) < 0):
            raise ValueError("The test stream is not in TransactionDT order.")
        self.label_by_id = dict(zip(self.ids.tolist(), self.labels.tolist()))
        print(f"Python records: {count:,} transactions in arrival order, "
              f"{len(numeric) + len(categorical)} feature columns")

    def __len__(self):
        return len(self.ids)

    def rows(self, start, end):
        """Records of transactions start..end-1, as they would arrive from a source."""
        numeric = self.numeric[start:end].tolist()
        categorical = self.categorical[start:end].tolist()
        return [
            (int(self.ids[start + j]), int(self.times[start + j]), int(self.labels[start + j]),
             int(self.has_identity[start + j]), *nan_to_none(numeric[j]), *categorical[j])
            for j in range(end - start)
        ]


# ---------------------------------------------------------------- scoring

def score_frame(model, frame):
    rows = model.transform(frame).select(
        "TransactionID", vector_to_array(F.col("probability"))[1].alias("score")
    ).collect()
    return {row["TransactionID"]: row["score"] for row in rows}


def one_shot(spark, model, feature_set):
    """Batch reference: Spark reads the test CSV, scores every row in one job and collects.

    Like the test scoring timed in evaluate_models.py, the time includes reading the CSV.
    """
    start = time.perf_counter()
    scores = score_frame(model, read_test(spark, feature_set, ordered=False))
    return time.perf_counter() - start, scores


def replay(model, bounds, arrive, to_frame, threshold, warmup):
    """Score micro-batches in order, timing each one from arrival to alert decision.

    arrive(start, end) prepares the batch before the clock starts (the batch has arrived);
    to_frame(batch) turns it into a Spark DataFrame and is timed.
    """
    seconds, sizes, scores = [], [], {}
    for start, end in bounds:
        batch = arrive(start, end)
        clock = time.perf_counter()
        frame = to_frame(batch)
        batch_scores = score_frame(model, frame)
        _alerts = [key for key, score in batch_scores.items() if score >= threshold]  # alert decision
        seconds.append(time.perf_counter() - clock)
        sizes.append(end - start)
        scores.update(batch_scores)
    summary = latency_summary(seconds, sizes, warmup)
    return summary, scores


def stream_metrics(scores, label_by_id, threshold):
    ids = list(scores)
    labels = np.array([label_by_id[key] for key in ids], dtype=int)
    values = np.array([scores[key] for key in ids], dtype=float)
    flags = (values >= threshold).astype(int)
    precision, recall, _, _ = precision_recall_fscore_support(labels, flags, average="binary", zero_division=0)
    return {
        "flagged_transactions": int(flags.sum()),
        "flag_rate": round(float(flags.mean()), 6),
        "average_precision": round(float(average_precision_score(labels, values)), 5),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
    }


# ---------------------------------------------------------------- outputs

def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def plot(latency_path, figure_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    rows = load_csv(latency_path)
    models = list(dict.fromkeys(row["model"] for row in rows))
    figure, (latency_axis, throughput_axis) = plt.subplots(1, 2, figsize=(11, 5.6))
    for index, model in enumerate(models):
        color = f"C{index}"
        label = MODEL_LABELS.get(model, model)
        micro = sorted((row for row in rows if row["model"] == model and row["mode"] == "micro_batch"
                        and row.get("ingest", "spark") == "spark"),
                       key=lambda row: int(row["batch_size"]))
        sizes = [int(row["batch_size"]) for row in micro]
        latency_axis.plot(sizes, [float(row["p50_ms"]) for row in micro], "o-", color=color, label=f"{label}, median")
        latency_axis.plot(sizes, [float(row["p95_ms"]) for row in micro], "s--", color=color, alpha=0.6,
                          label=f"{label}, 95th percentile")
        throughput_axis.plot(sizes, [float(row["throughput_tx_per_s"]) for row in micro], "o-", color=color,
                             label=f"{label}, micro-batch")
        for row in rows:
            if row["model"] == model and row.get("ingest") == "python":
                latency_axis.plot([int(row["batch_size"])], [float(row["p50_ms"])], "x", color=color, markersize=9,
                                  label=f"{label}, median, Python-record ingest")
            if row["model"] == model and row["mode"] == "one_shot":
                throughput_axis.axhline(float(row["throughput_tx_per_s"]), color=color, linestyle=":",
                                        label=f"{label}, one Spark job incl. CSV read")

    latency_axis.set(xscale="log", yscale="log", xlabel="Micro-batch size (transactions)",
                     ylabel="Latency per batch (ms)", title="Time from batch arrival to alerts")
    throughput_axis.set(xscale="log", yscale="log", xlabel="Micro-batch size (transactions)",
                        ylabel="Throughput (transactions/s)", title="Scoring throughput")
    plain = FuncFormatter(lambda value, _: f"{value:,.0f}")
    for axis in (latency_axis, throughput_axis):
        for ticks in (axis.xaxis, axis.yaxis):
            ticks.set_major_formatter(plain)
            ticks.set_minor_formatter(NullFormatter())
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    figure.tight_layout()
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)
    print(f"Saved {figure_path}")


# ---------------------------------------------------------------- main

def main(model_names, batch_sizes, max_batches, warmup, python_ingest_batches):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_csv(MODELS_DIR / "validation_runs.csv")
    configs = [select_best_config(runs, name) for name in model_names]
    chosen = max(configs, key=lambda config: config["recorded_validation_average_precision"])["model"]
    test_results_path = MODELS_DIR / "test_results.csv"
    recorded_test = {row["model"]: row for row in load_csv(test_results_path)} if test_results_path.exists() else {}

    spark = start_spark("Fraud Detection Streaming Scoring Latency", driver_memory=DRIVER_MEMORY)
    latency_rows, check_rows, cards = [], [], []
    try:
        env = environment(spark)
        print(env)
        first_train = read_split(spark, "train", configs[0]["feature_set"], policy="original")
        counts = first_train.agg(F.count("*").alias("n"), F.sum("isFraud").alias("fraud")).first()
        fraud_rate = counts["fraud"] / counts["n"]

        splits, streams, records = {}, {}, {}
        for config in configs:
            name, feature_set = config["model"], config["feature_set"]
            if feature_set not in splits:
                splits[feature_set] = load_splits(spark, feature_set, fraud_rate)
            model, card = freeze_model(config, *splits[feature_set])
            card["chosen_for_replay"] = name == chosen
            threshold = card["threshold"]
            recorded_ap = recorded_test.get(name, {}).get("test_average_precision", "")

            if feature_set not in streams:
                streams[feature_set] = SparkStream(spark, feature_set)
            stream = streams[feature_set]

            # Batch reference: the whole test split in one Spark job.
            seconds, reference = one_shot(spark, model, feature_set)
            latency_rows.append({
                "model": name, "mode": "one_shot", "ingest": "csv", "batch_size": len(reference), "full_stream": True,
                **latency_summary([seconds], [len(reference)], warmup=0),
            })
            check_rows.append({
                "model": name, "mode": "one_shot", "ingest": "csv", "batch_size": len(reference),
                "compared_transactions": len(reference), "max_abs_score_difference": 0.0, "flag_agreement": 1.0,
                **stream_metrics(reference, stream.label_by_id, threshold),
                "recorded_test_average_precision": recorded_ap,
            })
            card["test_average_precision"] = check_rows[-1]["average_precision"]
            card["recorded_test_average_precision"] = recorded_ap
            print(f"{name}: one-shot batch scored {len(reference):,} transactions in {seconds:.2f} s, "
                  f"test AP {card['test_average_precision']} (recorded {recorded_ap})")

            # Micro-batch replay inside the stream.
            for batch_size in batch_sizes:
                full_stream = batch_size >= FULL_STREAM_MIN
                bounds = plan_batches(len(stream), batch_size, None if full_stream else max_batches)
                summary, scores = replay(model, bounds, lambda start, end: (start, end),
                                         lambda batch: stream.batch(*batch), threshold, warmup)
                latency_rows.append({"model": name, "mode": "micro_batch", "ingest": "spark",
                                     "batch_size": batch_size, "full_stream": full_stream, **summary})
                agreement = score_agreement(reference, scores, threshold)
                # Detection metrics only for full-stream replays; a few hundred transactions
                # may contain no fraud at all.
                metrics = stream_metrics(scores, stream.label_by_id, threshold) if full_stream else {}
                check_rows.append({
                    "model": name, "mode": "micro_batch", "ingest": "spark", "batch_size": batch_size,
                    **agreement, **metrics,
                    "recorded_test_average_precision": recorded_ap if full_stream else "",
                })
                print(f"{name} B={batch_size:,}: {summary['batches_run']} batches, "
                      f"median {summary['p50_ms']} ms, p95 {summary['p95_ms']} ms, "
                      f"{summary['throughput_tx_per_s']:,} tx/s, flag agreement {agreement['flag_agreement']}")

            # Comparison: batches built from Python records with createDataFrame.
            if python_ingest_batches > 0:
                if feature_set not in records:
                    records[feature_set] = PythonRecords(spark, feature_set)
                source = records[feature_set]
                bounds = plan_batches(len(source), PYTHON_INGEST_BATCH, python_ingest_batches)
                summary, scores = replay(
                    model, bounds, source.rows,
                    lambda rows: spark.createDataFrame(rows, schema=source.schema, verifySchema=False),
                    threshold, warmup)
                latency_rows.append({"model": name, "mode": "micro_batch", "ingest": "python",
                                     "batch_size": PYTHON_INGEST_BATCH, "full_stream": False, **summary})
                agreement = score_agreement(reference, scores, threshold)
                check_rows.append({"model": name, "mode": "micro_batch", "ingest": "python",
                                   "batch_size": PYTHON_INGEST_BATCH, **agreement,
                                   "recorded_test_average_precision": ""})
                print(f"{name} Python ingest B={PYTHON_INGEST_BATCH}: median {summary['p50_ms']} ms, "
                      f"flag agreement {agreement['flag_agreement']}")
            cards.append(card)
    finally:
        spark.stop()

    model_card = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": ("Validation-selected models frozen as recipes: refit from these settings on the "
                        "train split (src/models/evaluate_models.py) and flag scores at or above the threshold."),
        "selection": "highest validation average precision per model in results/models/validation_runs.csv",
        "review_budget": REVIEW_BUDGET,
        "chosen_model": chosen,
        "git_commit": git_commit(),
        "environment": env,
        "replay": {"batch_sizes": list(batch_sizes), "full_stream_min_batch_size": FULL_STREAM_MIN,
                   "max_batches_below_that": max_batches, "warmup_batches": warmup,
                   "ingest": "slices of the arrival-numbered test split cached in Spark",
                   "python_ingest_comparison": {"batch_size": PYTHON_INGEST_BATCH,
                                                "batches": python_ingest_batches}},
        "models": cards,
    }
    with (OUTPUT_DIR / "frozen_model.json").open("w", encoding="utf-8") as file:
        json.dump(model_card, file, indent=2)
    print(f"Saved {OUTPUT_DIR / 'frozen_model.json'}")
    write_csv(OUTPUT_DIR / "scoring_latency.csv", LATENCY_FIELDS, latency_rows)
    write_csv(OUTPUT_DIR / "scoring_latency_check.csv", CHECK_FIELDS, check_rows)
    plot(OUTPUT_DIR / "scoring_latency.csv", OUTPUT_DIR / "fig_scoring_latency.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freeze the selected models and measure micro-batch scoring latency.")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=list(DEFAULT_BATCH_SIZES))
    parser.add_argument("--max-batches", type=int, default=DEFAULT_MAX_BATCHES,
                        help=f"batches replayed for batch sizes below {FULL_STREAM_MIN:,}")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP,
                        help="first batches of each replay excluded from the statistics")
    parser.add_argument("--python-ingest-batches", type=int, default=DEFAULT_PYTHON_INGEST_BATCHES,
                        help=f"batches of {PYTHON_INGEST_BATCH} built from Python records for comparison (0 = skip)")
    parser.add_argument("--plot-only", action="store_true", help="redraw the figure from scoring_latency.csv")
    args = parser.parse_args()
    if args.plot_only:
        plot(OUTPUT_DIR / "scoring_latency.csv", OUTPUT_DIR / "fig_scoring_latency.png")
    else:
        main(args.models, sorted(set(args.batch_sizes)), args.max_batches, args.warmup, args.python_ingest_batches)
