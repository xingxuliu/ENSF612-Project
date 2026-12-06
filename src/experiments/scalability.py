# scalability.py
"""Scalability experiments for research question 2.

"Scaling up" is measured four ways on the local Spark setup:
  data_size   - train on 25%, 50% and 100% of the training split, and on the split
                replicated 2x and 4x (up to about 1.4 million rows), to measure how
                training time grows with data volume beyond the original dataset;
  cores       - local[1], [2], [4], [6], [8] on the full training split (speedup);
  partitions  - 2 to 128 input partitions at local[6];
  features    - the small, medium and large feature sets from evaluate_models.py.

Each run executes in a fresh Python process, and therefore a fresh JVM, so that peak
memory (resident set size of the Spark JVM, sampled every 0.2 s) belongs to that run
alone. Results are appended to results/scalability/scalability_runs.csv.

Usage:
  python -m src.experiments.scalability                    # all experiments
  python -m src.experiments.scalability --experiments cores --repeats 1
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
import psutil

from pyspark.ml import Pipeline
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from src.data.data_preprocessing import ROOT, start_spark
from src.models.evaluate_models import add_class_weights, feature_stages, make_classifier, read_split


OUTPUT_DIR = ROOT / "results" / "scalability"
RUNS_PATH = OUTPUT_DIR / "scalability_runs.csv"
MODELS = ("logistic_regression", "gbt")
DEFAULT = {"feature_set": "medium", "master": "local[6]", "partitions": 32, "scale": 1.0}
# Fixed hyperparameters for controlled scalability comparisons.
PARAMS = {"logistic_regression": {"regParam": 0.01}, "gbt": {"maxDepth": 5, "maxIter": 50}}

EXPERIMENTS = {
    "data_size": [{"scale": s} for s in (0.25, 0.5, 1.0, 2.0, 4.0)],
    "cores": [{"master": f"local[{n}]"} for n in (1, 2, 4, 6, 8)],
    "partitions": [{"partitions": p} for p in (2, 4, 8, 16, 32, 64, 128)],
    "features": [{"feature_set": f} for f in ("small", "medium", "large")],
}


class MemorySampler(threading.Thread):
    """Samples the resident set size of a process and keeps the peak."""

    def __init__(self, pid, interval=0.2):
        super().__init__(daemon=True)
        self.process = psutil.Process(int(pid))
        self.interval = interval
        self.stop_event = threading.Event()
        self.error = None

        # Keep the existing unit: KiB.
        self.peak_kb = (self.process.memory_info().rss / 1024)

    def run(self):
        try:
            while not self.stop_event.is_set():
                current_kb = (self.process.memory_info().rss / 1024)

                self.peak_kb = max(self.peak_kb, current_kb)
                self.stop_event.wait(self.interval)

        except psutil.Error as error:
            self.error = error

    def stop(self):
        self.stop_event.set()
        self.join()

        if self.error is not None:
            raise RuntimeError("JVM memory sampling failed.") from self.error

        if self.peak_kb <= 0:
            raise RuntimeError("No valid JVM memory sample was collected.")

        return self.peak_kb


def scaled_train(spark, feature_set, scale, partitions):
    train = read_split(spark, "train", feature_set, policy="original")
    if scale < 1:
        train = train.sample(withReplacement=False, fraction=scale, seed=42)
    elif scale > 1:
        # Replicate the split to emulate a larger dataset with the same distribution.
        copies = train
        for _ in range(int(scale) - 1):
            copies = copies.unionByName(train)
        train = copies
    return train.repartition(partitions)


def run_single(config):
    """Train and score one configuration; return measurements as a dict."""
    spark = start_spark(f"Scalability {config['model']}", master=config["master"],
                        shuffle_partitions=config["partitions"], driver_memory="4g")
    jvm_pid = spark._jvm.java.lang.ProcessHandle.current().pid()
    try:
        train = scaled_train(spark, config["feature_set"], config["scale"], config["partitions"])
        counts = train.agg(F.count("*").alias("n"), F.sum("isFraud").alias("fraud")).first()
        train = add_class_weights(train, counts["fraud"] / counts["n"]).cache()
        train_rows = train.count()  # Materialize the cache so reading is not timed.
        test = read_split(spark, "test", config["feature_set"], policy="original").repartition(config["partitions"]).cache()
        test_rows = test.count()

        classifier = make_classifier(config["model"], PARAMS[config["model"]], weighted=False)
        pipeline = Pipeline(stages=feature_stages(config["feature_set"], policy="original") + [classifier])

        sampler = MemorySampler(jvm_pid)
        sampler.start()

        try:
            start = time.perf_counter()
            model = pipeline.fit(train)
            train_seconds = time.perf_counter() - start
            start = time.perf_counter()
            model.transform(test).agg(F.sum(vector_to_array(F.col("probability"))[1])).first()
            score_seconds = time.perf_counter() - start
        finally:
            peak_kb = sampler.stop()

        return {
            "train_rows": train_rows,
            "num_features": model.stages[-1].numFeatures,
            "train_seconds": round(train_seconds, 2),
            "train_throughput_rows_per_s": round(train_rows / train_seconds, 1),
            "test_rows": test_rows,
            "score_seconds": round(score_seconds, 3),
            "score_throughput_rows_per_s": round(test_rows / score_seconds, 1),
            "peak_jvm_rss_mb": round(peak_kb / 1024, 1),
        }
    finally:
        spark.stop()


def append_row(row):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    new = not RUNS_PATH.exists()
    with RUNS_PATH.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def orchestrate(experiments, models, repeats):
    env = dict(os.environ)
    for experiment in experiments:
        for setting in EXPERIMENTS[experiment]:
            for model in models:
                for repeat in range(1, repeats + 1):
                    config = {**DEFAULT, **setting, "model": model}
                    command = [sys.executable, "-m", "src.experiments.scalability", "--single", json.dumps(config)]
                    result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, env=env)
                    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
                    if result.returncode != 0 or not lines:
                        raise RuntimeError(f"Experiment failed: " 
                                           f"{experiment}, {config}\n"
                                           f"{result.stderr[-2000:]}"
                                           )
                    measurements = json.loads(lines[-1][len("RESULT "):])
                    row = {
                        "experiment": experiment,
                        "model": model,
                        "repeat": repeat,
                        "feature_set": config["feature_set"],
                        "master": config["master"],
                        "cores": int(config["master"][len("local["):-1]),
                        "partitions": config["partitions"],
                        "scale": config["scale"],
                        **measurements,
                    }
                    append_row(row)
                    print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scalability experiments.")
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--single", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single:
        print("RESULT " + json.dumps(run_single(json.loads(args.single))), flush=True)
    else:
        orchestrate(args.experiments, args.models, args.repeats)
