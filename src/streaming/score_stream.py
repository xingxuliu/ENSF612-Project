# score_stream.py
"""Train each model on the train split, fix an alert threshold on validation, and score
the test split. The scored test split is the transaction stream replayed by
stream_simulation.py.

The threshold flags the top 5% of validation transactions (the review budget used in the
model scripts) and is then held fixed, so no test information reaches the threshold.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from src.data.data_preprocessing import PROCESSED_DIR, ROOT, start_spark
from src.models.baseline_and_logistic_regression import build_feature_stages, read_data


OUTPUT_DIR = ROOT / "results" / "streaming"
REVIEW_BUDGET = 0.05
MODEL_NAMES = ("logistic_regression", "gbt")


def classifiers():
    # Original fixed model configurations for small-feature streaming experiments.
    return {
        "logistic_regression": LogisticRegression(
            labelCol="isFraud", featuresCol="features", family="binomial",
            maxIter=50, regParam=0.01, elasticNetParam=0.0,
        ),
        "gbt": GBTClassifier(
            labelCol="isFraud", featuresCol="features",
            maxDepth=5, maxIter=50, stepSize=0.1, seed=42,
        ),
    }


def read_cards(spark, name):
    path = PROCESSED_DIR / name / "processed_data.csv"
    data = spark.read.option("header", True).option("escape", '"').option("multiLine", True).csv(str(path))
    return data.select(
        F.col("TransactionID").cast("long").alias("TransactionID"),
        F.coalesce(F.col("card1").cast("long"), F.lit(-1)).alias("card1"),
    )


def score(model, data):
    return model.transform(data).select(
        "TransactionID", "TransactionDT", "isFraud",
        vector_to_array(F.col("probability"))[1].alias("score"),
    )


def budget_threshold(scores, budget):
    # Lowest score inside the top `budget` fraction.
    ordered = np.sort(scores)[::-1]
    return float(ordered[max(1, int(len(ordered) * budget)) - 1])


def write_stream(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["TransactionID", "TransactionDT", "card1", "isFraud", "score", "flagged"])
        writer.writerows(rows)


def main(model_names):
    spark = start_spark("Fraud Detection Stream Scoring")
    summary = []
    try:
        train = read_data(spark, "train").cache()
        validation = read_data(spark, "validation").cache()
        test = read_data(spark, "test").join(read_cards(spark, "test"), on="TransactionID").cache()
        train_rows = train.count()
        validation.count()
        test_rows = test.count()

        for name in model_names:
            classifier = classifiers()[name]
            start = time.perf_counter()
            model = Pipeline(stages=build_feature_stages() + [classifier]).fit(train)
            train_seconds = time.perf_counter() - start

            validation_scores = np.array([row["score"] for row in score(model, validation).collect()])
            threshold = budget_threshold(validation_scores, REVIEW_BUDGET)

            start = time.perf_counter()
            rows = (
                model.transform(test)
                .select(
                    "TransactionID", "TransactionDT", "card1", "isFraud",
                    vector_to_array(F.col("probability"))[1].alias("score"),
                )
                .orderBy("TransactionDT", "TransactionID")
                .collect()
            )
            score_seconds = time.perf_counter() - start

            stream = [
                (r["TransactionID"], r["TransactionDT"], r["card1"], r["isFraud"], r["score"], int(r["score"] >= threshold))
                for r in rows
            ]
            write_stream(OUTPUT_DIR / f"stream_{name}.csv", stream)

            labels = [r[3] for r in stream]
            flags = [r[5] for r in stream]
            precision, recall, f1, _ = precision_recall_fscore_support(labels, flags, average="binary", zero_division=0)
            summary.append({
                "model": name,
                "train_rows": train_rows,
                "test_rows": test_rows,
                "train_seconds": round(train_seconds, 2),
                "test_score_seconds": round(score_seconds, 2),
                "test_score_throughput_per_s": round(test_rows / score_seconds, 1),
                "validation_threshold": threshold,
                "validation_flag_rate": round(float(np.mean(validation_scores >= threshold)), 6),
                "test_flag_rate": round(sum(flags) / len(flags), 6),
                "test_fraud_rate": round(sum(labels) / len(labels), 6),
                "test_average_precision": round(average_precision_score(labels, [r[4] for r in stream]), 4),
                "test_precision": round(precision, 4),
                "test_recall": round(recall, 4),
                "test_f1": round(f1, 4),
            })
            print(summary[-1])
    finally:
        spark.stop()

    with (OUTPUT_DIR / "stream_models.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Scored streams saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score the test split for the streaming simulation.")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    main(parser.parse_args().models)
