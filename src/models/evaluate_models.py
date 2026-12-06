# evaluate_models.py
"""Model selection on validation and final evaluation on the untouched test split.

Validation stage: logistic regression and gradient-boosted trees are trained on the
train split for every combination of feature set, class weighting and a small
hyperparameter grid, and scored on validation.

Test stage: the best configuration of each model (by validation average precision)
and the majority-class baseline are evaluated once on test. Two alert thresholds are
fixed on validation: the top-5% review budget and the threshold that maximizes F1.

Outputs go to results/models/.
"""

import argparse
import csv
import time

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.data.data_preprocessing import PROCESSED_DIR, ROOT, start_spark


OUTPUT_DIR = ROOT / "results" / "models"
REVIEW_BUDGET = 0.05
BINARY_FEATURE = "has_identity"
TRAINING_AUDIT = ROOT / "results" / "data_audit" / "training_column_audit.csv"
FEATURE_POLICIES = ("original", "training_only")
# Feature sets of increasing size. "small" is the set used by the original model scripts.
SMALL_NUMERIC = ["TransactionAmt", "C1", "C2", "D1", "dist1", "V1"]
SMALL_CATEGORICAL = ["ProductCD", "card4", "card6", "M4", "DeviceType"]

# Every non-V transaction column with at most 60% missing values in the raw data.
MEDIUM_NUMERIC = (
    ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1"]
    + [f"C{i}" for i in range(1, 15)]
    + ["D1", "D2", "D3", "D4", "D5", "D10", "D11", "D15"]
)
MEDIUM_CATEGORICAL = (
    ["ProductCD", "card4", "card6", "P_emaildomain", "DeviceType"]
    + [f"M{i}" for i in range(1, 10)]
)

FEATURE_SETS = {
    "small": (SMALL_NUMERIC, SMALL_CATEGORICAL),
    "medium": (MEDIUM_NUMERIC, MEDIUM_CATEGORICAL),
    # The medium set plus the anonymized V columns with at most 50% missing values
    # (added in feature_columns from the data audit).
    "large": (MEDIUM_NUMERIC, MEDIUM_CATEGORICAL),
}

LR_GRID = [{"regParam": 0.001}, {"regParam": 0.01}, {"regParam": 0.1}]
GBT_GRID = [{"maxDepth": 5, "maxIter": 50}, {"maxDepth": 7, "maxIter": 50}, {"maxDepth": 5, "maxIter": 100}]


def low_missing_v_columns(limit_percent=50.0):
    path = ROOT / "results" / "data_audit" / "column_audit.csv"
    with path.open(encoding="utf-8") as file:
        return [
            row["column"] for row in csv.DictReader(file)
            if row["column"].startswith("V") and row["column"][1:].isdigit()
            and float(row["missing_percent"]) <= limit_percent
        ]


def feature_columns(feature_set, policy="original"):
    if policy not in FEATURE_POLICIES:
        raise ValueError(f"Unknown feature policy: {policy}")

    numeric, categorical = FEATURE_SETS[feature_set]
    numeric, categorical = list(numeric), list(categorical)

    # Preserve the fixed small feature set.
    if feature_set == "small":
        return numeric, categorical

    # Preserve historical feature selection.
    if policy == "original":
        if feature_set == "large":
            numeric += low_missing_v_columns()
        return numeric, categorical

    # Select features using training-only missingness.
    with TRAINING_AUDIT.open(encoding="utf-8") as file:
        missing = {
            row["column"]: float(row["missing_percent"])
            for row in csv.DictReader(file)
        }

    eligible = {
        c for c, pct in missing.items()
        if not (c.startswith("V") and c[1:].isdigit())
        and pct <= 60
        and c not in ("TransactionID", "TransactionDT", "isFraud")
    }

    # Require explicit typing for newly eligible features.
    unknown = eligible - set(numeric + categorical)
    if unknown:
        raise ValueError(f"Unclassified eligible features: {sorted(unknown)}")

    numeric = [c for c in numeric if c in eligible]
    categorical = [
        c for c in categorical
        if c in eligible or c == "DeviceType"
    ]

    if feature_set == "large":
        numeric += [
            c for c, pct in missing.items()
            if c.startswith("V") and c[1:].isdigit()
            and pct <= 50
        ]

    return numeric, categorical


def read_split(spark, name, feature_set, policy="original"):
    numeric, categorical = feature_columns(feature_set, policy)
    path = PROCESSED_DIR / name / "processed_data.csv"
    data = (
        spark.read.option("header", True)
        .option("escape", '"')
        .option("multiLine", True)
        .csv(str(path))
    )
    return data.select(
        F.col("TransactionID").cast("long").alias("TransactionID"),
        F.col("isFraud").cast("int").alias("isFraud"),
        F.col(BINARY_FEATURE).cast("int").alias(BINARY_FEATURE),
        *[F.col(c).cast("double").alias(c) for c in numeric],
        *categorical,
    ).repartition(32)


def add_class_weights(data, fraud_rate):
    # "Balanced" weights: each class contributes half of the total weight.
    fraud_weight = 0.5 / fraud_rate
    legit_weight = 0.5 / (1 - fraud_rate)
    return data.withColumn("weight", F.when(F.col("isFraud") == 1, fraud_weight).otherwise(legit_weight))


def feature_stages(feature_set, policy="original"):
    numeric, categorical = feature_columns(feature_set, policy)
    filled = [f"{c}_filled" for c in numeric]
    indexed = [f"{c}_index" for c in categorical]
    encoded = [f"{c}_encoded" for c in categorical]
    return [
        Imputer(inputCols=numeric, outputCols=filled, strategy="median"),
        StringIndexer(inputCols=categorical, outputCols=indexed, handleInvalid="keep"),
        OneHotEncoder(inputCols=indexed, outputCols=encoded, dropLast=False),
        VectorAssembler(inputCols=filled + encoded + [BINARY_FEATURE], outputCol="features"),
    ]


def make_classifier(family, params, weighted):
    weight = {"weightCol": "weight"} if weighted else {}
    if family == "logistic_regression":
        return LogisticRegression(labelCol="isFraud", featuresCol="features", family="binomial",
                                  maxIter=50, elasticNetParam=0.0, **params, **weight)
    return GBTClassifier(labelCol="isFraud", featuresCol="features", stepSize=0.1, seed=42, **params, **weight)


def collect_scores(model, data):
    rows = model.transform(data).select(
        "isFraud", vector_to_array(F.col("probability"))[1].alias("score")
    ).collect()
    labels = np.array([row["isFraud"] for row in rows], dtype=int)
    scores = np.array([row["score"] for row in rows], dtype=float)
    return labels, scores


def budget_threshold(scores, budget=REVIEW_BUDGET):
    ordered = np.sort(scores)[::-1]
    return float(ordered[max(1, int(len(ordered) * budget)) - 1])


def best_f1_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def threshold_metrics(labels, scores, threshold, prefix):
    flags = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, flags, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(labels, flags, average="binary", zero_division=0)
    return {
        f"{prefix}_threshold": round(threshold, 6),
        f"{prefix}_flag_rate": round(float(flags.mean()), 5),
        f"{prefix}_accuracy": round(float((tp + tn) / len(labels)), 5),
        f"{prefix}_precision": round(float(precision), 4),
        f"{prefix}_recall": round(float(recall), 4),
        f"{prefix}_f1": round(float(f1), 4),
        f"{prefix}_tn": int(tn), f"{prefix}_fp": int(fp), f"{prefix}_fn": int(fn), f"{prefix}_tp": int(tp),
    }


def append_row(path, row):
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def feature_names(model, data):
    attributes = model.transform(data.limit(1)).schema["features"].metadata["ml_attr"]["attrs"]
    names = {}
    for group in attributes.values():
        for attribute in group:
            names[attribute["idx"]] = attribute["name"]
    return [names[i] for i in range(len(names))]


def configurations(families, feature_sets):
    for family in families:
        grid = LR_GRID if family == "logistic_regression" else GBT_GRID
        for feature_set in feature_sets:
            for weighted in (False, True):
                # The default hyperparameters compare feature sets and weighting; the full
                # grid only runs on the large feature set to keep the run time manageable.
                params_list = grid if feature_set == "large" else grid[:1] if family == "gbt" else grid[1:2]
                for params in params_list:
                    yield family, feature_set, weighted, params

def selected_configurations(families, feature_sets):
    path = OUTPUT_DIR / "validation_runs.csv"

    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    for family in families:
        candidates = [
            row for row in rows
            if row["model"] == family
            and row["feature_set"] in feature_sets
        ]

        if not candidates:
            raise ValueError(f"No historical configuration for {family}")

        best = max(
            candidates,
            key=lambda row: float(row["validation_average_precision"]),
        )

        params = {
            k: float(v) if k == "regParam" else int(v)
            for k, v in (
                p.split("=") for p in best["params"].split(";")
            )
        }

        yield (
            family,
            best["feature_set"],
            best["class_weighting"] == "balanced",
            params,
        )

def main(families, feature_sets, policy="training_only", selected_only=False):
    output_dir = OUTPUT_DIR / policy

    if selected_only:
        output_dir = output_dir / "selected_only"

    configs = list(
        selected_configurations(families, feature_sets)
        if selected_only
        else configurations(families, feature_sets)
    )

    feature_sets = list(dict.fromkeys(config[1] for config in configs))
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_path = output_dir / "validation_runs.csv"
    if validation_path.exists():
        validation_path.unlink()

    spark = start_spark("Fraud Detection Model Evaluation", driver_memory="4g")
    best = {}
    try:
        splits = {}
        fraud_rate = None
        for feature_set in feature_sets:
            train = read_split(spark, "train", feature_set, policy)
            if fraud_rate is None:
                counts = train.agg(F.count("*").alias("n"), F.sum("isFraud").alias("fraud")).first()
                fraud_rate = counts["fraud"] / counts["n"]
            splits[feature_set] = {
                "train": add_class_weights(train, fraud_rate).cache(),
                "validation": read_split(spark, "validation", feature_set, policy).cache(),
            }

        for family, feature_set, weighted, params in configs:
            train = splits[feature_set]["train"]
            validation = splits[feature_set]["validation"]
            pipeline = Pipeline(stages=feature_stages(feature_set, policy) + [make_classifier(family, params, weighted)])

            start = time.perf_counter()
            model = pipeline.fit(train)
            train_seconds = time.perf_counter() - start
            labels, scores = collect_scores(model, validation)
            num_features = model.stages[-1].numFeatures

            row = {
                "model": family,
                "feature_set": feature_set,
                "num_features": num_features,
                "class_weighting": "balanced" if weighted else "none",
                "params": ";".join(f"{k}={v}" for k, v in params.items()),
                "train_seconds": round(train_seconds, 2),
                "validation_average_precision": round(float(average_precision_score(labels, scores)), 5),
                "validation_roc_auc": round(float(roc_auc_score(labels, scores)), 5),
                **threshold_metrics(labels, scores, budget_threshold(scores), "budget"),
            }
            append_row(validation_path, row)
            print({k: row[k] for k in ("model", "feature_set", "class_weighting", "params", "train_seconds",
                                       "validation_average_precision", "budget_f1")})

            if family not in best or row["validation_average_precision"] > best[family]["row"]["validation_average_precision"]:
                best[family] = {"row": row, "model": model, "feature_set": feature_set,
                                "validation": (labels, scores)}

        evaluate_test(spark, best, fraud_rate, policy, output_dir)
    finally:
        spark.stop()


def evaluate_test(spark, best, train_fraud_rate, policy, output_dir):
    test_rows = []
    curves = {}

    for family, entry in best.items():
        test = read_split(spark, "test", entry["feature_set"], policy)
        start = time.perf_counter()
        labels, scores = collect_scores(entry["model"], test)
        score_seconds = time.perf_counter() - start
        validation_labels, validation_scores = entry["validation"]

        config = entry["row"]
        test_rows.append({
            "model": family,
            "feature_set": config["feature_set"],
            "num_features": config["num_features"],
            "class_weighting": config["class_weighting"],
            "params": config["params"],
            "train_seconds": config["train_seconds"],
            "test_rows": len(labels),
            "test_score_seconds": round(score_seconds, 2),
            "test_average_precision": round(float(average_precision_score(labels, scores)), 5),
            "test_roc_auc": round(float(roc_auc_score(labels, scores)), 5),
            **threshold_metrics(labels, scores, budget_threshold(validation_scores), "budget"),
            **threshold_metrics(labels, scores, best_f1_threshold(validation_labels, validation_scores), "best_f1"),
        })
        precision, recall, _ = precision_recall_curve(labels, scores)
        curves[family] = (precision, recall, test_rows[-1]["test_average_precision"])

        if family == "gbt":
            names = feature_names(entry["model"], read_split(spark, "train", entry["feature_set"], policy))
            importances = entry["model"].stages[-1].featureImportances.toArray()
            ranked = sorted(zip(names, importances), key=lambda item: -item[1])[:20]
            with (output_dir / "gbt_feature_importance.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["feature", "importance"])
                writer.writerows((name, round(float(value), 5)) for name, value in ranked)

    # Majority-class baseline: always predicts legitimate; its score is the training fraud rate.
    labels = test_labels_for_baseline(spark)
    baseline_scores = np.full(len(labels), train_fraud_rate)
    test_rows.append({
        "model": "majority_baseline",
        "feature_set": "none",
        "num_features": 0,
        "class_weighting": "none",
        "params": "",
        "train_seconds": 0,
        "test_rows": len(labels),
        "test_score_seconds": 0,
        "test_average_precision": round(float(average_precision_score(labels, baseline_scores)), 5),
        "test_roc_auc": 0.5,
        **threshold_metrics(labels, baseline_scores, 1.0, "budget"),
        **threshold_metrics(labels, baseline_scores, 1.0, "best_f1"),
    })

    path = output_dir / "test_results.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        fields = list(dict.fromkeys(key for row in test_rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(test_rows)
    for row in test_rows:
        print({k: row[k] for k in ("model", "feature_set", "test_average_precision", "test_roc_auc",
                                   "budget_precision", "budget_recall", "budget_f1", "best_f1_f1")})

    # Downsampled precision-recall curves for plotting.
    with (output_dir / "test_pr_curves.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "recall", "precision", "average_precision"])
        for family, (precision, recall, ap) in curves.items():
            step = max(1, len(recall) // 2_000)
            for p, r in list(zip(precision, recall))[::step]:
                writer.writerow([family, round(float(r), 5), round(float(p), 5), ap])
        writer.writerow(["majority_baseline", 0.0, round(float(labels.mean()), 5), round(float(labels.mean()), 5)])
        writer.writerow(["majority_baseline", 1.0, round(float(labels.mean()), 5), round(float(labels.mean()), 5)])
    print(f"Results saved to {output_dir}")


def test_labels_for_baseline(spark):
    path = PROCESSED_DIR / "test" / "processed_data.csv"
    rows = spark.read.option("header", True).option("escape", '"').option("multiLine", True) \
        .csv(str(path)).select(F.col("isFraud").cast("int")).collect()
    return np.array([row[0] for row in rows], dtype=int)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select models on validation and evaluate on test.")
    parser.add_argument("--models", nargs="+", choices=["logistic_regression", "gbt"],
                        default=["logistic_regression", "gbt"])
    parser.add_argument("--feature-sets", nargs="+", choices=list(FEATURE_SETS), default=list(FEATURE_SETS))
    parser.add_argument(
        "--feature-policy",
        choices=FEATURE_POLICIES,
        default="training_only",
        help="Feature selection policy (default: training_only).",
    )
    parser.add_argument(
    "--selected-only",
    action="store_true",
    help="Evaluate previously selected validation configurations only.",
    )
    args = parser.parse_args()
    main(
    args.models,
    args.feature_sets,
    args.feature_policy,
    args.selected_only,
    )
