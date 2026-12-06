# baseline_and_logistic_regression.py
import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from src.data.data_preprocessing import PROCESSED_DIR, start_spark

# Historical fixed threshold retained for baseline comparison.
# Validation-derived budget and percentile thresholds are evaluated separately.
THRESHOLD = 0.104776
# Feature selection.
NUMERIC_FEATURES = ["TransactionAmt", "C1", "C2", "D1", "dist1", "V1"]
CATEGORICAL_FEATURES = ["ProductCD", "card4", "card6", "M4", "DeviceType"]
BINARY_FEATURE = "has_identity"


def read_data(spark, name):
    path = PROCESSED_DIR / name / "processed_data.csv"

    data = (
        spark.read.option("header", True)
        .option("escape", '"')
        .option("multiLine", True)
        .csv(str(path))
    )

    # Keep identifiers, time, and labels separate from the feature lists.
    return data.select(
        F.col("TransactionID").cast("long").alias("TransactionID"),
        F.col("TransactionDT").cast("long").alias("TransactionDT"),
        F.col("isFraud").cast("int").alias("isFraud"),
        F.col(BINARY_FEATURE).cast("int").alias(BINARY_FEATURE),
        *[F.col(name).cast("double").alias(name) for name in NUMERIC_FEATURES],
        *CATEGORICAL_FEATURES,
    ).repartition(32)


def build_feature_stages():
    filled_columns = [f"{name}_filled" for name in NUMERIC_FEATURES]
    index_columns = [f"{name}_index" for name in CATEGORICAL_FEATURES]
    encoded_columns = [f"{name}_encoded" for name in CATEGORICAL_FEATURES]

    imputer = Imputer(inputCols=NUMERIC_FEATURES, outputCols=filled_columns, strategy="median")
    indexer = StringIndexer(inputCols=CATEGORICAL_FEATURES, outputCols=index_columns, handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=index_columns, outputCols=encoded_columns, dropLast=False)
    assembler = VectorAssembler(inputCols=filled_columns + encoded_columns + [BINARY_FEATURE], outputCol="features")

    return [imputer, indexer, encoder, assembler]


def print_metrics(name, labels, scores, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=0)
    alerts = tp + fp

    print(f"\n{name}")
    print(f"  Average precision: {average_precision_score(labels, scores):.4f}")
    print(f"  Accuracy: {(tp + tn) / len(labels):.4f}")
    print(f"  Fraud precision: {precision:.4f}")
    print(f"  Fraud recall: {recall:.4f}")
    print(f"  Fraud F1: {f1:.4f}")
    print(f"  TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}")
    print(f"  Alerts: {alerts:,}/{len(labels):,} ({alerts / len(labels):.2%})")


def print_budget_metrics(name, rows):
    # Rank by fraud score and break ties by transaction ID.
    ranked = sorted(rows, key=lambda row: (-row["score"], row["TransactionID"]))
    budget_count = len(ranked) * 5 // 100

    labels = [row["isFraud"] for row in ranked]
    scores = [row["score"] for row in ranked]
    flags = [int(index < budget_count) for index in range(len(ranked))]

    print_metrics(f"{name} (top 5% review budget)", labels, scores, flags)
    if budget_count:
        print(f"  Lowest reviewed score: {scores[budget_count - 1]!r}")


def main():
    spark = start_spark("Fraud Detection Baseline and Logistic Regression")
    classifier = LogisticRegression(
        labelCol="isFraud",
        featuresCol="features",
        family="binomial",
        maxIter=50,
        regParam=0.01,
        elasticNetParam=0.0,
        threshold=THRESHOLD,
    )

    try:
        train = read_data(spark, "train").cache()
        validation = read_data(spark, "validation")

        # Baseline: learn the majority class.
        counts = train.agg(
            F.count("*").alias("rows"),
            F.sum("isFraud").alias("fraud_rows"),
        ).first()
        train_rows = counts["rows"]
        train_fraud = counts["fraud_rows"]
        prior = train_fraud / train_rows
        majority_class = int(train_fraud > train_rows - train_fraud)

        # Fit the model on train only.
        model = Pipeline(stages=build_feature_stages() + [classifier]).fit(train)

        # Collect only the fields needed for evaluation.
        rows = model.transform(validation).select(
            "TransactionID",
            "isFraud",
            vector_to_array(F.col("probability"))[1].alias("score"),
            F.col("prediction").cast("int").alias("prediction"),
        ).collect()
        print_budget_metrics("Logistic regression", rows)
        labels = [row["isFraud"] for row in rows]

        scores = np.array([row["score"] for row in rows], dtype=float)
        p90, p95, p99 = np.quantile(scores, [0.90, 0.95, 0.99])
        print("\nValidation fraud scores")
        print(f"  Maximum: {scores.max():.6f}")
        print(f"  P90:     {p90:.6f}")
        print(f"  P95:     {p95:.6f}")
        print(f"  P99:     {p99:.6f}")

        print(f"Training rows: {train_rows:,}")
        print(f"Validation rows: {len(rows):,}")
        print(f"Training fraud rate: {prior:.4%}")
        print_metrics(
            "Majority-class baseline",
            labels,
            [prior] * len(rows),
            [majority_class] * len(rows),
        )
        print_metrics(
            f"Logistic regression (threshold={THRESHOLD:.6f})",
            labels,
            [row["score"] for row in rows],
            [row["prediction"] for row in rows],
        )
        for name, threshold in [("P99", p99), ("P95", p95), ("P90", p90)]:
            # For this comparison, flag scores at or above the cutoff.
            flags = (scores >= threshold).astype(int)

            print_metrics(
                f"Logistic regression ({name}, threshold={threshold:.6f})",
                labels,
                scores,
                flags,
            )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
