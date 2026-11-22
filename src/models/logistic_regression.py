# logistic_regression.py
from pyspark.sql import functions as F
from src.data.data_preprocessing import PROCESSED_DIR, start_spark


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
        .csv(path.as_uri())
    )

    # Keep identifiers, time, and labels separate from the feature lists.
    return data.select(
        F.col("TransactionID").cast("long").alias("TransactionID"),
        F.col("TransactionDT").cast("long").alias("TransactionDT"),
        F.col("isFraud").cast("int").alias("isFraud"),
        F.col(BINARY_FEATURE).cast("int").alias(BINARY_FEATURE),
        *[F.col(name).cast("double").alias(name) for name in NUMERIC_FEATURES],
        *CATEGORICAL_FEATURES,
    )


if __name__ == "__main__":
    spark = start_spark("Logistic Regression")
    try:
        train = read_data(spark, "train")
        validation = read_data(spark, "validation")
        train.printSchema()
        print(f"Training rows: {train.count():,}")
        print(f"Validation rows: {validation.count():,}")
    finally:
        spark.stop()
