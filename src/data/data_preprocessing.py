# data_preprocessing.py

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from pyspark.sql import SparkSession, functions as F


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLIT_NAMES = ("train", "validation", "test")


def start_spark(app_name):
    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[6]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def inspect_inputs(transactions, identity, transaction_count, identity_count):
    print(f"transactions.shape: ({transaction_count:,}, {len(transactions.columns)})")
    print(f"identity.shape: ({identity_count:,}, {len(identity.columns)})")

    # Preview a few columns.
    preview = transactions.select("TransactionID", "TransactionDT", "TransactionAmt", "isFraud")
    preview.printSchema()
    preview.show(5, truncate=False)
    identity.select("TransactionID", "DeviceType").show(5, truncate=False)

    # This numeric cast is only for the summary.
    transactions.select("TransactionDT", F.col("TransactionAmt").cast("double").alias("TransactionAmt")).summary().show()

    # Group by "isFraud", create a column named "count" in the label_counts table.
    label_counts = transactions.groupBy("isFraud").count()
    label_counts.withColumn(
        "percent", F.round(100.0 * F.col("count") / transaction_count, 4)
    ).orderBy("isFraud").show()


def clean_keys(data, name, original_count):
    if data.filter(F.col("TransactionID").isNull()).take(1):
        raise ValueError(f"{name}: missing TransactionID.")

    repeated_ids = data.groupBy("TransactionID").count().filter(F.col("count") > 1)
    if not repeated_ids.take(1):
        print(f"{name}: removed 0 duplicate rows.")
        return data, original_count

    # Run full-row deduplication only if repeated IDs are present.
    cleaned = data.dropDuplicates()
    conflicts = cleaned.groupBy("TransactionID").count().filter(F.col("count") > 1).take(1)
    if conflicts:
        raise ValueError(f"{name}: conflicting rows for ID {conflicts[0]['TransactionID']}.")

    cleaned_count = cleaned.count()
    print(f"{name}: removed {original_count - cleaned_count:,} duplicate rows.")
    return cleaned, cleaned_count


def find_cutoffs(transactions, row_count, validation_start_percent, test_start_percent):
    # Use row positions to choose timestamp cutoffs.
    ordered = transactions.select("TransactionDT").orderBy("TransactionDT")
    validation_start = ordered.offset(row_count * validation_start_percent // 100).first()["TransactionDT"]
    test_start = ordered.offset(row_count * test_start_percent // 100).first()["TransactionDT"]
    if validation_start >= test_start:
        raise ValueError("The validation start timestamp must be earlier than the test start timestamp.")

    print(f"Validation start: {validation_start:,}")
    print(f"Test start: {test_start:,}")
    return validation_start, test_start


def save_splits(data, expected_rows):
    if PROCESSED_DIR.exists():
        raise FileExistsError(f"Output directory already exists: {PROCESSED_DIR}")

    # Publish the dataset only after all three files save succeed.
    with TemporaryDirectory(prefix="processed-", dir=PROCESSED_DIR.parent) as temp_dir:
        staged = Path(temp_dir) / "processed"

        for name in SPLIT_NAMES:
            split = data.filter(F.col("split") == name).drop("split")
            folder = staged / name
            folder.mkdir(parents=True)
            output = folder / "processed_data.csv"

            # Stream Spark rows to Python and write them using the local file system.
            rows = split.toLocalIterator(prefetchPartitions=False)
            written = 0
            with output.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(split.columns)
                for row in rows:
                    writer.writerow(row)
                    written += 1

            if written != expected_rows[name]:
                raise ValueError(f"{name}: expected {expected_rows[name]:,} rows, wrote {written:,}.")
            print(f"{name}: wrote {written:,} rows.")

        staged.rename(PROCESSED_DIR)

    print(f"Prepared datasets saved to {PROCESSED_DIR}")


def prepare_data(spark, inspect_only, validation_start_percent, test_start_percent):
    # Keep source features. Each model decides which features to use.
    transactions = spark.read.csv((RAW_DIR / "train_transaction.csv").as_uri(), header=True)
    identity = spark.read.csv((RAW_DIR / "train_identity.csv").as_uri(), header=True)

    # Cast the join key, split key, and label to numeric types.
    transactions = (
        transactions.withColumn("TransactionID", F.col("TransactionID").cast("long"))
        .withColumn("TransactionDT", F.col("TransactionDT").cast("long"))
        .withColumn("isFraud", F.col("isFraud").cast("int"))
    )
    identity = identity.withColumn("TransactionID", F.col("TransactionID").cast("long"))

    transaction_count = transactions.count()
    if transaction_count == 0:
        raise ValueError("The transaction file is empty.")
    identity_count = identity.count()
    inspect_inputs(transactions, identity, transaction_count, identity_count)

    transactions, row_count = clean_keys(transactions, "Transactions", transaction_count)
    identity, _ = clean_keys(identity, "Identity", identity_count)
    invalid = transactions.filter(
        F.col("TransactionDT").isNull()
        | F.col("isFraud").isNull()
        | ~F.col("isFraud").isin(0, 1)
    )
    if invalid.take(1):
        raise ValueError("Each transaction needs a timestamp and a binary label.")

    validation_start, test_start = find_cutoffs(transactions, row_count, validation_start_percent, test_start_percent)
    time = F.col("TransactionDT")
    split = (
        F.when(time < validation_start, "train")
        .when(time < test_start, "validation")
        .otherwise("test")
    )

    # A left join keeps transactions that do not have an identity record.
    data = transactions.withColumn("split", split).join(
        identity.withColumn("has_identity", F.lit(1)), on="TransactionID", how="left"
    ).fillna({"has_identity": 0})

    stats = data.groupBy("split").agg(
        F.count("*").alias("rows"),
        F.sum("isFraud").alias("fraud_rows"),
        F.avg("has_identity").alias("identity_coverage"),
        F.min("TransactionDT").alias("first_time"),
        F.max("TransactionDT").alias("last_time"),
    ).orderBy("first_time").collect()

    if {row["split"] for row in stats} != set(SPLIT_NAMES):
        raise ValueError("Expected non-empty train, validation, and test splits.")
    if sum(row["rows"] for row in stats) != row_count:
        raise ValueError("The identity join changed the transaction count.")
    for row in stats:
        print(f"{row['split']}: {row['rows']:,} rows, {row['fraud_rows']:,} fraud, "
              f"{row['identity_coverage']:.2%} identity coverage, "
              f"time {row['first_time']:,} to {row['last_time']:,}")

    if inspect_only:
        print("Inspection complete.")
    else:
        expected_rows = {row["split"]: row["rows"] for row in stats}
        save_splits(data, expected_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect and prepare IEEE-CIS data.")
    parser.add_argument("--inspect-only", action="store_true", help="Skip Data Export.")
    args = parser.parse_args()

    spark = start_spark("Data Preprocessing")
    try:
        prepare_data(spark, args.inspect_only, 60, 80)
    finally:
        spark.stop()
