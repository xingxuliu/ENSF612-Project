# data_preprocessing.py

import argparse
import csv
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from pyspark.sql import SparkSession, functions as F


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLIT_NAMES = ("train", "validation", "test")
AUDIT_DIR = ROOT / "results" / "data_audit"


def start_spark(app_name, master="local[6]", shuffle_partitions=8, driver_memory=None):
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
    )
    # In local mode the driver JVM runs the executors, so this caps Spark's heap.
    # It only takes effect when the JVM is first launched.
    if driver_memory:
        builder = builder.config("spark.driver.memory", driver_memory)
    spark = builder.getOrCreate()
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


def audit_table(data, path, row_count):
    # Nulls, empty strings, and strings containing only spaces are counted as missing.
    expressions = []

    for name in data.columns:
        value = F.col(name)
        is_missing = (value.isNull() | (F.trim(value.cast("string")) == ""))
        expressions.append(F.sum(F.when(is_missing, 1).otherwise(0)).alias(name))

    missing_counts = data.agg(*expressions).first().asDict()

    column_records = []

    for field in data.schema.fields:
        missing_count = int(missing_counts[field.name] or 0)

        column_records.append(
            {
                "source_file": path.name,
                "column": field.name,
                "spark_type": field.dataType.simpleString(),
                "missing_count": missing_count,
                "missing_percent": (
                    round(100.0 * missing_count / row_count, 4)
                    if row_count > 0
                    else 0.0
                ),
            }
        )

    # Count IDs that occur more than once.
    duplicate_id_groups = (data.groupBy("TransactionID").count().filter(F.col("count") > 1).count())

    file_record = {
        "source_file": path.name,
        "size_bytes": path.stat().st_size,
        "rows_before_cleaning": row_count,
        "columns": len(data.columns),
        "missing_id_rows": int(missing_counts["TransactionID"] or 0),
        "duplicate_id_groups": duplicate_id_groups,
        "columns_with_missing_values": sum(
            record["missing_count"] > 0
            for record in column_records
        ),
    }

    return file_record, column_records


def save_audit_report(file_records, column_records):
    # Keep the source-table reports beside the separate training audit.
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    tables = [("file_summary.csv", file_records), ("column_audit.csv", column_records)]

    for filename, records in tables:
        path = AUDIT_DIR / filename

        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    print(f"Data audit reports saved to {AUDIT_DIR}")


def clean_keys(data, name, input_count):
    if data.filter(F.col("TransactionID").isNull()).take(1):
        raise ValueError(f"{name}: missing TransactionID.")

    repeated_ids = data.groupBy("TransactionID").count().filter(F.col("count") > 1)
    if not repeated_ids.take(1):
        print(f"{name}: removed 0 duplicate rows.")
        return data, input_count

    # Run full-row deduplication only if repeated IDs are present.
    cleaned = data.dropDuplicates()
    conflicts = cleaned.groupBy("TransactionID").count().filter(F.col("count") > 1).take(1)
    if conflicts:
        raise ValueError(f"{name}: conflicting rows for ID {conflicts[0]['TransactionID']}.")

    cleaned_count = cleaned.count()
    print(f"{name}: removed {input_count - cleaned_count:,} duplicate rows.")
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
            split = split.repartition(32)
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


def prepare_data(spark, inspect_only, validation_start_percent, test_start_percent, audit_only=False):
    if not (0 < validation_start_percent < test_start_percent < 100):
        raise ValueError("Split percentages must satisfy 0 < validation start < test start < 100.")

    # Keep source features. Each model decides which features to use.
    transactions = spark.read.csv(str(RAW_DIR / "train_transaction.csv"), header=True)
    identity = spark.read.csv(str(RAW_DIR / "train_identity.csv"), header=True)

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

    # Audit the source tables.
    transaction_file, transaction_columns = audit_table(
        transactions,
        RAW_DIR / "train_transaction.csv",
        transaction_count,
    )

    identity_file, identity_columns = audit_table(
        identity,
        RAW_DIR / "train_identity.csv",
        identity_count,
    )

    transactions, row_count = clean_keys(transactions, "Transactions", transaction_count)
    identity, clean_identity_count = clean_keys(identity, "Identity", identity_count)

    transaction_file["rows_after_cleaning"] = row_count
    transaction_file["removed_exact_duplicate_rows"] = (transaction_count - row_count)

    identity_file["rows_after_cleaning"] = clean_identity_count
    identity_file["removed_exact_duplicate_rows"] = (identity_count - clean_identity_count)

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
        F.sum("has_identity").alias("identity_matches"),
        F.min("TransactionDT").alias("first_time"),
        F.max("TransactionDT").alias("last_time"),
    ).orderBy("first_time").collect()

    if {row["split"] for row in stats} != set(SPLIT_NAMES):
        raise ValueError("Expected non-empty train, validation, and test splits.")
    if sum(row["rows"] for row in stats) != row_count:
        raise ValueError("The identity join changed the transaction count.")

    stats_by_name = {row["split"]: row for row in stats}
    train = stats_by_name["train"]
    validation = stats_by_name["validation"]
    test = stats_by_name["test"]

    if train["last_time"] >= validation["first_time"] or validation["last_time"] >= test["first_time"]:
        raise ValueError("Chronological split time ranges overlap.")

    matched_count = sum(row["identity_matches"] for row in stats)
    print(f"Transactions retained by left join: {row_count:,}")
    print(f"Transactions with identity: {matched_count:,}")
    print(f"Transactions without identity: {row_count - matched_count:,}")

    for row in stats:
        print(f"{row['split']}: {row['rows']:,} rows, {row['fraud_rows']:,} fraud, "
              f"{row['identity_coverage']:.2%} identity coverage, "
              f"time {row['first_time']:,} to {row['last_time']:,}")

    if inspect_only:
        print("Inspection complete.")
    elif audit_only:
        save_audit_report(
            [transaction_file, identity_file],
            transaction_columns + identity_columns,
        )
    else:
        expected_rows = {row["split"]: row["rows"] for row in stats}
        save_splits(data, expected_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect and prepare IEEE-CIS data.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inspect-only", action="store_true", help="Print inspection results without exporting processed datasets.")
    modes.add_argument("--audit-only", action="store_true", help="Save audit CSVs without exporting processed datasets.")
    args = parser.parse_args()

    spark = start_spark("Data Preprocessing")
    try:
        prepare_data(spark, args.inspect_only, 60, 80, audit_only=args.audit_only)
    finally:
        spark.stop()
