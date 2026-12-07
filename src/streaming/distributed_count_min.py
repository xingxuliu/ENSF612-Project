# distributed_count_min.py
"""Distributed Count-Min Sketch on Spark, compared with an exact distributed count.

Each partition builds a local sketch (same width, depth and seed, so the same hash
functions), and the local sketches are combined with a tree reduction of counter-wise
sums. Because Count-Min is mergeable, the result is identical to a sketch built in one
sequential pass. The estimated logical counter payload is w x d x 8 bytes per partition,
excluding serialization and Spark communication overhead. The exact comparison
estimates one 16-byte record per distinct key per partition.

Experiment: count transactions per card1 over all 590,540 labeled transactions,
replicated up to 16x (about 9.4 million rows), and over several partition counts.
Results go to results/streaming/distributed_count_min.csv.
"""

import argparse
import csv
import os
import time

import numpy as np
from pyspark.sql import functions as F

from src.data.data_preprocessing import PROCESSED_DIR, ROOT, SPLIT_NAMES, start_spark
from src.streaming.count_min import CountMinSketch


OUTPUT_PATH = ROOT / "results" / "streaming" / "distributed_count_min.csv"
WIDTH = 2_048
DEPTH = 4
SEED = 42


def partition_sketch(width, depth, seed):
    def build(keys):
        sketch = CountMinSketch(width, depth, seed=seed)
        for key in keys:
            sketch.add(key)
        yield sketch
    return build


def distributed_sketch(keys_rdd, width=WIDTH, depth=DEPTH, seed=SEED):
    """Build one sketch per partition, then merge them with a tree reduction."""
    return keys_rdd.mapPartitions(partition_sketch(width, depth, seed)).treeReduce(lambda a, b: a.merge(b))


def read_cards(spark):
    frames = []
    for name in SPLIT_NAMES:
        path = PROCESSED_DIR / name / "processed_data.csv"
        data = spark.read.option("header", True).option("escape", '"').option("multiLine", True).csv(str(path))
        frames.append(data.select(F.coalesce(F.col("card1").cast("long"), F.lit(-1)).alias("card1")))
    cards = frames[0]
    for frame in frames[1:]:
        cards = cards.unionByName(frame)
    return cards


def replicate(data, factor):
    result = data
    for _ in range(factor - 1):
        result = result.unionByName(data)
    return result


def run(spark, base, replication, partitions):
    data = replicate(base, replication).repartition(partitions).cache()
    rows = data.count()

    # Exact distributed count: Spark SQL hash aggregation with a shuffle of partial counts.
    start = time.perf_counter()
    exact_rows = data.groupBy("card1").count().collect()
    exact_seconds = time.perf_counter() - start
    exact = {row["card1"]: row["count"] for row in exact_rows}

    # Records the exact method shuffles: distinct keys per partition after map-side combine.
    shuffled_records = sum(
        data.rdd.mapPartitions(lambda part: [len({row[0] for row in part})]).collect()
    )

    keys = data.rdd.map(lambda row: row[0])
    start = time.perf_counter()
    sketch = distributed_sketch(keys)
    sketch_seconds = time.perf_counter() - start

    over = np.array([sketch.estimate(key) - count for key, count in exact.items()])
    true_top = sorted(exact, key=lambda key: (-exact[key], key))[:10]
    sketch_top = sorted(exact, key=lambda key: (-sketch.estimate(key), key))[:10]
    data.unpersist()

    return {
        "replication": replication,
        "rows": rows,
        "partitions": partitions,
        "distinct_cards": len(exact),
        "width": WIDTH,
        "depth": DEPTH,
        "exact_groupby_seconds": round(exact_seconds, 3),
        "sketch_seconds": round(sketch_seconds, 3),
        "sketch_rows_per_s": round(rows / sketch_seconds, 1),
        "exact_shuffled_records": shuffled_records,
        "exact_shuffled_bytes": shuffled_records * 16,  # 8-byte key + 8-byte count.
        "sketch_transfer_bytes": partitions * WIDTH * DEPTH * 8,  # One 64-bit table per partition.
        "sketch_memory_bytes": WIDTH * DEPTH * 8,
        "exact_result_bytes": len(exact) * 16,
        "mean_overestimate": round(float(over.mean()), 3),
        "max_overestimate": int(over.max()),
        "mean_relative_overestimate": round(float(np.mean(over / np.array(list(exact.values())))), 5),
        "top10_recall": len(set(true_top) & set(sketch_top)) / 10,
        "sketch_total_matches_rows": sketch.total == rows,
    }


def check_matches_sequential(spark, base):
    """The merged distributed sketch must equal a sequential sketch of the same keys."""
    keys = [row[0] for row in base.collect()]
    sequential = CountMinSketch(WIDTH, DEPTH, seed=SEED)
    for key in keys:
        sequential.add(key)
    distributed = distributed_sketch(base.repartition(24).rdd.map(lambda row: row[0]))
    identical = distributed.table == sequential.table and distributed.total == sequential.total
    print(f"Distributed sketch identical to sequential sketch: {identical}")
    if not identical:
        raise AssertionError("Merged sketch differs from the sequential sketch.")
    return identical


def main(replications, partition_counts):
    # Spark's Python workers must be able to import src.streaming.count_min.
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    spark = start_spark("Distributed Count-Min Sketch", driver_memory="4g")
    rows = []
    try:
        base = read_cards(spark).cache()
        base.count()
        check_matches_sequential(spark, base)
        for replication in replications:
            for partitions in partition_counts:
                rows.append(run(spark, base, replication, partitions))
                print(rows[-1], flush=True)
    finally:
        spark.stop()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distributed Count-Min Sketch experiment.")
    parser.add_argument("--replications", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--partitions", nargs="+", type=int, default=[6, 24, 96])
    args = parser.parse_args()
    main(args.replications, args.partitions)
