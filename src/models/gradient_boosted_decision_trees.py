# gradient_boosted_decision_trees.py
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from src.data.data_preprocessing import start_spark
from src.models.baseline_and_logistic_regression import build_feature_stages, print_budget_metrics, read_data


def main():
    spark = start_spark("Fraud Detection GBT")
    try:
        train = read_data(spark, "train").cache()
        validation = read_data(spark, "validation")

        classifier = GBTClassifier(
            labelCol="isFraud",
            featuresCol="features",
            maxDepth=5,
            maxIter=50,
            stepSize=0.1,
            seed=42,
        )
        model = Pipeline(stages=build_feature_stages() + [classifier]).fit(train)

        # Collect only the fields needed for evaluation.
        rows = model.transform(validation).select(
            "TransactionID",
            "isFraud",
            vector_to_array(F.col("probability"))[1].alias("score"),
        ).collect()

        print(f"Training rows: {train.count():,}")
        print(f"Validation rows: {len(rows):,}")
        print_budget_metrics("Gradient boosted decision trees", rows)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
