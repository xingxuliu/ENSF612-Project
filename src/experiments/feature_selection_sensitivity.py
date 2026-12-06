"""Compare original and training-only large features on validation, without changing existing results."""
import csv
import time
from pathlib import Path
from pyspark.ml import Pipeline
from sklearn.metrics import average_precision_score
from src.models import evaluate_models as ev


def main():
    source = ev.OUTPUT_DIR / 'validation_runs.csv'
    output = ev.OUTPUT_DIR / 'feature_selection_sensitivity.csv'
    if output.exists():
        raise FileExistsError(output)
    with source.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    best = {family: max((r for r in rows if r['model'] == family and r['feature_set'] == 'large'),
                        key=lambda r: float(r['validation_average_precision']))
            for family in ('logistic_regression', 'gbt')}

    spark = ev.start_spark('Feature Selection Sensitivity', driver_memory='4g')
    results = []
    try:
        for policy in ('original', 'training_only'):
            train = ev.read_split(spark, 'train', 'large', policy).cache()
            validation = ev.read_split(spark, 'validation', 'large', policy).cache()
            try:
                counts = train.agg(ev.F.count('*').alias('n'), ev.F.sum('isFraud').alias('fraud')).first()
                validation.count()
                for family, config in best.items():
                    params = {k: float(v) if k == 'regParam' else int(v)
                              for k, v in (p.split('=') for p in config['params'].split(';'))}
                    weighted = config['class_weighting'] == 'balanced'
                    fit_data = ev.add_class_weights(train, counts['fraud']/counts['n']) if weighted else train
                    pipeline = Pipeline(stages=ev.feature_stages('large', policy) + [ev.make_classifier(family, params, weighted)])
                    start = time.perf_counter()
                    model = pipeline.fit(fit_data)
                    elapsed = time.perf_counter() - start
                    labels, scores = ev.collect_scores(model, validation)
                    row = dict(policy=policy, model=family, params=config['params'], class_weighting=config['class_weighting'],
                               num_features=model.stages[-1].numFeatures, train_seconds=round(elapsed, 2),
                               validation_average_precision=round(float(average_precision_score(labels, scores)), 5),
                               **ev.threshold_metrics(labels, scores, ev.budget_threshold(scores), 'budget'))
                    results.append(row)
                    print(row, flush=True)
            finally:
                train.unpersist()
                validation.unpersist()
    finally:
        spark.stop()
    with output.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('Saved:', output)


if __name__ == '__main__':
    main()
