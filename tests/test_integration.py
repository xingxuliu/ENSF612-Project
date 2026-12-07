"""Validate saved component handoffs without retraining Spark models."""
import csv
import io
import json
import math
import unittest
import zipfile
from pathlib import Path
from src.models.evaluate_models import feature_columns

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
MODELS = ('logistic_regression', 'gbt')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


class TestIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Read only the shared fields; support the supplied ZIP archives too.
        cls.splits = {}
        cls.schemas = {}
        for name in ('train', 'validation', 'test'):
            folder = ROOT / 'data' / 'processed' / name
            path = folder / 'processed_data.csv'
            if path.exists():
                with path.open(encoding='utf-8-sig', newline='') as file:
                    cls.load_split(name, file)
            else:
                with zipfile.ZipFile(folder / 'processed_data.zip') as archive:
                    with io.TextIOWrapper(archive.open('processed_data.csv'), encoding='utf-8-sig', newline='') as file:
                        cls.load_split(name, file)

    @classmethod
    def load_split(cls, name, file):
        reader = csv.DictReader(file)
        cls.schemas[name] = set(reader.fieldnames or [])
        cls.splits[name] = [(int(r['TransactionID']), int(r['TransactionDT']), int(r['isFraud'])) for r in reader]

    def test_processed_schema(self):
        required = {'TransactionID', 'TransactionDT', 'isFraud', 'card1', 'has_identity'}
        for name, schema in self.schemas.items():
            self.assertTrue(required <= schema, name)
            self.assertEqual(schema, self.schemas['train'])
            self.assertTrue(self.splits[name])
            self.assertTrue(all(r[2] in (0, 1) for r in self.splits[name]))

    def test_chronological_splits(self):
        for left, right in [('train', 'validation'), ('validation', 'test')]:
            self.assertLess(max(r[1] for r in self.splits[left]), min(r[1] for r in self.splits[right]))

    def test_transaction_ids(self):
        ids = [r[0] for rows in self.splits.values() for r in rows]
        self.assertEqual(len(ids), len(set(ids)))

    def test_frozen_model_matches_selection(self):
        recipes = json.loads((RESULTS / 'streaming/frozen_model.json').read_text())['models']
        validation = read_csv(RESULTS / 'models/validation_runs.csv')
        self.assertCountEqual([r['model'] for r in recipes], MODELS)
        for recipe in recipes:
            numeric, categorical = feature_columns(recipe['feature_set'])
            self.assertEqual(recipe['numeric_features'], numeric)
            self.assertEqual(recipe['categorical_features'], categorical)
            self.assertEqual(recipe['binary_feature'], 'has_identity')
            best = max((r for r in validation if r['model'] == recipe['model']), key=lambda r: float(r['validation_average_precision']))
            self.assertEqual(recipe['feature_set'], best['feature_set'])
            self.assertEqual(recipe['model_inputs'], int(best['num_features']))
            self.assertEqual(recipe['class_weighting'], best['class_weighting'])
            params = {k: float(v) if k == 'regParam' else int(v)
                      for k, v in (part.split('=') for part in best['params'].split(';'))}
            self.assertEqual(recipe['params'], params)
            self.assertAlmostEqual(recipe['recorded_validation_average_precision'], float(best['validation_average_precision']), places=5)
            self.assertTrue(0 <= recipe['threshold'] <= 1)

    def test_stream_handoff(self):
        summaries = {r['model']: r for r in read_csv(RESULTS / 'streaming/stream_models.csv')}
        expected = sorted(self.splits['test'], key=lambda r: (r[1], r[0]))
        for model in MODELS:
            with self.subTest(model=model):
                path = RESULTS / 'streaming' / f'stream_{model}.csv'
                self.assertTrue(
                    path.exists(),
                    f'Missing generated stream: {path.name}'
                )
                rows = read_csv(path)
                threshold = float(summaries[model]['validation_threshold'])
                actual = [(int(r['TransactionID']), int(r['TransactionDT']), int(r['isFraud'])) for r in rows]
                self.assertEqual(actual, expected)
                for r in rows:
                    score = float(r['score'])
                    self.assertTrue(0 <= score <= 1)
                    self.assertEqual(int(r['flagged']), int(score >= threshold))

    def test_saved_scoring_agreement(self):
        rows = read_csv(RESULTS / 'streaming/scoring_latency_check.csv')
        self.assertTrue(rows)
        self.assertEqual({r['model'] for r in rows}, set(MODELS))
        expected = [(model, 'micro_batch', 'spark', size)
                    for model in MODELS for size in (1, 10, 100, 1000, 10000)]
        expected += [(model, 'one_shot', 'csv', len(self.splits['test'])) for model in MODELS]
        expected += [(model, 'micro_batch', 'python', 10) for model in MODELS]
        actual = [(r['model'], r['mode'], r['ingest'], int(r['batch_size'])) for r in rows]
        self.assertCountEqual(actual, expected)
        for r in rows:
            self.assertGreater(int(r['compared_transactions']), 0)
            self.assertAlmostEqual(float(r['flag_agreement']), 1.0)
            self.assertLessEqual(float(r['max_abs_score_difference']), 1e-6)

    def test_scalability_run_completeness(self):
        rows = read_csv(RESULTS / 'scalability/scalability_runs.csv')
        settings = {'data_size': ('scale', [0.25, 0.5, 1., 2., 4.]), 'cores': ('cores', [1, 2, 4, 6, 8]), 'partitions': ('partitions', [2, 4, 8, 16, 32, 64, 128]), 'features': ('feature_set', ['small', 'medium', 'large'])}
        expected = [(exp, model, repeat, value) for exp, (_, values) in settings.items() for model in MODELS for repeat in (1, 2) for value in values]
        actual = []
        for r in rows:
            field, _ = settings[r['experiment']]
            value = r[field] if field == 'feature_set' else float(r[field])
            actual.append((r['experiment'], r['model'], int(r['repeat']), value))
        self.assertCountEqual(actual, expected)

    def test_scalability_throughput(self):
        rows = read_csv(RESULTS / 'scalability/scalability_runs.csv')
        self.assertTrue(rows)
        for r in rows:
            for stage in ('train', 'score'):
                count = int(r['train_rows' if stage == 'train' else 'test_rows'])
                seconds = float(r[f'{stage}_seconds'])
                throughput = float(r[f'{stage}_throughput_rows_per_s'])
                self.assertGreater(seconds, 0)
                self.assertGreater(count, 0)
                # Saved runtimes are rounded independently of throughput.
                self.assertTrue(math.isclose(throughput, count / seconds, rel_tol=0.01), r)
            self.assertGreater(float(r['peak_jvm_rss_mb']), 0)

    def test_feature_counts(self):
        for name, count in {"small": 12, "medium": 40, "large": 209}.items():
            numeric, categorical = feature_columns(name)
            self.assertEqual(len(numeric) + len(categorical) + 1, count)

    def test_training_only_feature_selection(self):
        audit = read_csv(RESULTS / "data_audit/training_column_audit.csv")
        self.assertTrue(all(int(r["total_rows"]) == len(self.splits["train"]) for r in audit))
        missing = {r["column"]: float(r["missing_percent"]) for r in audit}
        for name in ("medium", "large"):
            numeric, categorical = feature_columns(name)
            for column in numeric + categorical:
                if column != "DeviceType":
                    limit = 50 if column.startswith("V") and column[1:].isdigit() else 60
                    self.assertLessEqual(missing[column], limit)
            expected_v = {c for c, pct in missing.items()
                          if c.startswith("V") and c[1:].isdigit() and pct <= 50}
            actual_v = {c for c in numeric if c.startswith("V") and c[1:].isdigit()}
            self.assertEqual(actual_v, expected_v if name == "large" else set())

    def test_feature_safety(self):
        for name in ("small", "medium", "large"):
            numeric, categorical = feature_columns(name)
            features = numeric + categorical
            self.assertFalse({"TransactionID", "TransactionDT", "isFraud"}.intersection(features))
            self.assertEqual(len(features), len(set(features)))
            self.assertIn("DeviceType", categorical)
        with self.assertRaises(ValueError):
            feature_columns("invalid")


if __name__ == "__main__":
    unittest.main()
