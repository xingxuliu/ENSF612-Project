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
            best = max((r for r in validation if r['model'] == recipe['model']), key=lambda r: float(r['validation_average_precision']))
            self.assertEqual(recipe['feature_set'], best['feature_set'])
            self.assertEqual(recipe['model_inputs'], int(best['num_features']))
            self.assertEqual(recipe['class_weighting'], best['class_weighting'])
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

    def test_feature_policy_counts(self):
        expected = {
            "original": {"small": 12, "medium": 45, "large": 225},
            "training_only": {"small": 12, "medium": 40, "large": 209},
        }

        for policy, feature_sets in expected.items():
            for feature_set, count in feature_sets.items():
                with self.subTest(policy=policy, feature_set=feature_set):
                    numeric, categorical = feature_columns(feature_set, policy)
                    self.assertEqual(len(numeric) + len(categorical) + 1, count)

        for feature_set in ("small", "medium", "large"):
            self.assertEqual(
                feature_columns(feature_set),
                feature_columns(feature_set, "original"),
            )
    def test_training_only_feature_selection(self):
        removed_medium = {"dist1", "M5", "M7", "M8", "M9"}
        removed_large = removed_medium | {f"V{i}" for i in range(1, 12)}

        for feature_set, removed in (
            ("small", set()),
            ("medium", removed_medium),
            ("large", removed_large),
        ):
            with self.subTest(feature_set=feature_set):
                original_n, original_c = feature_columns(feature_set, "original")
                corrected_n, corrected_c = feature_columns(feature_set, "training_only")

                self.assertEqual(
                    corrected_n,
                    [c for c in original_n if c not in removed],
                )
                self.assertEqual(
                    corrected_c,
                    [c for c in original_c if c not in removed],
                )
    def test_feature_policy_safety(self):
        excluded = {"TransactionID", "TransactionDT", "isFraud"}

        for policy in ("original", "training_only"):
            for feature_set in ("small", "medium", "large"):
                with self.subTest(policy=policy, feature_set=feature_set):
                    numeric, categorical = feature_columns(feature_set, policy)
                    features = numeric + categorical

                    self.assertFalse(excluded.intersection(features))
                    self.assertEqual(len(features), len(set(features)))
                    self.assertIn("DeviceType", categorical)

        with self.assertRaises(ValueError):
            feature_columns("large", "invalid")
            
if __name__ == '__main__':
    unittest.main()
