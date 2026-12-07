"""Check that model features depend only on the training audit."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.models import evaluate_models as ev


class FeatureSelectionTest(unittest.TestCase):
    def test_training_audit_controls_eligibility(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "training_column_audit.csv"
            path.write_text("column,missing_percent\nC1,0\nV20,20\nV21,80\n", encoding="utf-8")
            with patch.object(ev, "TRAINING_AUDIT", path):
                numeric, categorical = ev.feature_columns("large")
        self.assertEqual(numeric, ["C1", "V20"])
        self.assertEqual(categorical, ["DeviceType"])

    def test_full_dataset_audit_is_not_read(self):
        open_path = Path.open
        def checked_open(path, *args, **kwargs):
            if path.name == "column_audit.csv":
                raise AssertionError("Feature selection read a non-training audit.")
            return open_path(path, *args, **kwargs)
        with patch.object(Path, "open", checked_open):
            for name in ("small", "medium", "large"):
                self.assertTrue(ev.feature_columns(name)[0])

    def test_identifier_and_label_exclusion(self):
        for name in ("small", "medium", "large"):
            numeric, categorical = ev.feature_columns(name)
            features = numeric + categorical
            self.assertFalse({"TransactionID", "TransactionDT", "isFraud"}.intersection(features))
            self.assertEqual(len(features), len(set(features)))


if __name__ == "__main__":
    unittest.main()
