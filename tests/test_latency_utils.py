import math
import unittest

from src.streaming.latency_utils import (
    effective_warmup,
    latency_summary,
    nan_to_none,
    parse_params,
    plan_batches,
    score_agreement,
    select_best_config,
)


def run(model, feature_set, weighting, params, ap):
    return {"model": model, "feature_set": feature_set, "class_weighting": weighting,
            "params": params, "num_features": str({"small": 30, "medium": 125, "large": 294}[feature_set]),
            "validation_average_precision": str(ap)}


class ParseParamsTest(unittest.TestCase):
    def test_types(self):
        self.assertEqual(parse_params("maxDepth=7;maxIter=50"), {"maxDepth": 7, "maxIter": 50})
        params = parse_params("regParam=0.001")
        self.assertIsInstance(params["regParam"], float)
        self.assertEqual(params["regParam"], 0.001)

    def test_empty(self):
        self.assertEqual(parse_params(""), {})
        self.assertEqual(parse_params(None), {})


class SelectBestConfigTest(unittest.TestCase):
    rows = [
        run("gbt", "small", "none", "maxDepth=5;maxIter=50", 0.40),
        run("gbt", "large", "none", "maxDepth=7;maxIter=50", 0.54),
        run("gbt", "large", "balanced", "maxDepth=5;maxIter=100", 0.52),
        run("logistic_regression", "large", "none", "regParam=0.001", 0.38),
    ]

    def test_picks_highest_validation_ap(self):
        best = select_best_config(self.rows, "gbt")
        self.assertEqual(best["feature_set"], "large")
        self.assertEqual(best["params"], {"maxDepth": 7, "maxIter": 50})
        self.assertFalse(best["weighted"])
        self.assertEqual(best["recorded_validation_average_precision"], 0.54)

    def test_ties_keep_first_row(self):
        rows = [run("gbt", "small", "none", "maxDepth=5;maxIter=50", 0.5),
                run("gbt", "large", "balanced", "maxDepth=7;maxIter=50", 0.5)]
        best = select_best_config(rows, "gbt")
        self.assertEqual(best["feature_set"], "small")

    def test_weighted_flag_and_missing_family(self):
        rows = [run("gbt", "large", "balanced", "maxDepth=5;maxIter=50", 0.5)]
        self.assertTrue(select_best_config(rows, "gbt")["weighted"])
        with self.assertRaises(ValueError):
            select_best_config(rows, "logistic_regression")


class PlanBatchesTest(unittest.TestCase):
    def test_covers_stream_once_in_order(self):
        bounds = plan_batches(10, 3)
        self.assertEqual(bounds, [(0, 3), (3, 6), (6, 9), (9, 10)])

    def test_max_batches(self):
        self.assertEqual(plan_batches(118_108, 1, max_batches=3), [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(len(plan_batches(118_108, 10_000)), 12)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            plan_batches(10, 0)
        with self.assertRaises(ValueError):
            plan_batches(10, 1, max_batches=0)


class LatencySummaryTest(unittest.TestCase):
    def test_warmup_capped_at_quarter(self):
        self.assertEqual(effective_warmup(200, 5), 5)
        self.assertEqual(effective_warmup(12, 5), 3)
        self.assertEqual(effective_warmup(1, 5), 0)

    def test_statistics_exclude_warmup(self):
        # 8 batches of 10 transactions; the first 2 (warm-up) are slow.
        seconds = [1.0, 1.0] + [0.1] * 6
        summary = latency_summary(seconds, [10] * 8, warmup=2)
        self.assertEqual(summary["warmup_batches"], 2)
        self.assertEqual(summary["measured_batches"], 6)
        self.assertEqual(summary["transactions_measured"], 60)
        self.assertAlmostEqual(summary["p50_ms"], 100.0)
        self.assertAlmostEqual(summary["max_ms"], 100.0)
        self.assertAlmostEqual(summary["throughput_tx_per_s"], 100.0)
        self.assertAlmostEqual(summary["mean_ms_per_transaction"], 10.0)
        self.assertAlmostEqual(summary["total_seconds"], 2.6)

    def test_short_last_batch_counts_its_real_size(self):
        summary = latency_summary([0.5, 0.5, 0.5, 0.5], [100, 100, 100, 50], warmup=0)
        self.assertEqual(summary["transactions_measured"], 350)
        self.assertAlmostEqual(summary["throughput_tx_per_s"], 175.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            latency_summary([0.1], [1, 2], warmup=0)
        with self.assertRaises(ValueError):
            latency_summary([], [], warmup=0)


class HelpersTest(unittest.TestCase):
    def test_nan_to_none(self):
        self.assertEqual(nan_to_none([1.0, math.nan, None, 2.5]), [1.0, None, None, 2.5])

    def test_score_agreement(self):
        reference = {1: 0.10, 2: 0.50, 3: 0.90}
        same = score_agreement(reference, dict(reference), threshold=0.5)
        self.assertEqual(same["compared_transactions"], 3)
        self.assertEqual(same["max_abs_score_difference"], 0.0)
        self.assertEqual(same["flag_agreement"], 1.0)

        shifted = score_agreement(reference, {1: 0.10, 2: 0.49}, threshold=0.5)
        self.assertEqual(shifted["compared_transactions"], 2)
        self.assertAlmostEqual(shifted["max_abs_score_difference"], 0.01)
        self.assertEqual(shifted["flag_agreement"], 0.5)

    def test_score_agreement_unknown_ids(self):
        with self.assertRaises(ValueError):
            score_agreement({1: 0.1}, {2: 0.2}, threshold=0.5)


if __name__ == "__main__":
    unittest.main()
