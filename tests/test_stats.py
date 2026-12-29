import math
import unittest
from collections import Counter

from agent_compression_eval.stats import (
    bootstrap_mean_ci,
    exact_mcnemar_p,
    holm_adjust,
    js_divergence,
    mean,
    paired_binary_analysis,
    paired_permutation_p,
    wilson_ci,
)


class StatsTests(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1.0, 2.0, 3.0]), 2.0)
        self.assertTrue(math.isnan(mean([])))

    def test_wilson_interval(self):
        interval = wilson_ci(40, 49)
        self.assertEqual(len(interval), 2)
        self.assertLess(interval[0], 40 / 49)
        self.assertGreater(interval[1], 40 / 49)
        self.assertLess(interval[0], 0.7)
        self.assertGreater(interval[1], 0.9)

    def test_bootstrap_is_deterministic_and_ordered(self):
        values = [0.0, 1.0, 1.0, 0.0, 1.0]
        first = bootstrap_mean_ci(values, resamples=500)
        second = bootstrap_mean_ci(values, resamples=500)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])

    def test_permutation_all_positive(self):
        p = paired_permutation_p([1.0, 1.0, 1.0, 1.0, 1.0], resamples=5000)
        self.assertLess(p, 0.1)
        self.assertGreaterEqual(paired_permutation_p([0.0, 0.0]), 0.5)

    def test_exact_mcnemar(self):
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar_p(1, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar_p(2, 0), 0.5)
        self.assertAlmostEqual(exact_mcnemar_p(5, 0), 0.0625)

    def test_holm_adjustment(self):
        adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.2})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["b"], 0.08)
        self.assertAlmostEqual(adjusted["c"], 0.2)

    def test_js_divergence(self):
        self.assertEqual(js_divergence(Counter({"a": 3}), Counter({"a": 3})), 0.0)
        self.assertAlmostEqual(js_divergence(Counter({"a": 3}), Counter({"b": 3})), 1.0)
        self.assertGreater(
            js_divergence(Counter({"a": 2, "b": 1}), Counter({"a": 3})), 0.0
        )

    def test_paired_binary_analysis(self):
        ids = ["a", "b", "c", "d"]
        base = {"a": False, "b": True, "c": True, "d": False}
        cur = {"a": True, "b": False, "c": True, "d": False}
        result = paired_binary_analysis(ids, base, cur)
        self.assertEqual(result["baseline_successes"], 2)
        self.assertEqual(result["current_successes"], 2)
        self.assertEqual(result["improved_cases"], 1)
        self.assertEqual(result["worsened_cases"], 1)
        self.assertEqual(result["difference"], 0.0)
        self.assertEqual(result["mcnemar_exact_p"], 1.0)


if __name__ == "__main__":
    unittest.main()
