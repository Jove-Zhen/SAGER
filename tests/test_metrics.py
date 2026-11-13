from math import log2
import unittest

from sager.evaluation.metrics import RankingMetrics


class RankingMetricTests(unittest.TestCase):
    def setUp(self):
        metrics = RankingMetrics()
        self.compute = metrics.compute

    def assert_all_zero(self, metrics):
        self.assertEqual(set(metrics), {f"{name}@{k}" for name in ("Hit", "NDCG") for k in (1, 3, 5, 10)})
        for value in metrics.values():
            self.assertEqual(value, 0.0)

    def test_empty_ranking_is_a_miss_at_every_cutoff(self):
        self.assert_all_zero(self.compute([[]], [7]))

    def test_missing_target_is_a_miss_in_short_and_full_rankings(self):
        self.assert_all_zero(self.compute([[1], [1, 2], list(range(10))], [99, 99, 99]))

    def test_mixed_hits_and_missing_targets_keep_every_user_in_denominator(self):
        metrics = self.compute([[], [9], [1, 2, 9], [1, 2]], [9, 9, 9, 9])
        self.assertEqual(metrics["Hit@1"], 0.25)
        self.assertEqual(metrics["NDCG@1"], 0.25)
        for k in (3, 5, 10):
            self.assertEqual(metrics[f"Hit@{k}"], 0.5)
            self.assertAlmostEqual(metrics[f"NDCG@{k}"], 0.375)

    def test_valid_rankings_keep_cutoff_boundaries_and_discount(self):
        rankings = [list(range(10)) for _ in range(4)]
        metrics = self.compute(rankings, [0, 2, 4, 9])
        expected_hits = {1: 0.25, 3: 0.5, 5: 0.75, 10: 1.0}
        expected_ndcg = {
            1: 1 / 4,
            3: (1 + 1 / log2(4)) / 4,
            5: (1 + 1 / log2(4) + 1 / log2(6)) / 4,
            10: (1 + 1 / log2(4) + 1 / log2(6) + 1 / log2(11)) / 4,
        }
        for k in (1, 3, 5, 10):
            self.assertEqual(metrics[f"Hit@{k}"], expected_hits[k])
            self.assertAlmostEqual(metrics[f"NDCG@{k}"], expected_ndcg[k])

    def test_no_users_produces_no_metrics(self):
        self.assertEqual(self.compute([], []), {})

    def test_different_numbers_of_rankings_and_targets_fail(self):
        with self.assertRaises(ValueError):
            self.compute([[1]], [])


if __name__ == "__main__":
    unittest.main()
