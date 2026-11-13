"""Offline cohort checks: explicit lists must survive every training phase."""

import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sager.evaluation.cohort import EvaluationCohort, select_eval_users


class Dataset:
    n_items = 40
    train_data = {uid: [1, 2] for uid in range(20)}
    valid_data = {uid: 3 for uid in range(20)}
    test_data = {uid: 4 for uid in range(20)}
    instructions = {uid: {"instruction": f"Request {uid}"} for uid in range(20)}

    def get_user_train_items(self, uid):
        return self.train_data[uid]


class CohortChecks(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "users.json"
        self.dataset = Dataset()

    def write(self, users):
        self.path.write_text(json.dumps(users), encoding="utf-8")
        return {"eval": {"eval_user_list": str(self.path)}}

    def test_fixed_prefix_is_not_shuffled(self):
        config = self.write([12, 2, 18, 5])
        self.assertEqual(select_eval_users(self.dataset, config, n_eval_users=3), [12, 2, 18])

    def test_user_ids_object_format(self):
        config = self.write({"user_ids": [12, 2, 18], "n_users": 3})
        self.assertEqual(select_eval_users(self.dataset, config), [12, 2, 18])

    def test_seeded_sample_order(self):
        self.assertEqual(select_eval_users(self.dataset, {}, n_eval_users=5, seed=42),
                         [3, 0, 8, 7, 16])

    def test_selection_does_not_change_global_rng(self):
        random.seed(123)
        state = random.getstate()
        select_eval_users(self.dataset, {}, n_eval_users=5)
        self.assertEqual(random.getstate(), state)

    def test_invalid_tail_is_not_hidden_by_prefix(self):
        for users in [[1, 2, 1], [1, 200], [1, True], [1, 2.5]]:
            with self.subTest(users=users), self.assertRaises(ValueError):
                select_eval_users(self.dataset, self.write(users), n_eval_users=1)

    def test_missing_explicit_file_never_falls_back(self):
        with self.assertRaises(FileNotFoundError):
            select_eval_users(self.dataset, {"eval": {"eval_user_list": str(self.path)}})

    def test_empty_malformed_and_overlarge_requests_fail(self):
        for users in [[], {}, {"users": [1, 2]}]:
            with self.subTest(users=users), self.assertRaises(ValueError):
                select_eval_users(self.dataset, self.write(users))
        with self.assertRaises(ValueError):
            select_eval_users(self.dataset, self.write([1, 2]), n_eval_users=3)
        with self.assertRaises(ValueError):
            select_eval_users(self.dataset, {}, n_eval_users=21)

    def test_count_zero_is_not_silently_full_population(self):
        with self.assertRaises(ValueError):
            select_eval_users(self.dataset, {}, n_eval_users=0)

    def test_max_interactions_limits_all_phases_once(self):
        cohort = EvaluationCohort(self.dataset, self.write([12, 2, 18, 5, 7]))
        cohort.prepare("test", 5, 42, max_interactions=3)
        self.path.write_text(json.dumps([0, 1]), encoding="utf-8")
        self.assertEqual(cohort.user_ids("test", 5, 42), [12, 2, 18])
        self.assertEqual([s["user_id"] for s in cohort.samples("test", None, 5)],
                         [12, 2, 18])
        with self.assertRaises(ValueError):
            cohort.user_ids("valid", 5, 42)

    def test_real_epoch_routes_one_cohort_and_saves_inside_run(self):
        from sager.evaluation.runner import EvaluationRunner

        trainer = EvaluationRunner(SimpleNamespace(), self.dataset)

        def warmup(users, *args):
            trainer.warmup_users = list(users)

        def evaluate(samples, *args):
            trainer.test_users = [s["user_id"] for s in samples]
            recommendations, targets = [], []
            for sample in samples:
                ranked = [sample["ground_truth"], 5, 6]
                trainer.traces.record(sample["user_id"], sample["ground_truth"], ranked, ranked, {})
                recommendations.append(ranked)
                targets.append(sample["ground_truth"])
            return trainer.metrics.compute(recommendations, targets)

        trainer.warmup.run = warmup
        trainer.executor.serial = evaluate
        trainer.config = self.write([12, 2, 18, 5])
        trainer.run_dir = Path(self.temp.name) / "run"
        with patch.dict(os.environ, {"SAGER_STAT_SKILL": "0", "SAGER_TRACE_DIR": ""}):
            trainer.run(n_eval_users=4, max_interactions=2, n_eval_candidates=3,
                                warmup_config={"enabled": True, "rounds": 1})
        self.assertEqual(trainer.warmup_users, [12, 2])
        self.assertEqual(trainer.test_users, [12, 2])
        saved = json.loads((trainer.run_dir / "eval_traces.json").read_text())
        self.assertEqual([c["user_id"] for c in saved["cases"]], [12, 2])
        self.assertEqual(saved["summary"]["n_total"], 2)

    def test_global_test_driven_evolution_is_refused(self):
        from sager.evaluation.runner import EvaluationRunner
        with self.assertRaisesRegex(ValueError, "unsupported"):
            EvaluationRunner(SimpleNamespace(), self.dataset, {"enabled": True})


if __name__ == "__main__":
    unittest.main()
