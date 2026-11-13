"""Offline native-RNG fixtures and fixed-file provenance checks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from sager.evaluation import candidates as module
from sager.evaluation.candidates import (
    CandidateSampler,
    ensure_candidate_capacity,
    validate_candidate_file,
    validate_candidate_set,
)


class Dataset:
    n_items = 40
    test_data = {0: 12, 1: 24, 2: 31}
    valid_data = {0: 9, 1: 10, 2: 11}
    train_data = {0: [1, 4, 6], 1: [0, 8], 2: [3, 4, 5]}

    def get_user_train_items(self, uid):
        return self.train_data[uid]


class CandidateChecks(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dataset = Dataset()
        self.sampler = CandidateSampler(self.dataset)
        self.run_dir = Path(self.temp.name) / "run"
        self.sampler.configure({}, output_dir=self.run_dir)
        self.samples = [{"user_id": uid, "ground_truth": target}
                        for uid, target in self.dataset.test_data.items()]
        # Reference outputs for three consecutive draws from one seeded RNG.
        self.native = [
            [29, 5, 12, 28, 3, 32, 7, 8, 25, 0],
            [10, 32, 33, 24, 5, 15, 3, 31, 19, 17],
            [24, 27, 6, 28, 20, 38, 22, 18, 31, 7],
        ]

    def write(self, values):
        path = Path(self.temp.name) / "shared.json"
        path.write_text(json.dumps(values), encoding="utf-8")
        return path

    def fixed_rows(self):
        return {str(uid): self.native[uid] for uid in range(3)}

    def test_native_rng_preserves_sequence_across_users(self):
        with patch.object(module._thread_local, "rng", np.random.RandomState(12345), create=True):
            actual = [self.sampler.build(s["user_id"], s["ground_truth"], 10)
                      for s in self.samples]
        self.assertEqual(actual, self.native)

    def test_warmup_sampling_does_not_depend_on_final_test_identity(self):
        with patch.object(module._thread_local, "rng", np.random.RandomState(12345), create=True):
            first = self.sampler.build(0, 9, 10)
        with patch.object(self.dataset, "test_data", {0: 13, 1: 24, 2: 31}):
            with patch.object(module._thread_local, "rng", np.random.RandomState(12345), create=True):
                changed = self.sampler.build(0, 9, 10)
        self.assertEqual(first, changed)

    def test_insufficient_pool_fails_before_model_work(self):
        with self.assertRaisesRegex(ValueError, "Not enough"):
            ensure_candidate_capacity(self.dataset, [0], 40)

    def test_bad_candidate_lists_are_rejected(self):
        for values in [[12] * 10, [12, 1, 3, 5, 7, 8, 9, 10, 11, 13],
                       [12, 40, 3, 5, 7, 8, 9, 10, 11, 13],
                       [2, 3, 5, 7, 8, 9, 10, 11, 13, 14],
                       [12, True, 3, 5, 7, 8, 9, 10, 11, 13]]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_candidate_set(self.dataset, 0, 12, values, 10)

    def test_explicit_full_file_can_serve_a_subset_without_mutation(self):
        path = self.write(self.fixed_rows())
        original = path.read_bytes()
        self.sampler.configure({"eval": {"fixed_candidates": str(path)}}, output_dir=self.run_dir)
        result = self.sampler.fixed(self.samples[:1], 10, 42)
        self.assertEqual(result[0]["candidates"], self.native[0])
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(self.run_dir.exists())

    def test_explicit_partial_file_is_not_silently_filled(self):
        path = self.write({"0": self.native[0]})
        original = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_candidate_file(self.dataset, path, [0, 1], 10)
        self.assertEqual(path.read_bytes(), original)

    def test_all_rows_are_validated_even_outside_selected_subset(self):
        values = self.fixed_rows()
        values["1"] = [24] * 10
        with self.assertRaises(ValueError):
            validate_candidate_file(self.dataset, self.write(values), [0], 10)

    def test_stale_target_file_is_rejected(self):
        path = self.write(self.fixed_rows())
        with patch.object(self.dataset, "test_data", {0: 13, 1: 24, 2: 31}):
            with self.assertRaisesRegex(ValueError, "current target"):
                validate_candidate_file(self.dataset, path, [0], 10)

    def test_default_cache_does_not_search_dataset_directory(self):
        data = Path(self.temp.name) / "old_data"
        data.mkdir()
        (data / "fixed_candidates_10_42.json").write_text('{"0": [999]}')
        self.dataset.data_path = data / "yelp.inter"
        with patch.dict("os.environ", {"SAGER_FIXED_CANDIDATES": ""}):
            result = self.sampler.fixed(self.samples, 10, 42)
            repeated = self.sampler.fixed(self.samples, 10, 42)
        self.assertEqual(result, repeated)
        self.assertTrue((self.run_dir / "fixed_candidates.json").is_file())
        self.assertEqual((data / "fixed_candidates_10_42.json").read_text(), '{"0": [999]}')

    def test_preexisting_run_cache_requires_explicit_input(self):
        self.run_dir.mkdir()
        (self.run_dir / "fixed_candidates.json").write_text(json.dumps(self.fixed_rows()))
        with patch.dict("os.environ", {"SAGER_FIXED_CANDIDATES": ""}):
            with self.assertRaises(FileExistsError):
                self.sampler.fixed(self.samples, 10, 42)


if __name__ == "__main__":
    unittest.main()
