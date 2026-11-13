import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sager.config import ConfigurationError, load_config
from sager.runtime.environment import runtime_environment


class ConfigurationTests(unittest.TestCase):
    def write_config(self, root, body):
        path = Path(root) / "run.yaml"
        path.write_text("dataset:\n  data_dir: data\n" + body)
        return path

    def test_paths_follow_config_and_defaults_match_executed_reference(self):
        with tempfile.TemporaryDirectory() as root:
            config = load_config(self.write_config(root, ""))
            self.assertEqual(config["dataset"]["data_dir"], str((Path(root) / "data").resolve()))
            self.assertTrue(config["features"]["listwise"])
            self.assertEqual(config["warmup"]["rounds"], 2)
            self.assertEqual(config["profile"]["max_tokens"], 50)
            self.assertFalse(config["features"]["sync_during_eval"])
            self.assertEqual(config["pruner"]["domain"], "books")

    def test_reject_dangerous_or_ambiguous_config(self):
        cases = ["llm:\n  api_key: should-never-be-in-yaml\n",
                 "evolution:\n  enabled: true\n",
                 "eval:\n  n_eval_users: 0\n",
                 "profile:\n  max_tokens: 0\n",
                 "profile:\n  max_bytes: 120\n",
                 "features:\n  unknown: true\n",
                 "features:\n  listwise: 'false'\n"]
        with tempfile.TemporaryDirectory() as root:
            for body in cases:
                with self.subTest(body=body), self.assertRaises(ConfigurationError):
                    load_config(self.write_config(root, body))

    def test_environment_does_not_reuse_old_flags_and_is_restored(self):
        with patch.dict(os.environ, {"SAGER_SKILL_EVOLVE": "1", "SAGER_STALE": "1"}):
            with self.assertRaises(RuntimeError):
                with runtime_environment({"listwise": True}, "/tmp/synthetic-traces"):
                    self.assertFalse("SAGER_SKILL_EVOLVE" in os.environ, "Unexpected inherited feature flag")
                    self.assertFalse("SAGER_STALE" in os.environ, "Unexpected inherited feature flag")
                    self.assertEqual(os.environ["SAGER_LISTWISE"], "1")
                    raise RuntimeError("test cleanup")
            self.assertEqual(os.environ["SAGER_SKILL_EVOLVE"], "1")
            self.assertEqual(os.environ["SAGER_STALE"], "1")


if __name__ == "__main__":
    unittest.main()
