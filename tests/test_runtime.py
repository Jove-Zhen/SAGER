"""Offline regression checks for workspace freshness and process isolation."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
from types import ModuleType
import unittest
from unittest.mock import patch

from sager.config import DEFAULTS
from sager.runtime.environment import runtime_environment
from sager.pipeline import prepare_inputs
from sager.runtime.workspace import RunWorkspace


class WorkspaceTests(unittest.TestCase):
    def test_existing_run_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = RunWorkspace.create(tmp, "instructrec-yelp", "same-run")
            marker = workspace.user_skills / "prior-state.md"
            marker.write_text("saved personal state", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                RunWorkspace.create(tmp, "instructrec-yelp", "same-run")
            self.assertEqual(marker.read_text(), "saved personal state")

    def test_automatic_runs_have_distinct_empty_personal_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = RunWorkspace.create(tmp, "instructrec-yelp")
            second = RunWorkspace.create(tmp, "instructrec-yelp")
            self.assertNotEqual(first.root, second.root)
            self.assertFalse(list(first.user_skills.iterdir()))
            self.assertFalse(list(second.user_skills.iterdir()))
            self.assertFalse((first.skills / "_meta").exists())
            self.assertTrue((first.skills / "user_strategy_cot_incremental.md").is_file())

    def test_traversal_cannot_escape_output_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            for run_id in ("../prior", "nested/prior", "/tmp/prior", "..", "."):
                with self.subTest(run_id=run_id), self.assertRaises(ValueError):
                    RunWorkspace.create(tmp, "instructrec-yelp", run_id)


class RuntimeEnvironmentTests(unittest.TestCase):
    def test_nested_feature_scopes_restore_parent_and_external_environment(self):
        before = {k: v for k, v in os.environ.items() if k.startswith(("SAGER_", "SAGER_"))}
        with patch.dict(os.environ, {"SAGER_SKILL_EVOLVE": "1", "SAGER_OLD": "1",
                                     "SAGER_TEST_UNRELATED": "keep"}):
            outer_saved = {k: v for k, v in os.environ.items() if k.startswith(("SAGER_", "SAGER_"))}
            with runtime_environment({"listwise": True}, "/tmp/outer-traces"):
                self.assertFalse("SAGER_SKILL_EVOLVE" in os.environ, "Unexpected inherited feature flag")
                self.assertFalse("SAGER_OLD" in os.environ, "Unexpected inherited feature flag")
                with self.assertRaisesRegex(RuntimeError, "synthetic"):
                    with runtime_environment({"listwise": False}, "/tmp/inner-traces",
                                             debug_dir="/tmp/inner-debug", debug_users=2,
                                             fixed_candidates="/tmp/inner-candidates.json"):
                        self.assertEqual(os.environ["SAGER_LISTWISE"], "0")
                        self.assertEqual(os.environ["SAGER_FIXED_CANDIDATES"], "/tmp/inner-candidates.json")
                        raise RuntimeError("synthetic cleanup")
                self.assertEqual(os.environ["SAGER_LISTWISE"], "1")
                self.assertEqual(os.environ["SAGER_TRACE_DIR"], "/tmp/outer-traces")
                self.assertFalse("SAGER_DEBUG_DIR" in os.environ, "Unexpected inherited feature flag")
                self.assertFalse("SAGER_FIXED_CANDIDATES" in os.environ, "Unexpected inherited feature flag")
            self.assertEqual(
                {k: v for (k, v) in os.environ.items() if k.startswith(('SAGER_', 'SAGER_'))},
                outer_saved,
            )
            self.assertEqual(os.environ["SAGER_TEST_UNRELATED"], "keep")
        self.assertEqual({k: v for k, v in os.environ.items() if k.startswith(("SAGER_", "SAGER_"))}, before)


    def test_concurrent_experiments_cannot_overwrite_run_environment(self):
        errors = []

        def second_run():
            try:
                with runtime_environment({"listwise": False}, "/tmp/other-run"):
                    self.fail("Concurrent environment mutation was accepted")
            except RuntimeError as exc:
                errors.append(str(exc))

        with runtime_environment({"listwise": True}, "/tmp/active-run"):
            worker = threading.Thread(target=second_run)
            worker.start()
            worker.join(timeout=5)
            self.assertFalse(worker.is_alive())
            self.assertEqual(os.environ["SAGER_TRACE_DIR"], "/tmp/active-run")
            self.assertEqual(os.environ["SAGER_LISTWISE"], "1")
        self.assertEqual(errors, ["Concurrent experiments require separate processes"])


def write_processed_fixture(root):
    data = Path(root) / "data"
    data.mkdir()
    name = "instructrec-yelp"
    lines = ["user_id\titem_id\ttimestamp"]
    for uid in range(4):
        lines.extend(f"{uid}\t{uid * 3 + offset}\t{offset + 1}" for offset in range(3))
    (data / f"{name}.inter").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (data / f"{name}.meta").write_text(
        "item_id\ttitle\tdescription\n" + "".join(
            f"{iid}\tSynthetic item {iid}\tcategories: Test | stars: 4.0\n" for iid in range(12)),
        encoding="utf-8")
    (data / f"{name}.instruction").write_text(
        "user_id\tinstruction\n" + "".join(f"{uid}\tA synthetic known request\n" for uid in range(4)),
        encoding="utf-8")
    config = deepcopy(DEFAULTS)
    config["dataset"]["data_dir"] = str(data)
    config["eval"]["n_eval_users"] = 2
    ordered = Path(root) / "cohort.json"
    ordered.write_text(json.dumps([3, 1]), encoding="utf-8")
    config["eval"]["eval_user_list"] = str(ordered)
    return config


class OfflinePreflightTests(unittest.TestCase):
    def test_prepare_pins_cohort_without_constructing_client_or_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_processed_fixture(tmp)
            with patch("sager.pipeline.create_client", side_effect=AssertionError("No client in preflight")) as factory, \
                    patch.object(socket.socket, "connect", side_effect=AssertionError("No network in preflight")), \
                    patch.object(socket, "create_connection", side_effect=AssertionError("No network in preflight")), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                dataset, workspace = prepare_inputs(config, Path(tmp) / "runs", "preflight")
            factory.assert_not_called()
            selected = json.loads((workspace.root / "inputs/eval_users.json").read_text())
            self.assertEqual(selected, [3, 1])
            self.assertEqual(config["eval"]["eval_user_list"], str(workspace.root / "inputs/eval_users.json"))
            self.assertEqual(config["eval"]["n_eval_users"], 2)
            self.assertEqual(json.loads((workspace.root / "status.json").read_text())["api_calls"], 0)
            self.assertFalse(list(workspace.user_skills.iterdir()))
            self.assertIsNone(dataset.reviews)

    def test_bad_explicit_cohort_fails_before_allocating_a_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = write_processed_fixture(tmp)
            Path(config["eval"]["eval_user_list"]).write_text("[3, 3]", encoding="utf-8")
            output = Path(tmp) / "runs"
            with patch("sager.pipeline.create_client", side_effect=AssertionError("No client")) as factory, \
                    self.assertRaisesRegex(ValueError, "duplicate"):
                prepare_inputs(config, output, "bad-cohort")
            factory.assert_not_called()
            self.assertFalse(output.exists())


@contextmanager
def stub_execute_imports():
    """Keep freshness regressions independent from inherited optional backbones."""
    fake = {}
    for name, attribute in (("sager.recommendation.engine", "RecommendationEngine"),
                            ("sager.skills.library", "SkillLibrary"),
                            ("sager.evaluation.runner", "EvaluationRunner"),
                            ("sager.memory.domain_rules", "get_domain_scorer")):
        module = ModuleType(name)
        setattr(module, attribute, lambda *args, **kwargs: None)
        fake[name] = module
    with patch.dict(sys.modules, fake):
        yield


class ExecuteFreshnessTests(unittest.TestCase):
    def test_personal_state_is_rejected_before_client_construction(self):
        from sager.pipeline import execute
        with tempfile.TemporaryDirectory() as tmp:
            workspace = RunWorkspace.create(tmp, "instructrec-yelp", "stale-state")
            workspace.status("prepared", n_users=1, api_calls=0)
            marker = workspace.user_skills / "recommendation_strategy_user_0.md"
            marker.write_text("prior test feedback", encoding="utf-8")
            config = deepcopy(DEFAULTS)
            config["eval"]["n_eval_users"] = 1
            with stub_execute_imports(), \
                    patch("sager.pipeline.create_client", side_effect=AssertionError("Client constructed before freshness check")) as factory, \
                    self.assertRaisesRegex(ValueError, "(?i)empty|fresh|existing|reuse|state"):
                execute(config, object(), workspace)
            factory.assert_not_called()
            self.assertEqual(marker.read_text(), "prior test feedback")

    def test_completed_workspace_is_rejected_without_truncating_its_log(self):
        from sager.pipeline import execute
        with tempfile.TemporaryDirectory() as tmp:
            workspace = RunWorkspace.create(tmp, "instructrec-yelp", "already-complete")
            workspace.status("complete", metrics={"Hit@1": 0.5})
            log = workspace.root / "run.log"
            log.write_text("previous successful run", encoding="utf-8")
            config = deepcopy(DEFAULTS)
            config["eval"]["n_eval_users"] = 1
            with stub_execute_imports(), \
                    patch("sager.pipeline.create_client", side_effect=AssertionError("Client constructed for completed run")) as factory, \
                    self.assertRaisesRegex(ValueError, "(?i)complete|prepared|fresh|existing|reuse|state"):
                execute(config, object(), workspace)
            factory.assert_not_called()
            self.assertEqual(log.read_text(), "previous successful run")


class PreparedIntegrityTests(unittest.TestCase):
    def prepare(self, root, *, fixed=False):
        config = write_processed_fixture(root)
        if fixed:
            path = Path(root) / "shared-candidates.json"
            rows = {}
            for uid in range(4):
                target, history = uid * 3 + 2, uid * 3
                pool = [iid for iid in range(12) if iid not in {target, history}]
                rows[str(uid)] = [target] + pool[:9]
            path.write_text(json.dumps(rows), encoding="utf-8")
            config["eval"]["fixed_candidates"] = str(path)
        dataset, workspace = prepare_inputs(config, Path(root) / "runs")
        return config, dataset, workspace

    def assert_rejected_before_client(self, config, dataset, workspace, pattern):
        from sager.pipeline import execute
        with patch("sager.pipeline.create_client", side_effect=AssertionError("No client after input drift")) as factory, \
                patch.object(socket.socket, "connect", side_effect=AssertionError("No network")), \
                self.assertRaisesRegex(ValueError, pattern):
            execute(config, dataset, workspace)
        factory.assert_not_called()
        self.assertFalse((workspace.root / ".started").exists())
        self.assertFalse((workspace.root / "metrics.json").exists())

    def test_pinned_cohort_cannot_change_after_prepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, dataset, workspace = self.prepare(tmp)
            Path(config["eval"]["eval_user_list"]).write_text("[1, 3]", encoding="utf-8")
            self.assert_rejected_before_client(config, dataset, workspace, "Prepared file changed")

    def test_config_cannot_change_after_prepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, dataset, workspace = self.prepare(tmp)
            config["eval"]["candidate_size"] = 3
            self.assert_rejected_before_client(config, dataset, workspace, "configuration changed")

    def test_loaded_history_labels_and_prompt_inputs_cannot_change_after_prepare(self):
        mutations = {
            "train target": lambda data: data.train_data[3].append(data.test_data[3]),
            "validation target": lambda data: data.valid_data.update({3: 0}),
            "test target": lambda data: data.test_data.update({3: 0}),
            "sequence": lambda data: data.user_items[3].append(0),
            "instruction": lambda data: data.instructions[3].update(instruction="changed request"),
            "metadata": lambda data: data.item_metadata[0].update(title="changed title"),
            "reviews": lambda data: setattr(data, "reviews", {3: {9: "injected review"}}),
            "item count": lambda data: setattr(data, "n_items", data.n_items + 1),
            "schema": lambda data: data.df.rename(columns={"timestamp": "changed"}, inplace=True),
            "ID type": lambda data: data.train_data.update({"3": data.train_data.pop(3)}),
        }
        for name, mutate in mutations.items():
            with self.subTest(field=name), tempfile.TemporaryDirectory() as tmp:
                config, dataset, workspace = self.prepare(tmp)
                mutate(dataset)
                self.assert_rejected_before_client(config, dataset, workspace, "dataset changed")

    def test_source_files_and_original_list_cannot_change_after_prepare(self):
        for source in ("instruction", "original cohort"):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as tmp:
                config, dataset, workspace = self.prepare(tmp)
                if source == "instruction":
                    path = Path(config["dataset"]["data_dir"]) / "instructrec-yelp.instruction"
                    path.write_text(path.read_text() + "\n", encoding="utf-8")
                else:
                    (Path(tmp) / "cohort.json").write_text("[1, 3]", encoding="utf-8")
                self.assert_rejected_before_client(config, dataset, workspace, "Source input changed")

    def test_copied_fixed_candidates_cannot_change_after_prepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, dataset, workspace = self.prepare(tmp, fixed=True)
            path = Path(config["eval"]["fixed_candidates"])
            rows = json.loads(path.read_text())
            rows["3"].reverse()
            path.write_text(json.dumps(rows), encoding="utf-8")
            self.assert_rejected_before_client(config, dataset, workspace, "Prepared file changed")

    def test_saved_configuration_and_manifest_cannot_be_rewritten(self):
        for name in ("config.resolved.json", "manifest.json"):
            with self.subTest(file=name), tempfile.TemporaryDirectory() as tmp:
                config, dataset, workspace = self.prepare(tmp)
                path = workspace.root / name
                record = json.loads(path.read_text())
                record["unrecorded_change"] = True
                path.write_text(json.dumps(record), encoding="utf-8")
                self.assert_rejected_before_client(config, dataset, workspace, "Prepared file changed")

    def test_record_cannot_silently_reseal_a_prepared_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, dataset, workspace = self.prepare(tmp)
            paths = [workspace.root / name for name in (
                "config.resolved.json", "manifest.json", "integrity.json", "inputs/eval_users.json")]
            before = {path: path.read_bytes() for path in paths}
            config["eval"]["candidate_size"] = 3
            with self.assertRaises(FileExistsError):
                workspace.record(config, [], [1, 3], dataset=dataset)
            self.assertEqual({path: path.read_bytes() for path in paths}, before)


if __name__ == "__main__":
    unittest.main()
