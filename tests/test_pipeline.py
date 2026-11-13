from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import math
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from sager.config import DEFAULTS
from sager.llm.audit import ObservedClient
from sager.recommendation.engine import RecommendationEngine
from sager.skills.personal import PersonalSkillStore
from sager.recommendation.ranking import CandidateRanker
from sager.pipeline import prepare_inputs, execute
from sager.skills.bootstrap import HistorySkillInitializer
from sager.smoke import OfflineClient, write_synthetic_dataset


class PipelineTests(unittest.TestCase):
    def prepare(self, directory, feedback="gt", workers=1, listwise=True, warmup=True):
        config = deepcopy(DEFAULTS)
        config["dataset"]["data_dir"] = str(write_synthetic_dataset(Path(directory) / "data"))
        config["train"].update(eval_feedback=feedback, parallel_workers=workers,
                               warmup_parallel_workers=workers)
        config["llm"]["model"] = "offline-test"
        config["features"]["listwise"] = listwise
        config["warmup"]["enabled"] = warmup
        data, workspace = prepare_inputs(config, Path(directory) / "runs")
        return config, data, workspace

    def check_full_pipeline(self, workers, feedback):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            config, data, workspace = self.prepare(tmp, feedback, workers)
            client = OfflineClient()
            with patch.object(socket.socket, "connect", side_effect=AssertionError("Offline test")):
                metrics = execute(config, data, workspace, client=client)
            result = json.loads((workspace.root / "eval_traces.json").read_text())
            cases = result["cases"]
            self.assertEqual([c["user_id"] for c in cases], list(data.test_data))
            self.assertEqual(len(list(workspace.user_skills.glob("*.md"))), 6)
            self.assertEqual(json.loads((workspace.root / "status.json").read_text())["state"], "complete")
            for cutoff in (1, 3, 5, 10):
                expected = sum(c["gt_rank"] < cutoff for c in cases) / 6
                self.assertAlmostEqual(metrics[f"Hit@{cutoff}"], expected)
                ndcg = sum(1 / math.log2(c["gt_rank"] + 2) for c in cases
                           if c["gt_rank"] < cutoff) / 6
                self.assertAlmostEqual(metrics[f"NDCG@{cutoff}"], ndcg)
            counts = Counter(key for call in client.calls for key in call["properties"])
            self.assertEqual(counts["facets"], (config["warmup"]["rounds"] + 1) * 6)
            self.assertEqual(counts["ranking"], (config["warmup"]["rounds"] + 1) * 6)
            # CoT belongs to warmup rounds; formal test must not add another.
            self.assertEqual(counts["incremental_update"], config["warmup"]["rounds"] * 6)
            self.assertEqual(counts["likes"], 6)
            profile_calls = [i for i, call in enumerate(client.calls)
                             if "likes" in call["properties"]]
            delta_calls = [i for i, call in enumerate(client.calls)
                           if "incremental_update" in call["properties"]]
            rank_calls = [i for i, call in enumerate(client.calls)
                          if "ranking" in call["properties"]]
            self.assertLess(max(delta_calls), min(profile_calls))
            self.assertLess(max(profile_calls), rank_calls[config["warmup"]["rounds"] * 6])
            expected_writes = config["warmup"]["rounds"] * 6 + (sum(c["gt_rank"] < 5 for c in cases) if feedback == "gt" else 0)
            self.assertEqual(counts["user_memory"], expected_writes)
            for call in client.calls:
                if "ranking" in call["properties"]:
                    self.assertNotIn("ground_truth", call["prompt"])
                    self.assertNotIn("TEST SECRET", call["prompt"])
            ranking = [call for call in client.calls if "ranking" in call["properties"]]
            self.assertTrue(all("Candidate Item Memories" in c["prompt"] for c in ranking))
            # Check candidate parsing, rather than inadvertently exercising only fallback ranking.
            first = client.generate_json([{"content": "  • Item 7 (A): text\n  • Item 2 (B): text"}],
                                         {"ranking": {"type": "array"}})
            self.assertEqual([v["item_id"] for v in first["ranking"]], [7, 2])

    def test_serial_online_feedback_and_recomputed_metrics(self):
        self.check_full_pipeline(1, "gt")

    def test_eight_workers_with_frozen_test_memory(self):
        self.check_full_pipeline(8, "none")

    def test_eight_workers_online_feedback(self):
        self.check_full_pipeline(8, "gt")

    def test_initial_stat_skill_is_invariant_to_final_target_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, data, _ = self.prepare(tmp)
            before = HistorySkillInitializer(data).initialize_user(0)
            data.test_data[0] = 19
            data.reviews = {0: {19: "TEST SECRET that must not become an initial preference"}}
            after = HistorySkillInitializer(data).initialize_user(0)
            self.assertEqual(before, after)

    def test_caught_llm_failures_do_not_publish_success_metrics(self):
        class BrokenClient(OfflineClient):
            def generate_json(self, messages, properties, **kwargs):
                if "ranking" in properties:
                    raise RuntimeError("SYNTHETIC_PRIVATE_REQUEST_DETAIL")
                return super().generate_json(messages, properties, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            config, data, workspace = self.prepare(tmp)
            with self.assertRaisesRegex(RuntimeError, "LLM calls failed"):
                execute(config, data, workspace, client=BrokenClient())
            self.assertFalse((workspace.root / "metrics.json").exists())
            self.assertNotIn("SYNTHETIC_PRIVATE_REQUEST_DETAIL", (workspace.root / "run.log").read_text())
            self.assertEqual(json.loads((workspace.root / "status.json").read_text())["state"], "failed")
            events = [json.loads(x) for x in (workspace.root / "llm_events.jsonl").read_text().splitlines()]
            self.assertTrue(any(e["status"] == "failed" for e in events))

    def test_empty_model_ranking_does_not_publish_success_metrics(self):
        class IncompleteClient(OfflineClient):
            def generate_json(self, messages, properties, **kwargs):
                if "ranking" in properties:
                    return {"ranking": []}
                return super().generate_json(messages, properties, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            config, data, workspace = self.prepare(tmp)
            with self.assertRaisesRegex(RuntimeError, "LLM calls failed"):
                execute(config, data, workspace, client=IncompleteClient())
            self.assertFalse((workspace.root / "metrics.json").exists())
            self.assertEqual(json.loads((workspace.root / "status.json").read_text())["state"], "failed")

    def test_empty_pointwise_scores_do_not_publish_perfect_metrics(self):
        class EmptyScoresClient(OfflineClient):
            def generate_json(self, messages, properties, **kwargs):
                if "scores" in properties:
                    return {"scores": []}
                return super().generate_json(messages, properties, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            config, data, workspace = self.prepare(tmp, listwise=False)
            with self.assertRaisesRegex(RuntimeError, "LLM calls failed"):
                execute(config, data, workspace, client=EmptyScoresClient())
            self.assertFalse((workspace.root / "metrics.json").exists())
            self.assertEqual(json.loads((workspace.root / "status.json").read_text())["state"], "failed")


    def check_callback_failure(self, warmup, workers):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            config, data, workspace = self.prepare(tmp, feedback="random", workers=workers,
                                                   warmup=warmup)
            original = RecommendationEngine.observe_feedback
            committed = {}

            def observe_with_failed_callback(agent, user_id, feedback, recent_facets, **kwargs):
                def fail_after_memory_commit(uid, interaction):
                    committed[uid] = agent.storage.get_user_memory(uid)
                    raise RuntimeError("Injected callback failure")
                kwargs["strategy_update_callback"] = fail_after_memory_commit
                return original(agent, user_id, feedback, recent_facets, **kwargs)

            with patch.object(RecommendationEngine, "observe_feedback", observe_with_failed_callback):
                with self.assertRaisesRegex(RuntimeError, "Injected callback failure"):
                    execute(config, data, workspace, client=OfflineClient())
            self.assertTrue(committed)
            self.assertTrue(all(committed.values()))
            self.assertFalse((workspace.root / "metrics.json").exists())
            self.assertEqual(json.loads((workspace.root / "status.json").read_text())["state"], "failed")
            records = [json.loads(line) for path in workspace.traces.glob("user_*.jsonl")
                       for line in path.read_text().splitlines()]
            stage = "warmup_error" if warmup else "evaluation_error"
            errors = [record for record in records if record.get("stage") == stage]
            self.assertTrue(errors)
            for error in errors:
                self.assertEqual(error["error_type"], "RuntimeError")
                self.assertTrue(error["user_memory_after_failure"])
                ranking = error.get("ranked_items") if warmup else error["prediction"]["ranked_items"]
                self.assertTrue(ranking)

    def test_serial_feedback_callback_failure_aborts_after_memory_commit(self):
        self.check_callback_failure(warmup=False, workers=1)

    def test_serial_warmup_callback_failure_aborts_after_memory_commit(self):
        self.check_callback_failure(warmup=True, workers=1)

    def test_parallel_warmup_callback_failure_aborts_after_memory_commit(self):
        self.check_callback_failure(warmup=True, workers=2)

    def test_personal_skill_write_failures_during_warmup_are_not_swallowed(self):
        for failure in ("exception", "false-return"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp, \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                config, data, workspace = self.prepare(tmp)
                refining = [False]
                original = PersonalSkillStore.save

                class RefinementClient(OfflineClient):
                    def generate_json(self, messages, properties, **kwargs):
                        response = super().generate_json(messages, properties, **kwargs)
                        if "incremental_update" in properties:
                            refining[0] = True
                        return response

                def fail_refined_skill_write(store, user_id, content):
                    if refining[0]:
                        if failure == "exception":
                            raise OSError("Injected skill write failure")
                        return False
                    return original(store, user_id, content)

                expected = OSError if failure == "exception" else RuntimeError
                with patch.object(PersonalSkillStore, "save", fail_refined_skill_write):
                    with self.assertRaises(expected):
                        execute(config, data, workspace, client=RefinementClient())
                self.assertFalse((workspace.root / "metrics.json").exists())
                self.assertEqual(json.loads((workspace.root / "status.json").read_text())["state"], "failed")


    def test_audit_log_write_failure_cannot_publish_success_metrics(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            config, data, workspace = self.prepare(tmp, warmup=False)
            client = OfflineClient()
            original_open = Path.open
            failed_once = [False]

            def fail_first_audit_write(path, *args, **kwargs):
                mode = args[0] if args else kwargs.get("mode", "r")
                if path.name == "llm_events.jsonl" and mode == "a" and not failed_once[0]:
                    failed_once[0] = True
                    raise OSError("Injected audit write failure")
                return original_open(path, *args, **kwargs)

            with patch.object(Path, "open", fail_first_audit_write):
                with self.assertRaisesRegex(RuntimeError, "LLM calls failed"):
                    execute(config, data, workspace, client=client)
            self.assertTrue(failed_once[0])
            self.assertIn("Error in Stage-R", (workspace.root / "run.log").read_text())
            self.assertFalse((workspace.root / "metrics.json").exists())
            self.assertEqual(json.loads((workspace.root / "status.json").read_text())["state"], "failed")
            events = (workspace.root / "llm_events.jsonl").read_text().splitlines()
            self.assertEqual(len(events), len(client.calls) - 1)

    def test_audit_failures_preserve_the_cause_without_double_counting(self):
        class Client:
            def __init__(self, fail):
                self.fail = fail

            def generate_json(self, **kwargs):
                if self.fail:
                    raise ValueError("Injected client failure")
                return {}

        for client_failed in (False, True):
            with self.subTest(client_failed=client_failed), tempfile.TemporaryDirectory() as tmp:
                observed = ObservedClient(Client(client_failed), Path(tmp) / "events.jsonl")
                with patch.object(Path, "open", side_effect=OSError("Injected audit write failure")):
                    with self.assertRaises(OSError) as error:
                        observed.generate_json(messages=[], properties={})
                self.assertEqual(observed.failed_calls, 1)
                self.assertEqual(str(error.exception), "Injected audit write failure")
                if client_failed:
                    self.assertIsInstance(error.exception.__context__, ValueError)


class RankingOutputTests(unittest.TestCase):
    class Client:
        def __init__(self, response):
            self.response = response
            self.calls = []

        def generate_json(self, **kwargs):
            self.calls.append(kwargs)
            return self.response

    def run_ranker(self, response, listwise):
        with patch.dict(os.environ, {"SAGER_LISTWISE": "1" if listwise else "0",
                                    "SAGER_DEBUG_PROMPTS": "0"}):
            client = self.Client(response)
            ranker = CandidateRanker(client)
            output = ranker.rank(7, {"facets": []}, [{"id": i} for i in (1, 2, 3)])
        self.assertEqual(len(client.calls), 1)
        return ranker, output

    def test_valid_listwise_order_and_scores_are_preserved(self):
        ranking = [{"item_id": i, "rationale": "known order"} for i in (3, 1, 2)]
        ranker, output = self.run_ranker({"ranking": ranking}, True)
        self.assertEqual(ranker.failed_rankings, 0)
        self.assertEqual([entry["item_id"] for entry in output], [3, 1, 2])
        self.assertEqual([entry["score"] for entry in output], [1.0, 2 / 3, 1 / 3])

    def test_valid_pointwise_scores_are_preserved(self):
        scores = [{"item_id": i, "score": score, "rationale": "known score"}
                  for i, score in ((3, 0), (1, 1), (2, 0.25))]
        ranker, output = self.run_ranker({"scores": scores}, False)
        self.assertEqual(ranker.failed_rankings, 0)
        self.assertEqual(output, scores)

    def assert_rejected(self, response, listwise):
        with redirect_stdout(io.StringIO()):
            ranker, output = self.run_ranker(response, listwise)
        self.assertEqual(ranker.failed_rankings, 1)
        self.assertEqual(output, [{"item_id": i, "score": 0.5, "rationale": "Error"}
                                  for i in (1, 2, 3)])

    def test_invalid_listwise_outputs_are_counted_without_retry(self):
        valid = [{"item_id": i, "rationale": "known"} for i in (1, 2, 3)]
        cases = {"empty": [], "null": None, "not-list": "invalid", "missing-candidate": valid[:2]}
        for label, replacement in (("duplicate", 1), ("outside", 999),
                                   ("null-id", None), ("string-id", "3"), ("bool-id", True)):
            entries = deepcopy(valid)
            entries[2]["item_id"] = replacement
            cases[label] = entries
        for label, entry in (("null-entry", None), ("empty-entry", {}),
                             ("null-rationale", {"item_id": 3, "rationale": None})):
            entries = deepcopy(valid)
            entries[2] = entry
            cases[label] = entries
        for label, entries in cases.items():
            with self.subTest(label=label):
                self.assert_rejected({"ranking": entries}, True)
        self.assert_rejected({}, True)

    def test_invalid_pointwise_outputs_are_counted_without_retry(self):
        valid = [{"item_id": i, "score": 0.5, "rationale": "known"} for i in (1, 2, 3)]
        cases = {"empty": [], "null": None, "missing-candidate": valid[:2]}
        for label, replacement in (("duplicate", 1), ("outside", 999),
                                   ("null-id", None), ("bool-id", True)):
            entries = deepcopy(valid)
            entries[2]["item_id"] = replacement
            cases[label] = entries
        for label, score in (("nan", float("nan")), ("infinite", float("inf")),
                             ("negative-infinite", float("-inf")), ("negative", -0.1),
                             ("above-one", 1.1), ("null-score", None),
                             ("string-score", "0.5"), ("bool-score", True)):
            entries = deepcopy(valid)
            entries[2]["score"] = score
            cases[label] = entries
        entries = deepcopy(valid)
        del entries[2]["score"]
        cases["missing-score"] = entries
        for label, entries in cases.items():
            with self.subTest(label=label):
                self.assert_rejected({"scores": entries}, False)
        self.assert_rejected({}, False)


if __name__ == "__main__":
    unittest.main()
