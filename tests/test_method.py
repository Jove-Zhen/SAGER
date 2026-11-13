from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import re
import tempfile
import unittest

from sager.config import DEFAULTS
from sager.runtime.environment import runtime_environment
from sager.recommendation.engine import RecommendationEngine
from sager.recommendation.ranking import CandidateRanker
from sager.pipeline import prepare_inputs
from sager.skills.library import SkillLibrary
from sager.smoke import OfflineClient, write_synthetic_dataset


class MethodTests(unittest.TestCase):
    def test_ranking_prompt_orders_instruction_skill_and_facets(self):
        with runtime_environment(DEFAULTS["features"], "/tmp/method-test-traces"):
            messages = CandidateRanker(OfflineClient()).build_prompt(
                user_id=0,
                facets=[{"facet": "Known memory preference", "confidence": 0.8}],
                candidates=[{"id": 1, "title": "Example"}],
                instruction="Known request",
                user_profile="likes: known theme",
            )
        prompt = messages[0]["content"]
        self.assertLess(prompt.index("Known request"), prompt.index("likes: known theme"))
        self.assertLess(prompt.index("likes: known theme"), prompt.index("Known memory preference"))
        self.assertIn("use the user's preference skill and memory facets to break ties", prompt)

    def test_three_unchosen_candidates_reach_contrastive_update_in_reverse_order(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            config = deepcopy(DEFAULTS)
            config["dataset"]["data_dir"] = str(write_synthetic_dataset(Path(tmp) / "data"))
            data, workspace = prepare_inputs(config, Path(tmp) / "runs")
            client = OfflineClient()
            registry = SkillLibrary(str(workspace.skills), str(workspace.user_skills),
                                      dataset_name=data.dataset_name)
            agent = RecommendationEngine(data, client, registry)
            ordered = [{"item_id": i, "title": f"Candidate {i}"} for i in reversed(range(10))]
            agent.reasoner.propose_preference_delta(
                user_id=0, positive_item={"item_id": 5, "title": "Chosen"},
                candidate_items=ordered, user_memory="Known memory", user_history=[1, 2],
                current_user_strategy="Known skill",
            )
            prompt = client.calls[-1]["prompt"]
            negatives = [int(i) for i in re.findall(r"(?m)^\d+\. Item (\d+):", prompt)]
            self.assertEqual(negatives, [9, 8, 7])

    def test_item_zero_preserves_the_original_falsey_item_branch(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            config = deepcopy(DEFAULTS)
            config["dataset"]["data_dir"] = str(write_synthetic_dataset(Path(tmp) / "data"))
            data, workspace = prepare_inputs(config, Path(tmp) / "runs")
            registry = SkillLibrary(str(workspace.skills), str(workspace.user_skills),
                                      dataset_name=data.dataset_name)
            agent = RecommendationEngine(data, OfflineClient(), registry)
            original_memory = agent.storage.get_item_memory(0)
            result = agent.observe_feedback(0, {"action": "CLICK", "item_id": 0, "position": 0}, [])
            self.assertEqual(result["stats"]["item_applied"], 0)
            self.assertEqual(agent.storage.get_item_memory(0), original_memory)


if __name__ == "__main__":
    unittest.main()
