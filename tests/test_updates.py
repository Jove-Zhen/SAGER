"""Offline checks for confidence-tiered policy refinement."""

from types import SimpleNamespace
import unittest

from sager.skills.updates import merge_incremental_preferences


def skill(*preferences):
    return ("## 1. Core User Model\n### Core Preferences\n"
            + "\n".join(f"- **{attribute}** (Confidence: {tier}, Source: {source})"
                        for attribute, tier, source in preferences)
            + "\n\n### Behavior Pattern\nKeep my style.\n\n"
            + "## 2. Ranking Criteria\nKeep my decision rules.\n")


class MergeChecks(unittest.TestCase):
    def test_reinforcement_advances_one_tier_and_saturates(self):
        current = skill(("Thai", "low", "emerging"), ("Coffee", "medium", "confirmed"),
                        ("Quiet", "high", "confirmed"))
        result = merge_incremental_preferences(current, {
            "reinforced": [{"attribute": attr} for attr in ["Thai", "Coffee", "Quiet"]]})
        self.assertIn("**Thai** (Confidence: medium, Source: confirmed)", result)
        self.assertIn("**Coffee** (Confidence: high, Source: confirmed)", result)
        self.assertIn("**Quiet** (Confidence: high, Source: confirmed)", result)

    def test_weakening_never_deletes_a_preference(self):
        current = skill(("Thai", "high", "confirmed"), ("Coffee", "medium", "confirmed"),
                        ("Quiet", "low", "emerging"))
        result = merge_incremental_preferences(current, {
            "weakened": [{"attribute": attr} for attr in ["Thai", "Coffee", "Quiet"]]})
        self.assertIn("**Thai** (Confidence: medium, Source: confirmed)", result)
        self.assertIn("**Coffee** (Confidence: low, Source: confirmed)", result)
        self.assertIn("**Quiet** (Confidence: low, Source: emerging)", result)

    def test_new_preferences_ignore_model_proposed_confidence(self):
        result = merge_incremental_preferences(skill(("Coffee", "high", "confirmed")), {
            "new_preferences": [{"attribute": "Thai", "confidence": "high", "source": "confirmed"}],
            "reinforced": [{"attribute": "Thai"}],
        })
        self.assertIn("**Thai** (Confidence: low, Source: emerging)", result)

    def test_new_preferences_compare_against_existing_attributes(self):
        result = merge_incremental_preferences(skill(("Coffee", "high", "confirmed")), {
            "new_preferences": [{"attribute": attr} for attr in ["Thai", "thai", "COFFEE"]]})
        self.assertEqual(result.count("- **"), 3)
        self.assertIn("**Thai** (Confidence: low, Source: emerging)", result)
        self.assertIn("**thai** (Confidence: low, Source: emerging)", result)

    def test_unknown_reinforce_or_weaken_does_not_invent_preferences(self):
        current = skill(("Coffee", "high", "confirmed"))
        result = merge_incremental_preferences(current, {
            "reinforced": [{"attribute": "Thai"}], "weakened": [{"attribute": "Quiet"}]})
        self.assertEqual(result, current)

    def test_section_replacement_follows_the_source_boundary(self):
        current = ("Heading\n### Core Preferences\n"
                   "- **Thai** (Confidence: high, Source: confirmed)\n"
                   "## Ranking Criteria\nThese rules must remain.\n")
        result = merge_incremental_preferences(current, {"weakened": [{"attribute": "Thai"}]})
        self.assertTrue(result.startswith("Heading\n"))
        self.assertNotIn("## Ranking Criteria", result)

    def test_missing_preference_section_leaves_template_unchanged(self):
        current = "## Role\nA domain-level decision policy.\n"
        result = merge_incremental_preferences(current, {
            "new_preferences": [{"attribute": "Coffee"}]})
        self.assertEqual(result, current)

    def test_malformed_diff_is_rejected(self):
        for update in [[], {"new_preferences": "Coffee"}, {"reinforced": [{}]}]:
            with self.subTest(update=update), self.assertRaises((AttributeError, TypeError, KeyError)):
                merge_incremental_preferences("", update)


class CallbackChecks(unittest.TestCase):
    def make_trainer(self):
        from sager.evaluation.runner import EvaluationRunner

        class SkillManager:
            current = skill(("Coffee", "medium", "confirmed"))

            def read(self, *args, **kwargs):
                return self.current

            def save(self, user_id, content):
                self.current = content
                return True

        class Manager:
            calls = []

            def propose_preference_delta(self, **kwargs):
                self.calls.append(kwargs)
                return {"incremental_update": {"new_preferences": [{"attribute": "Thai"}]}}

        manager = Manager()
        skills = SkillManager()
        storage = SimpleNamespace(get_user_memory=lambda uid: "Observed preferences",
                                  get_item_memory=lambda iid: f"Item memory {iid}")
        agent = SimpleNamespace(reasoner=manager, storage=storage,
                                skills=SimpleNamespace(personal_skills=skills),
                                refresh_skills=lambda: None)
        dataset = SimpleNamespace(dataset_name="instructrec-yelp", item_metadata={},
                                  get_user_train_items=lambda uid: [10, 11])
        trainer = EvaluationRunner(agent, dataset, {"user_strategy_sync": {"enabled": True}})
        return trainer, manager, skills

    def test_positive_item_and_reverse_ranking_reach_differential_engine(self):
        trainer, manager, skills = self.make_trainer()
        trainer.warmup.refine_user_skill(7, {"item_id": 2}, [0, 1, 2, 3, 4, 5],
                                          [1, 3, 0, 2, 4, 5])
        self.assertEqual(len(manager.calls), 1)
        call = manager.calls[0]
        self.assertEqual(call["positive_item"]["item_id"], 2)
        self.assertEqual([item["item_id"] for item in call["candidate_items"]], [5, 4, 2, 0, 3, 1])
        self.assertIn("**Thai** (Confidence: low, Source: emerging)", skills.current)

    def test_zero_item_id_follows_source_callback_guard(self):
        trainer, manager, skills = self.make_trainer()
        trainer.warmup.refine_user_skill(7, {"item_id": 0}, [0, 1], [0, 1])
        self.assertEqual(manager.calls, [])

    def test_disabled_sync_makes_no_cot_call(self):
        trainer, manager, skills = self.make_trainer()
        trainer.warmup.enable_strategy_sync = False
        trainer.warmup.refine_user_skill(7, {"item_id": 0}, [0, 1], [0, 1])
        self.assertEqual(manager.calls, [])


if __name__ == "__main__":
    unittest.main()
