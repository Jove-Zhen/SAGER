"""Offline checks for catalogue signals, approximate budgets and skill caches."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sager.skills.profiles import extract_slim_skill, SlimSkillCache


def skill(preferences, *, should=(), behavior=""):
    lines = ["# User skill", "## User Model", "### Core Preferences"]
    for text, confidence in preferences:
        lines.append(f"- **{text}** (Confidence: {confidence}, Source: observed)")
    if behavior:
        lines.extend(["### Behavior Pattern", behavior])
    if should:
        lines.extend(["## Decision Policy", "**Should Include**:"])
        lines.extend(f"- {text}" for text in should)
    return "\n".join(lines)


class SlimSkillTests(unittest.TestCase):
    def test_confidence_does_not_filter_observed_preference_text(self):
        text = skill([("Thai food", "low"), ("Coffee shops", "medium"),
                      ("Tea rooms", "high")])
        self.assertEqual(extract_slim_skill(text), "likes: Thai food, Coffee shops, Tea rooms")

    def test_plain_mode_keeps_first_three_complete_preferences(self):
        text = skill([("one two three four five six seven", "high"),
                      ("second", "medium"), ("third", "low"), ("fourth", "high")])
        self.assertEqual(extract_slim_skill(text, enriched=False),
                         "likes: one two three four five six seven, second, third")

    def test_dummy_confidence_words_are_not_preferences(self):
        text = skill([("moderate", "high"), ("medium", "high"),
                      ("HIGH", "high"), ("low", "high"), ("Tea", "low")])
        self.assertEqual(extract_slim_skill(text), "likes: Tea")

    def test_enriched_yelp_keeps_categories_price_and_ambience(self):
        text = skill([("Boston area", "high"), ("casual dining", "high"),
                      ("Italian", "low"), ("$$ price range", "medium"),
                      ("romantic ambience", "low"), ("Pizza", "high")])
        self.assertEqual(extract_slim_skill(text),
                         "likes: Italian, Pizza, $$ price range, casual dining")

    def test_should_include_supplements_specific_categories(self):
        text = skill([("Thai", "low")],
                     should=("Coffee", "Thai", "casual dining", "$$ price range",
                             "romantic ambience", "Tea"))
        self.assertEqual(extract_slim_skill(text), "likes: Thai, Coffee, Tea")

    def test_generic_preferences_backfill_sparse_specific_signals(self):
        text = skill([("Tea", "high"), ("quality dining", "medium"),
                      ("high-quality dining experiences", "low")])
        self.assertEqual(extract_slim_skill(text),
                         "likes: Tea, quality dining, high-quality dining experiences")

    def test_soft_prefer_is_a_fallback_and_skips_behavior_labels(self):
        text = ("## Runtime Signals\nSoft-prefer:\n"
                "- **Exploration Level**: high\n- **Novelty Tolerance**: moderate\n"
                "- **Tea**\n- **Coffee**\n## Other\n- **Ignored**\n")
        self.assertEqual(extract_slim_skill(text), "likes: Tea, Coffee")

    def test_core_preferences_take_priority_over_soft_prefer(self):
        text = skill([("Tea", "low")]) + "\n## Runtime Signals\nSoft-prefer:\n- **Coffee**\n"
        self.assertEqual(extract_slim_skill(text), "likes: Tea")

    def test_books_author_marker_is_removed_from_injected_profile(self):
        text = skill([("Mystery", "high"), ("Jane Austen (author)", "low")])
        self.assertEqual(extract_slim_skill(text), "likes: Mystery, Jane Austen")

    def test_movie_director_and_viewing_tone_are_preserved(self):
        text = skill([("Drama", "high"), ("Christopher Nolan (director)", "low"),
                      ("suspenseful tone", "medium")])
        self.assertEqual(extract_slim_skill(text),
                         "likes: Drama, Christopher Nolan, suspenseful tone")

    def test_price_and_ambience_take_priority_over_author(self):
        text = skill([("Mystery", "high"), ("Jane Austen (author)", "high"),
                      ("$$ price range", "low"), ("romantic ambience", "low")])
        self.assertEqual(extract_slim_skill(text),
                         "likes: Mystery, $$ price range, romantic ambience")

    def test_budget_uses_two_original_preferences_as_a_soft_fallback(self):
        text = skill([("first very long preference " * 8, "high"),
                      ("second very long preference " * 8, "low"), ("Tea", "medium")])
        result = extract_slim_skill(text, max_tokens=10)
        self.assertTrue(result.startswith("likes: first very long preference"))
        self.assertIn("second very long preference", result)
        self.assertNotIn(", Tea", result)
        self.assertGreater(len(result) // 4, 10)

    def test_duplicate_text_is_preserved_without_new_deduplication(self):
        text = skill([("Tea", "high"), ("TEA", "low"), ("Coffee", "high")])
        self.assertEqual(extract_slim_skill(text), "likes: Tea, TEA, Coffee")

    def test_unicode_and_whole_preference_text_are_not_byte_trimmed(self):
        text = skill([("四川 火锅 茶馆 川菜 餐厅 美食", "low"), ("咖啡馆", "high")])
        self.assertEqual(extract_slim_skill(text), "likes: 四川 火锅 茶馆 川菜 餐厅 美食, 咖啡馆")

    def test_behavior_style_is_not_separately_injected(self):
        text = skill([("Tea", "high")], behavior="- **Style**: practical explorer")
        self.assertEqual(extract_slim_skill(text), "likes: Tea")

    def test_empty_or_missing_preferences_stay_empty(self):
        for text in (None, "", "  ", "### Core Preferences\n",
                     "**Should Include**:\n- Tea\n"):
            with self.subTest(text=text):
                self.assertEqual(extract_slim_skill(text), "")


class SlimSkillCacheTests(unittest.TestCase):
    def test_same_content_and_settings_hit_cache(self):
        cache = SlimSkillCache()
        text = skill([("Tea", "high")])
        with patch("sager.skills.profiles.extract_slim_skill", wraps=extract_slim_skill) as extract:
            self.assertEqual(cache.get(7, text), cache.get(7, text))
            extract.assert_called_once_with(text, 50, enriched=True)

    def test_content_budget_and_mode_changes_invalidate_cached_output(self):
        cache = SlimSkillCache()
        old = skill([("Coffee", "high")])
        updated = skill([("Tea", "low")])
        with patch("sager.skills.profiles.extract_slim_skill", wraps=extract_slim_skill) as extract:
            self.assertEqual(cache.get(1, old), "likes: Coffee")
            self.assertEqual(cache.get(1, updated), "likes: Tea")
            self.assertEqual(cache.get(1, updated, max_tokens=10), "likes: Tea")
            self.assertEqual(cache.get(1, updated, max_tokens=10, enriched=False), "likes: Tea")
            self.assertEqual(extract.call_count, 4)

    def test_cache_is_per_user_and_thread_safe(self):
        cache = SlimSkillCache()
        text = skill([("Tea", "high")])
        with patch("sager.skills.profiles.extract_slim_skill", wraps=extract_slim_skill) as extract:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda _: cache.get(7, text), range(32)))
            self.assertEqual(set(results), {"likes: Tea"})
            extract.assert_called_once_with(text, 50, enriched=True)
            self.assertEqual(cache.get(8, skill([("Coffee", "high")])), "likes: Coffee")
            self.assertEqual(extract.call_count, 2)

    def test_cache_rejects_invalid_settings(self):
        cache = SlimSkillCache()
        with self.assertRaises(ValueError):
            cache.get(1, "", max_tokens=-1)
        for budget in (True, 30.0, "50"):
            with self.subTest(budget=budget), self.assertRaises(TypeError):
                cache.get(1, "", max_tokens=budget)
        with self.assertRaises(TypeError):
            cache.get(1, None)
        with self.assertRaises(TypeError):
            cache.get(1, "", enriched="true")


class MemoryProfileTests(unittest.TestCase):
    class Client:
        def __init__(self, response=None, error=None):
            self.response = response or {"likes": ["Tea", "Coffee", "Cake", "Noodles"],
                                         "dislikes": ["Noise", "Crowds"], "style": "practical explorer"}
            self.error = error
            self.calls = []

        def generate_json(self, **kwargs):
            self.calls.append(kwargs)
            if self.error:
                raise self.error
            return self.response

    def make_reasoner(self, client=None):
        from sager.memory.reasoner import MemoryReasoner
        return MemoryReasoner(client or self.Client(), None)

    def test_memory_window_and_profile_output_fields(self):
        reasoner = self.make_reasoner()
        memory = "x" * 500 + "SHOULD_NOT_ENTER_REQUEST"
        result = reasoner.extract_memory_profile(7, memory)
        self.assertEqual(result, "Likes: Tea, Coffee, Cake | Avoids: Noise | Style: practical explorer")
        call = reasoner.llm.calls[0]
        self.assertIn("x" * 500, call["messages"][0]["content"])
        self.assertNotIn("SHOULD_NOT_ENTER_REQUEST", call["messages"][0]["content"])
        self.assertEqual(call["temperature"], 0.0)
        self.assertEqual(call["max_tokens"], 200)
        self.assertEqual(set(call["properties"]), {"likes", "dislikes", "style"})

    def test_memory_cache_is_frozen_until_explicit_recomputation(self):
        reasoner = self.make_reasoner()
        first = reasoner.extract_memory_profile(0, "Known initial memory")
        self.assertEqual(reasoner.extract_memory_profile(0, "Changed current memory"), first)
        self.assertEqual(len(reasoner.llm.calls), 1)
        reasoner.memory_profile_cache = {}
        reasoner.extract_memory_profile(0, "Post-warmup memory")
        self.assertEqual(len(reasoner.llm.calls), 2)
        fresh = self.make_reasoner()
        self.assertEqual(fresh.memory_profile_cache, {})

    def test_blank_memory_and_original_placeholder_skip_model(self):
        reasoner = self.make_reasoner()
        for memory in (None, "", "   ", "(No personal memory recorded yet for this user)"):
            self.assertEqual(reasoner.extract_memory_profile(0, memory), "")
        self.assertEqual(reasoner.llm.calls, [])
        self.assertEqual(reasoner.memory_profile_cache, {})

    def test_model_failure_is_cached_as_empty_for_the_current_phase(self):
        reasoner = self.make_reasoner(self.Client(error=RuntimeError("offline failure")))
        self.assertEqual(reasoner.extract_memory_profile(0, "Known memory"), "")
        self.assertEqual(reasoner.extract_memory_profile(0, "Known memory"), "")
        self.assertEqual(len(reasoner.llm.calls), 1)
        self.assertEqual(reasoner.memory_profile_cache, {0: ""})

    def test_ranking_uses_memory_profile_only_without_a_personal_skill(self):
        from contextlib import redirect_stderr, redirect_stdout
        from copy import deepcopy
        import io
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from sager.config import DEFAULTS
        from sager.runtime.environment import runtime_environment
        from sager.recommendation.engine import RecommendationEngine
        from sager.pipeline import prepare_inputs
        from sager.skills.library import SkillLibrary
        from sager.smoke import OfflineClient, write_synthetic_dataset

        class RankingClient(OfflineClient):
            def generate_json(self, messages, properties, **kwargs):
                result = super().generate_json(messages, properties, **kwargs)
                if "likes" in properties:
                    return {"likes": ["Tea"], "dislikes": [], "style": "calm explorer"}
                return result

        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            config = deepcopy(DEFAULTS)
            config["dataset"]["data_dir"] = str(write_synthetic_dataset(Path(temp) / "data"))
            dataset, workspace = prepare_inputs(config, Path(temp) / "runs")
            registry = SkillLibrary(str(workspace.skills), str(workspace.user_skills),
                                     dataset_name=dataset.dataset_name)
            client = RankingClient()
            agent = RecommendationEngine(dataset, client, registry)
            with runtime_environment(config["features"], workspace.traces):
                with patch.object(registry, "personal_policy", return_value=None):
                    _, details = agent.rank(0, list(range(10)), return_details=True)
                self.assertEqual(details["injected_user_profile"], "Likes: Tea | Style: calm explorer")
                self.assertEqual(agent.profile_cache._entries, {})
                with patch.object(registry, "personal_policy", return_value=skill([("Coffee", "low")])):
                    _, details = agent.rank(0, list(range(10)), return_details=True)
                self.assertEqual(details["injected_user_profile"], "likes: Coffee")
            self.assertEqual(sum("likes" in call["properties"] for call in client.calls), 1)

    def test_post_warmup_preparation_resets_cache_and_uses_exact_cohort(self):
        from sager.evaluation.runner import EvaluationRunner
        reasoner = self.make_reasoner()
        reasoner.extract_memory_profile(9, "Prior warmup fallback")
        agent = SimpleNamespace(reasoner=reasoner, storage=SimpleNamespace(
            render_user_summary=lambda uid: f"Post-warmup user {uid}"))
        runner = EvaluationRunner(agent, SimpleNamespace())
        runner.warmup.prepare_memory_profiles([3, 1], parallel_workers=8)
        self.assertEqual(set(reasoner.memory_profile_cache), {3, 1})
        self.assertEqual(len(reasoner.llm.calls), 3)
        prompts = [call["messages"][0]["content"] for call in reasoner.llm.calls[1:]]
        self.assertTrue(any("Post-warmup user 3" in prompt for prompt in prompts))
        self.assertTrue(any("Post-warmup user 1" in prompt for prompt in prompts))


if __name__ == "__main__":
    unittest.main()
