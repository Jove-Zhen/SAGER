"""Persistence checks for personal skills and runtime preference signals."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sager.skills.personal import PersonalSkillStore


class PersonalSkillChecks(unittest.TestCase):
    def store(self, directory):
        root = Path(directory)
        templates = root / "templates"
        templates.mkdir()
        return PersonalSkillStore(templates, root / "personal", "yelp")

    def test_save_inserts_runtime_signals_before_policy_and_refreshes_cache(self):
        content = ("## 1. Core User Model\n### Core Preferences\n"
                   "- **Coffee** (Confidence: high, Source: history)\n\n"
                   "## 2. EVOLVABLE Strategy\nKeep this policy.\n")
        with TemporaryDirectory() as directory:
            store = self.store(directory)
            self.assertTrue(store.save(7, content))
            saved = store.path_for(7).read_text(encoding="utf-8")
            self.assertLess(saved.index("## 1.1 Runtime Signals"), saved.index("## 2."))
            self.assertIn("Soft-prefer:\n- **Coffee** (Confidence: high, Source: history)", saved)
            self.assertTrue(saved.endswith("Keep this policy.\n"))
            self.assertEqual(store.read(7), saved)
            self.assertEqual(store.refresh(7), saved)
            self.assertFalse(list(store.user_skills_dir.glob(".skill-*")))

    def test_existing_runtime_signals_are_preserved_without_rebuilding(self):
        content = ("## 1. Core User Model\n- A changed preference\n\n"
                   "## 1.1 Runtime Signals (for Rerank)\nCore-Portrait:\n- Original style\n"
                   "Soft-prefer:\n- Original preference\n\n## 2. Policy\nKeep rules.\n")
        with TemporaryDirectory() as directory:
            store = self.store(directory)
            store.save(3, content)
            self.assertEqual(store.read(3), content)
            store.save(3, store.read(3))
            self.assertEqual(store.read(3), content)

    def test_runtime_bullets_use_source_grouping_deduplication_and_limits(self):
        content = ("- must have quiet seating\n- requires parking\n- relaxed lifestyle\n"
                   "- signature VIBE\n- Coffee Place\n- coffeeplace\n"
                   + "".join(f"- Preference {i}\n" for i in range(7)))
        with TemporaryDirectory() as directory:
            block = self.store(directory)._build_runtime_signals_block(content)
        self.assertIn("Must-have:\n- must have quiet seating\n- requires parking", block)
        self.assertIn("Core-Portrait:\n- relaxed lifestyle\n- signature VIBE", block)
        self.assertIn("Soft-prefer:\n- Coffee Place\n- Preference 0", block)
        self.assertNotIn("coffeeplace", block)
        self.assertIn("- Preference 3", block)
        self.assertNotIn("- Preference 4", block)

    def test_unstructured_skill_appends_runtime_signals(self):
        with TemporaryDirectory() as directory:
            store = self.store(directory)
            store.save(5, "A short policy\n- Tea\n")
            self.assertEqual(store.read(5),
                             "A short policy\n- Tea\n\n## 1.1 Runtime Signals (for Rerank)\n"
                             "Must-have:\nCore-Portrait:\nSoft-prefer:\n- Tea\n")


if __name__ == "__main__":
    unittest.main()
