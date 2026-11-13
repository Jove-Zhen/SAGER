"""Regression checks for valid input paths and exclusive preprocessing."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

import pandas as pd

from sager.data.processed import create_dataset
from sager.data.preprocess import convert_frames
from sager.runtime.workspace import RunWorkspace
from sager.skills.library import SkillLibrary
from sager.evaluation.cohort import EvaluationCohort


class InputBoundaryTests(unittest.TestCase):
    def records(self, persona="I want sushi."):
        return pd.DataFrame({"asin": [[0, 1, 2]], "persona": [persona]})

    def mapping(self):
        return pd.DataFrame({"item_id": [0, 1, 2], "title": ["A", "B", "C"]})

    def test_persona_is_used_when_instruction_is_blank(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "processed"
            convert_frames(self.records(), self.mapping(), output, "yelp")
            dataset = create_dataset({"name": "instructrec-yelp", "data_dir": str(output)})
            self.assertEqual(dataset.instructions[0]["instruction"], "")
            cohort = EvaluationCohort(dataset)
            samples = cohort.samples("test", None, None)
            self.assertEqual(samples[0]["instruction"], "I want sushi.")

    def test_metadata_in_parent_or_run_name_does_not_hide_templates(self):
        with TemporaryDirectory(prefix="sager_meta_") as tmp:
            workspace = RunWorkspace.create(tmp, "instructrec-yelp", "yelp_metadata_run")
            library = SkillLibrary(str(workspace.skills))
            self.assertTrue(library.get("soul").raw_text)
            self.assertTrue(library.get("user_understanding").raw_text)

    def test_concurrent_conversions_cannot_mix_one_output_directory(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "processed"
            barrier = Barrier(2)

            def convert(persona):
                barrier.wait(timeout=5)
                try:
                    convert_frames(self.records(persona), self.mapping(), output, "yelp")
                    return "created", persona
                except FileExistsError:
                    return "rejected", persona

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(convert, text) for text in ["First", "Second"]]
                outcomes = [future.result(timeout=10) for future in futures]
            self.assertEqual(sorted(state for state, _ in outcomes), ["created", "rejected"])
            winner = next(text for state, text in outcomes if state == "created")
            frame = pd.read_csv(output / "instructrec-yelp.instruction", sep="\t")
            self.assertEqual(frame.iloc[0]["persona"], winner)
            self.assertFalse((output / ".conversion.lock").exists())


if __name__ == "__main__":
    unittest.main()
