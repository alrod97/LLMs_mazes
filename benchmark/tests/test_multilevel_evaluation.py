"""The two-floor scorer accepts every reference route and rejects broken ones."""
import json
import unittest
from pathlib import Path

from benchmark.utils.multilevel_evaluation import evaluate_answer

MAZES = Path(__file__).resolve().parents[2] / "two_floor_mazes"


def answer(annotation, reachable, path):
    rows, cols = annotation["dimensions"]["rows"], annotation["dimensions"]["columns"]
    return {"grid_size": [rows, cols], "floor_count": 2, "start_found": True, "goal_found": True,
            "reachable": reachable, "path_length": len(path) if reachable else None, "path": path,
            "confidence": "high", "image_ambiguity": "none"}


class TwoFloorScorerTest(unittest.TestCase):
    def test_reference_answers_are_correct(self):
        mazes = {k: v for f in sorted(MAZES.glob("*/annotations.json")) for k, v in json.loads(f.read_text()).items()}
        self.assertEqual(len(mazes), 62)
        for case, ann in mazes.items():
            with self.subTest(case=case):
                path = ann["example_path"] if ann["reachable"] else []
                result = evaluate_answer(answer(ann, ann["reachable"], path), ann)
                self.assertTrue(result["correct"], result["reason"])
                self.assertTrue(result["format_valid"], result["format_issues"])
                if ann["reachable"]:
                    self.assertFalse(evaluate_answer(answer(ann, False, []), ann)["correct"])
                    self.assertFalse(evaluate_answer(answer(ann, True, path[:-1]), ann)["correct"])


if __name__ == "__main__":
    unittest.main()
