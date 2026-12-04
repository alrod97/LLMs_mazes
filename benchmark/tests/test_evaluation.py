"""Scoring checks for shortest paths missing from the capped accepted list."""
import unittest

from benchmark.utils.evaluation import MazeGroundTruth, evaluate_prediction

GRID = ("S..",
        "...",
        "#.G")


def truth(grid=GRID):
    # Two of the three shortest routes are listed, mimicking the solver's path cap.
    return MazeGroundTruth("m", True, 4, ("RRDD", "RDRD"), grid)


def response(path, length=4):
    return {"reachable": True, "shortest_path_length": length, "path": list(path)}


class EvaluationTests(unittest.TestCase):
    def solved(self, ground_truth, path, length=4):
        return evaluate_prediction(ground_truth, response(path, length), schema_valid=True)["solved"]

    def test_listed_path_is_solved(self):
        self.assertTrue(self.solved(truth(), "RRDD"))

    def test_unlisted_valid_shortest_path_is_solved(self):
        self.assertTrue(self.solved(truth(), "DRDR"))

    def test_unlisted_path_without_grid_is_not_solved(self):
        self.assertFalse(self.solved(truth(grid=None), "DRDR"))

    def test_path_through_wall_is_not_solved(self):
        self.assertFalse(self.solved(truth(), "DDRR"))

    def test_longer_valid_path_is_not_solved(self):
        self.assertFalse(self.solved(truth(), "DRDLRR", length=6))


if __name__ == "__main__":
    unittest.main()
