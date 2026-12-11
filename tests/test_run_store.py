import json
import tempfile
import unittest
from pathlib import Path

from maze_robot.app.experiments import run_experiment, write_experiment
from maze_robot.app.run_store import discover_runs, parse_seeds, read_download, read_run
from maze_robot.core.maze import MazeMap
from maze_robot.rl.qlearning import TrainingConfig


class RunStoreTest(unittest.TestCase):
    def test_discovers_batch_runs_and_retains_failure_denominator(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for maze in (MazeMap.from_ascii("S.G"), MazeMap.from_ascii("S#G")):
                result = run_experiment(maze, TrainingConfig(episodes=100, seed=7, max_steps=20))
                write_experiment(root / "batch", maze, result)
            runs, issues = discover_runs(root)
            self.assertEqual(issues, [])
            self.assertEqual(len(runs), 2)
            self.assertEqual(sum(run.q_learning.success for run in runs), 1)
            self.assertTrue(read_download(runs[0], "report.json"))
            with self.assertRaises(ValueError):
                read_download(runs[0], "../secret.json")

    def test_corrupt_metrics_and_partial_reports_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            maze = MazeMap.from_ascii("S.G")
            result = run_experiment(maze, TrainingConfig(episodes=100, seed=7))
            valid = write_experiment(root, maze, result)
            corrupt = write_experiment(root, maze, result)
            report = corrupt / "report.json"
            data = json.loads(report.read_text(encoding="utf-8"))
            data["evaluations"][0]["action_steps"] = 999
            report.write_text(json.dumps(data), encoding="utf-8")
            partial = root / "partial"
            partial.mkdir()
            (partial / "report.json").write_text("{broken", encoding="utf-8")
            runs, issues = discover_runs(root)
            self.assertEqual([run.directory for run in runs], [valid])
            self.assertEqual(len(issues), 2)
            with self.assertRaises(ValueError):
                read_run(corrupt)

    def test_empty_results_and_seed_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(discover_runs(Path(folder) / "missing"), ([], []))
        self.assertEqual(parse_seeds("7, 42,123"), [7, 42, 123])
        for text in ("", "x", "7,7", "1,", ",".join(map(str, range(11)))):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_seeds(text)
