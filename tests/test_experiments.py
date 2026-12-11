import json
import tempfile
import unittest

from maze_robot.app.experiments import run_experiment, write_experiment
from maze_robot.core.maze import MazeMap
from maze_robot.rl.checkpoint import load_policy
from maze_robot.rl.qlearning import TrainingConfig


class ExperimentTest(unittest.TestCase):
    def test_baselines_and_rl_share_a_horizon(self):
        maze = MazeMap.from_ascii("S...G")
        result = run_experiment(maze, TrainingConfig(episodes=20, max_steps=2))
        for row in result.evaluations:
            self.assertFalse(row.success)
            self.assertEqual(row.max_steps, 2)
            self.assertEqual(row.action_steps, 2)
            self.assertEqual(row.reason, "step_limit")
            self.assertEqual(row.shortest_steps, 4)
            self.assertIsNone(row.path_efficiency)

    def test_no_path_logged_without_training(self):
        result = run_experiment(MazeMap.from_ascii("S#G"), TrainingConfig(episodes=2))
        self.assertIsNone(result.training)
        self.assertTrue(all(row.reason == "no_path" for row in result.evaluations))
        self.assertTrue(all(not row.success for row in result.evaluations))

    def test_report_retains_config_policy_and_all_episodes(self):
        maze = MazeMap.from_ascii("S.G")
        config = TrainingConfig(episodes=100, seed=7, max_steps=20)
        experiment = run_experiment(maze, config)
        with tempfile.TemporaryDirectory() as folder:
            path = write_experiment(folder, maze, experiment)
            other = write_experiment(folder, maze, experiment)
            self.assertNotEqual(path, other)
            report = json.loads((path / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["config"]["seed"], 7)
            self.assertEqual(report["mode"], "simulation")
            self.assertEqual(report["evaluation_epsilon"], 0)
            self.assertEqual(len(report["evaluations"]), 3)
            self.assertEqual(len((path / "training.csv").read_text().splitlines()), 101)
            self.assertEqual(load_policy(path / "policy.json").training, experiment.training)

    def test_already_at_goal_has_zero_step_success(self):
        maze = MazeMap(((False,),), (0, 0), (0, 0))
        result = run_experiment(maze, TrainingConfig(episodes=2))
        self.assertTrue(all(row.success and row.path_length == 0 for row in result.evaluations))
        self.assertEqual(result.training.successes, 2)
