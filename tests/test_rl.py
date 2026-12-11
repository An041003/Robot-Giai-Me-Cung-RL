import math
import unittest

from maze_robot.core.maze import MazeMap
from maze_robot.rl.qlearning import TrainingConfig, rollout_greedy, train_q_learning


class RLTest(unittest.TestCase):
    def test_qlearning_learns_two_step_maze(self):
        maze = MazeMap.from_ascii("#####\n#S.G#\n#####")
        result = train_q_learning(maze, episodes=400, seed=7, max_steps=20)
        path, success = rollout_greedy(maze, result.q_values, max_steps=20)
        self.assertTrue(success)
        self.assertEqual(path, [(1, 1), (1, 2), (1, 3)])
        self.assertGreater(result.successes, 0)

    def test_seed_is_reproducible(self):
        maze = MazeMap.from_ascii("#####\n#S.G#\n#####")
        a = train_q_learning(maze, episodes=100, seed=5)
        b = train_q_learning(maze, episodes=100, seed=5)
        self.assertEqual(a, b)

    def test_episode_metrics_account_for_reward_and_collisions(self):
        maze = MazeMap.from_ascii("S.G")
        result = train_q_learning(maze, episodes=100, seed=7, max_steps=10)
        self.assertEqual(len(result.history), 100)
        self.assertEqual(sum(row.success for row in result.history), result.successes)
        self.assertEqual(result.config.max_steps, 10)
        for row in result.history:
            expected = -row.steps - 5 * row.collisions + (101 if row.success else 0)
            self.assertEqual(row.reward, expected)
            self.assertNotEqual(row.success, row.truncated)
        self.assertLess(result.history[-1].epsilon, result.history[0].epsilon)

    def test_invalid_training_configuration(self):
        for values in ({"episodes": 0}, {"episodes": 1.5}, {"max_steps": True},
                       {"alpha": math.nan}, {"gamma": math.inf},
                       {"wall_penalty": math.nan}, {"wall_penalty": 1},
                       {"epsilon_start": 0.1, "epsilon_min": 0.5}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                TrainingConfig(**values)


if __name__ == "__main__":
    unittest.main()
