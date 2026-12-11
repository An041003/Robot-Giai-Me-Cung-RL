import json
import math
import tempfile
import unittest
from pathlib import Path

from maze_robot.core.maze import MazeMap
from maze_robot.rl.checkpoint import (
    load_policy,
    maze_id,
    policy_from_json,
    policy_to_json,
    save_policy,
)
from maze_robot.rl.qlearning import rollout_greedy, train_q_learning


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.maze = MazeMap.from_ascii("S.G")
        self.training = train_q_learning(self.maze, episodes=100, seed=7, max_steps=20)

    def test_saved_policy_preserves_training_and_greedy_behavior(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "policy.json"
            save_policy(path, self.maze, self.training)
            saved = load_policy(path, expected_maze=self.maze)
        self.assertEqual(saved.training, self.training)
        self.assertEqual(saved.maze, self.maze)
        self.assertEqual(rollout_greedy(saved.maze, saved.training.q_values),
                         rollout_greedy(self.maze, self.training.q_values))

    def test_reject_policy_for_different_map_or_goal(self):
        encoded = policy_to_json(self.maze, self.training)
        for maze in (MazeMap.from_ascii("S..G"), MazeMap.from_ascii("SG.")):
            self.assertNotEqual(maze_id(maze), maze_id(self.maze))
            with self.assertRaisesRegex(ValueError, "different maze"):
                policy_from_json(encoded, expected_maze=maze)

    def test_reject_corrupt_contract_values_and_history(self):
        valid = json.loads(policy_to_json(self.maze, self.training))
        for field, bad_value in (("schema_version", 99), ("maze_id", "wrong"),
                                 ("action_mapping", {"UP": 3}), ("successes", -1),
                                 ("history", [])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                policy_from_json(json.dumps({**valid, field: bad_value}))
        for values in ([[0, 0, 9, 1]], [[0, 0, 0, math.nan]],
                       [[0, 0, 0, 1], [0, 0, 0, 2]], [[9, 9, 0, 1]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                policy_from_json(json.dumps({**valid, "q_values": values}))
        for text in ("null", "[]", "{bad json}"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                policy_from_json(text)
