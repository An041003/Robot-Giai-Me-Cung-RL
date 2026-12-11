import math
import unittest

from maze_robot.control.proportional import Command
from maze_robot.core.maze import MazeMap
from maze_robot.integration.mock_loop import cell_to_world, run_mock_closed_loop
from maze_robot.planning.bfs import shortest_path


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        self.maze = MazeMap.from_ascii("#####\n#S..#\n###.#\n#G..#\n#####")
        self.path = shortest_path(self.maze)

    def test_round_trip_to_world(self):
        self.assertEqual(cell_to_world(self.maze, self.maze.start), (1.5, 3.5))

    def test_closed_loop_to_goal(self):
        result = run_mock_closed_loop(self.maze, self.path)
        self.assertTrue(result.success)
        self.assertEqual(result.visited, tuple(self.path))
        self.assertEqual(result.commands[-1], Command.STOP)

    def test_stale_pose_stops_without_motion(self):
        result = run_mock_closed_loop(self.maze, self.path, force_stale_pose=True)
        self.assertFalse(result.success)
        self.assertEqual(result.commands, (Command.STOP,))

    def test_discontinuous_path_rejected(self):
        with self.assertRaises(ValueError):
            run_mock_closed_loop(self.maze, [self.maze.start, self.maze.goal])

    def test_small_cells_require_actual_motion(self):
        maze = MazeMap.from_ascii("SG")
        result = run_mock_closed_loop(maze, shortest_path(maze), cell_size_m=0.1)
        self.assertTrue(result.success)
        self.assertIn(Command.FORWARD, result.commands)

    def test_budget_checked_before_motion_across_target_boundary(self):
        maze = MazeMap.from_ascii("S.G")
        result = run_mock_closed_loop(maze, shortest_path(maze), max_commands=2)
        self.assertFalse(result.success)
        self.assertEqual(result.reason, "command_budget_exceeded")
        self.assertEqual(result.commands, (Command.FORWARD, Command.STOP, Command.STOP))
        self.assertEqual(result.visited, ((0, 0), (0, 1)))

    def test_invalid_size_rejected(self):
        for size in (math.nan, math.inf, 0, -0.1):
            with self.subTest(size=size), self.assertRaises(ValueError):
                run_mock_closed_loop(self.maze, self.path, cell_size_m=size)
