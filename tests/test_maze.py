import unittest

from maze_robot.core.maze import Action, MazeMap, step_maze
from maze_robot.planning.bfs import shortest_path


class MazeTest(unittest.TestCase):
    def setUp(self):
        self.maze = MazeMap.from_ascii("""
            #####
            #S.G#
            #####
        """)

    def test_shortest_path(self):
        self.assertEqual(shortest_path(self.maze), [(1, 1), (1, 2), (1, 3)])

    def test_moving_to_wall_is_penalized(self):
        result = step_maze(self.maze, self.maze.start, Action.UP, 0)
        self.assertEqual(result.position, self.maze.start)
        self.assertTrue(result.collided)
        self.assertEqual(result.reward, -6.0)
        self.assertFalse(result.terminated)

    def test_goal_terminates(self):
        result = step_maze(self.maze, (1, 2), Action.RIGHT, 0)
        self.assertEqual(result.position, self.maze.goal)
        self.assertEqual(result.reward, 100.0)
        self.assertTrue(result.terminated)
        self.assertFalse(result.truncated)

    def test_step_limit_truncates(self):
        result = step_maze(self.maze, self.maze.start, Action.UP, 0, max_steps=1)
        self.assertFalse(result.terminated)
        self.assertTrue(result.truncated)

    def test_invalid_map(self):
        with self.assertRaises(ValueError):
            MazeMap.from_ascii("S.G\n##")
        with self.assertRaises(ValueError):
            MazeMap.from_ascii("S.X")

    def test_unreachable_goal(self):
        maze = MazeMap.from_ascii("#####\n#S#G#\n#####")
        self.assertIsNone(shortest_path(maze))


if __name__ == "__main__":
    unittest.main()
