import unittest

from maze_robot.core.maze import MazeMap
from maze_robot.planning.astar import astar_path
from maze_robot.planning.bfs import shortest_path


class AStarTest(unittest.TestCase):
    def test_equal_to_bfs(self):
        maze = MazeMap.from_ascii("#####\n#S..#\n###.#\n#G..#\n#####")
        self.assertEqual(len(astar_path(maze)), len(shortest_path(maze)))

    def test_no_path(self):
        maze = MazeMap.from_ascii("#####\n#S#G#\n#####")
        self.assertIsNone(astar_path(maze))

    def test_invalid_endpoint(self):
        maze = MazeMap.from_ascii("#####\n#S.G#\n#####")
        with self.assertRaises(ValueError):
            astar_path(maze, start=(0, 0))
