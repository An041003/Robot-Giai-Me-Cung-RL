import unittest

from maze_robot.core.maze import MazeMap
from maze_robot.planning.bfs import shortest_path
from maze_robot.sim.generation import generate_maze, maze_to_ascii


class GenerationTest(unittest.TestCase):
    def test_seeded_rectangular_maze_is_connected_and_roundtrips(self):
        for seed in (0, 7, 42):
            maze = generate_maze(rows=9, cols=13, seed=seed)
            self.assertEqual(maze, generate_maze(rows=9, cols=13, seed=seed))
            self.assertEqual(maze, MazeMap.from_ascii(maze_to_ascii(maze)))
            self.assertIsNotNone(shortest_path(maze))
            for r in range(maze.rows):
                for c in range(maze.cols):
                    if r in (0, maze.rows-1) or c in (0, maze.cols-1):
                        self.assertTrue(maze.walls[r][c])
                    elif maze.is_free((r, c)):
                        self.assertIsNotNone(shortest_path(maze, goal=(r, c)))

    def test_different_seeds_change_layout(self):
        self.assertNotEqual(generate_maze(seed=7).walls, generate_maze(seed=42).walls)

    def test_invalid_dimensions_are_rejected(self):
        for rows, cols in ((4, 9), (9, 8), (3, 7), (True, 9), (7.5, 9)):
            with self.subTest(rows=rows, cols=cols), self.assertRaises(ValueError):
                generate_maze(rows=rows, cols=cols)
