"""Reproducible perfect mazes, independent of rendering and Gymnasium."""
from __future__ import annotations

import random

from maze_robot.core.maze import MazeMap


def generate_maze(*, rows: int = 9, cols: int = 9, seed: int = 42) -> MazeMap:
    """Carve connected passages with iterative randomized depth-first search.

    Dimensions include the outer wall and must be odd and >=5. Every room
    is reachable; start=(1,1), goal=(rows-2,cols-2). This is a grid fixture,
    not a model of a particular physical robot or maze.
    """
    if any(type(v) is not int or v < 5 or v % 2 == 0 for v in (rows, cols)):
        raise ValueError("Maze rows/cols must be odd integers >=5")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    walls = [[True] * cols for _ in range(rows)]
    walls[1][1] = False
    stack = [(1, 1)]
    while stack:
        row, col = stack[-1]
        candidates = [(row + dr, col + dc) for dr, dc in
                      ((-2, 0), (2, 0), (0, -2), (0, 2))
                      if 1 <= row + dr < rows - 1 and 1 <= col + dc < cols - 1
                      and walls[row + dr][col + dc]]
        if not candidates:
            stack.pop()
            continue
        other_row, other_col = rng.choice(candidates)
        walls[(row + other_row) // 2][(col + other_col) // 2] = False
        walls[other_row][other_col] = False
        stack.append((other_row, other_col))
    return MazeMap(tuple(tuple(line) for line in walls), (1, 1), (rows - 2, cols - 2))


def maze_to_ascii(maze: MazeMap) -> str:
    """Serialize a maze to the existing ASCII contract without losing endpoints."""
    if maze.start == maze.goal:
        raise ValueError("ASCII format requires distinct start and goal")
    lines = [["#" if wall else "." for wall in row] for row in maze.walls]
    lines[maze.start[0]][maze.start[1]] = "S"
    lines[maze.goal[0]][maze.goal[1]] = "G"
    return "\n".join("".join(line) for line in lines)
