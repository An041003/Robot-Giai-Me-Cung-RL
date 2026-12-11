"""Shortest path baseline on a four-connected, unweighted grid."""

from __future__ import annotations

from collections import deque

from maze_robot.core.maze import Action, Cell, MazeMap


def shortest_path(maze: MazeMap, start: Cell | None = None, goal: Cell | None = None) -> list[Cell] | None:
    """Return an inclusive shortest path, or None if the goal is unreachable."""
    start = maze.start if start is None else start
    goal = maze.goal if goal is None else goal
    if not maze.is_free(start) or not maze.is_free(goal):
        raise ValueError("BFS endpoints must be free cells")
    previous: dict[Cell, Cell | None] = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            result: list[Cell] = []
            current: Cell | None = goal
            while current is not None:
                result.append(current)
                current = previous[current]
            return list(reversed(result))
        for action in Action:
            other, collided = maze.move(cell, action)
            if not collided and other not in previous:
                previous[other] = cell
                queue.append(other)
    return None
