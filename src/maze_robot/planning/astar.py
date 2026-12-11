"""A* baseline with Manhattan heuristic for 4-connected unit-cost mazes."""
from __future__ import annotations

import heapq
from itertools import count

from maze_robot.core.maze import Action, Cell, MazeMap


def astar_path(maze: MazeMap, start: Cell | None = None, goal: Cell | None = None) -> list[Cell] | None:
    start = maze.start if start is None else start
    goal = maze.goal if goal is None else goal
    if not maze.is_free(start) or not maze.is_free(goal):
        raise ValueError("A* endpoints must be free")
    def heuristic(cell: Cell) -> int:
        return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])

    order = count()
    queue = [(heuristic(start), 0, next(order), start)]
    dist = {start: 0}
    previous: dict[Cell, Cell | None] = {start: None}
    while queue:
        _, score, _, cell = heapq.heappop(queue)
        if score != dist[cell]:
            continue
        if cell == goal:
            route: list[Cell] = []
            node: Cell | None = goal
            while node is not None:
                route.append(node)
                node = previous[node]
            return route[::-1]
        for action in Action:
            neighbor, collided = maze.move(cell, action)
            if collided:
                continue
            tentative = score + 1
            if tentative < dist.get(neighbor, float("inf")):
                dist[neighbor] = tentative
                previous[neighbor] = cell
                heapq.heappush(queue, (tentative + heuristic(neighbor), tentative, next(order), neighbor))
    return None
