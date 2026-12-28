"""Unit tests for the Reverse BFS full-map policy baseline."""

from __future__ import annotations

from pathlib import Path

from maze_robot.core.maze import MazeMap
from maze_robot.planning.bfs import shortest_path
from maze_robot.planning.reverse_bfs import (
    build_reverse_bfs_policy,
    choose_action,
    rollout_reverse_bfs,
)

ROOT = Path(__file__).resolve().parents[1]


def _count_turns(path: list[tuple[int, int]]) -> int:
    turns = 0
    for i in range(1, len(path) - 1):
        d1 = (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        d2 = (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        if d1 != d2:
            turns += 1
    return turns


def test_reverse_bfs_6x9_exact_coverage_and_optimality() -> None:
    maze = MazeMap.from_ascii((ROOT / "configs/mazes/physical_6x9.txt").read_text(encoding="utf-8"))
    policy = build_reverse_bfs_policy(maze)
    free_cells = sum(1 for r in range(maze.rows) for c in range(maze.cols) if maze.is_free((r, c)))
    assert len(policy.distances) == free_cells == 35

    route, ok = rollout_reverse_bfs(maze, policy)
    assert ok is True
    assert len(route) - 1 == 23
    assert _count_turns(route) == 7

    bfs_route = shortest_path(maze)
    assert bfs_route is not None
    assert len(route) == len(bfs_route)

    for cell, expected_dist in policy.distances.items():
        cell_route, cell_ok = rollout_reverse_bfs(maze, policy, start=cell)
        assert cell_ok is True
        assert len(cell_route) - 1 == expected_dist


def test_reverse_bfs_30x30_exact_coverage_and_optimality() -> None:
    maze = MazeMap.from_ascii((ROOT / "configs/mazes/complex_30x30.txt").read_text(encoding="utf-8"))
    policy = build_reverse_bfs_policy(maze)
    free_cells = sum(1 for r in range(maze.rows) for c in range(maze.cols) if maze.is_free((r, c)))
    assert len(policy.distances) == free_cells == 393

    route, ok = rollout_reverse_bfs(maze, policy)
    assert ok is True
    assert len(route) - 1 == 90
    assert _count_turns(route) == 22


def test_reverse_bfs_handles_isolated_cell() -> None:
    maze = MazeMap.from_ascii(
        "#####\n"
        "#S#G#\n"
        "#####"
    )
    policy = build_reverse_bfs_policy(maze)
    assert choose_action(policy, maze.start) is None
    assert maze.start not in policy.distances
    route, ok = rollout_reverse_bfs(maze, policy)
    assert ok is False
    assert route == [maze.start]
