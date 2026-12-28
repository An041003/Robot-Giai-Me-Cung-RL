"""Reverse BFS policy baseline on a four-connected, unweighted static grid.

One backward BFS pass from the goal fills optimal distance and next-action
lookup entries for every reachable free cell in O(|V|) preprocessing time,
enabling O(1) action selection during closed-loop execution and disturbance
recovery without training.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from maze_robot.core.maze import DELTAS, Action, Cell, MazeMap


@dataclass(frozen=True)
class ReverseBfsPolicy:
    """Exact shortest-path policy table produced by one backward BFS pass."""

    goal: Cell
    distances: dict[Cell, int]
    next_actions: dict[Cell, Action]


def build_reverse_bfs_policy(maze: MazeMap, goal: Cell | None = None) -> ReverseBfsPolicy:
    """Compute optimal goal distances and O(1) action table for all reachable free cells."""
    target = maze.goal if goal is None else goal
    if not maze.is_free(target):
        raise ValueError("Reverse BFS goal must be a free cell")

    distances: dict[Cell, int] = {target: 0}
    next_actions: dict[Cell, Action] = {}
    queue: deque[Cell] = deque([target])

    # Precompute inverse deltas so neighbor -> current maps to the forward Action.
    inverse_actions: list[tuple[int, int, Action]] = [
        (-dr, -dc, action) for action, (dr, dc) in DELTAS.items()
    ]

    while queue:
        cur = queue.popleft()
        cur_dist = distances[cur]
        for rev_dr, rev_dc, forward_action in inverse_actions:
            prev = (cur[0] + rev_dr, cur[1] + rev_dc)
            if maze.is_free(prev) and prev not in distances:
                distances[prev] = cur_dist + 1
                next_actions[prev] = forward_action
                queue.append(prev)

    return ReverseBfsPolicy(goal=target, distances=distances, next_actions=next_actions)


def choose_action(policy: ReverseBfsPolicy, cell: Cell) -> Action | None:
    """O(1) deterministic action lookup from the precomputed Reverse BFS table."""
    return policy.next_actions.get(cell)


def rollout_reverse_bfs(
    maze: MazeMap,
    policy: ReverseBfsPolicy,
    start: Cell | None = None,
    max_steps: int | None = None,
) -> tuple[list[Cell], bool]:
    """Follow the precomputed Reverse BFS policy from start to goal."""
    cur = maze.start if start is None else start
    if not maze.is_free(cur):
        raise ValueError("Rollout start must be a free cell")
    limit = maze.rows * maze.cols if max_steps is None else max_steps
    path: list[Cell] = [cur]
    if cur == policy.goal:
        return path, True
    for _ in range(limit):
        action = choose_action(policy, cur)
        if action is None:
            return path, False
        nxt, collided = maze.move(cur, action)
        if collided:
            return path, False
        cur = nxt
        path.append(cur)
        if cur == policy.goal:
            return path, True
    return path, False
