"""Unit tests for Dyna-Q with Prioritized Sweeping, Exploring Starts, and pessimistic init."""

from __future__ import annotations

from collections import deque
from pathlib import Path

from maze_robot.core.maze import MazeMap
from maze_robot.integration.closed_loop import ClosedLoopNavigator
from maze_robot.planning.bfs import shortest_path
from maze_robot.rl.checkpoint import load_policy, save_policy
from maze_robot.rl.dyna_q import train_dyna_q_prioritized_sweeping
from maze_robot.rl.qlearning import rollout_greedy
from maze_robot.vision.calibration import CalibrationConfig

ROOT = Path(__file__).resolve().parents[1]


class _NoopTransport:
    def send_timed(self, command) -> None:
        pass

    def stop(self) -> None:
        pass


def _distances_to_goal(maze: MazeMap) -> dict[tuple[int, int], int]:
    dist = {maze.goal: 0}
    queue = deque([maze.goal])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (r + dr, c + dc)
            if maze.is_free(nb) and nb not in dist:
                dist[nb] = dist[(r, c)] + 1
                queue.append(nb)
    return dist


def test_dyna_q_ps_deterministic_same_seed() -> None:
    maze = MazeMap.from_ascii((ROOT / "configs/mazes/physical_6x9.txt").read_text(encoding="utf-8"))
    r1 = train_dyna_q_prioritized_sweeping(maze, episodes=250, seed=42)
    r2 = train_dyna_q_prioritized_sweeping(maze, episodes=250, seed=42)
    assert r1.q_values == r2.q_values
    assert r1.successes == r2.successes
    assert len(r1.history) == 250


def test_dyna_q_ps_full_optimal_coverage_on_15x15() -> None:
    maze = MazeMap.from_ascii((ROOT / "configs/mazes/complex_15x15.txt").read_text(encoding="utf-8"))
    res = train_dyna_q_prioritized_sweeping(maze, episodes=400, seed=42)
    bfs = shortest_path(maze)
    assert bfs is not None
    route, ok = rollout_greedy(maze, res.q_values, max_steps=len(bfs) + 20)
    assert ok
    assert len(route) - 1 == len(bfs) - 1

    dist = _distances_to_goal(maze)
    for cell, expected in dist.items():
        r_cell, ok_cell = rollout_greedy(
            MazeMap(maze.walls, start=cell, goal=maze.goal),
            res.q_values,
            max_steps=expected + 5,
        )
        assert ok_cell, f"Failed from {cell}"
        assert len(r_cell) - 1 == expected, f"Suboptimal from {cell}"


def test_dyna_q_ps_checkpoint_and_navigator_roundtrip(tmp_path: Path) -> None:
    maze = MazeMap.from_ascii((ROOT / "configs/mazes/physical_6x9.txt").read_text(encoding="utf-8"))
    res = train_dyna_q_prioritized_sweeping(maze, episodes=250, seed=7)
    policy_path = tmp_path / "dyna_q_6x9.json"
    save_policy(policy_path, maze, res)
    loaded = load_policy(policy_path, expected_maze=maze)
    assert loaded.training.q_values == res.q_values

    cal = CalibrationConfig(
        image_width=640,
        image_height=480,
        rows=maze.rows,
        cols=maze.cols,
        cell_size_m=0.25,
        corners_uv=((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)),
    )
    nav = ClosedLoopNavigator(
        maze, cal, _NoopTransport(), planner="qlearning", q_values=loaded.training.q_values
    )
    assert nav.planner == "qlearning"
