"""High-complexity maze benchmark up to 100x100 (offline, never touches hardware).

Group 1: Algorithm scalability & full-cell coverage across 21 maze milestones
         (5x5 -> 100x100), 3 seeds (7, 42, 123), and 5 methods (BFS, A*,
         Q-Learning, Q-Learning+ES, Dyna-Q+PS) = 315 evaluations.
Group 2: Continuous kinematic Open-loop vs. Closed-loop (Dyna-Q+PS + ArUco + Digital ROI)
         across 17 large milestones (11x11 -> 100x100) under 4 disturbance conditions
         and 3 seeds (408 trials).
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from maze_robot.app.hil_eval import CONDITIONS, _ArenaTransport, _open_loop_schedule
from maze_robot.core.maze import Action, Cell, MazeMap, step_maze
from maze_robot.integration.closed_loop import ClosedLoopConfig, ClosedLoopNavigator
from maze_robot.integration.virtual_arena import ArenaDisplayConfig, VirtualArenaEngine
from maze_robot.planning.astar import astar_path
from maze_robot.planning.bfs import shortest_path
from maze_robot.rl.checkpoint import maze_id, save_policy
from maze_robot.rl.dyna_q import train_dyna_q_prioritized_sweeping
from maze_robot.rl.qlearning import rollout_greedy, train_q_learning
from maze_robot.sim.generation import generate_maze, maze_to_ascii
from maze_robot.sim.kinematics import KinematicConfig, cell_center_world
from maze_robot.vision.calibration import (
    DEFAULT_ROBOT_MARKER_ID,
    _paste_rotated_marker,
    calibrate_from_corner_markers,
    marker_to_world_pose,
    render_calibrated_scene,
)
from maze_robot.vision.roi import FrameGeometry, detect_packet_markers, robot_roi

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts/large_maze_eval"
SEEDS = (7, 42, 123)

ALGO_SPECS: list[dict[str, Any]] = [
    {"label": "5x5", "path": "artifacts/thesis_eval/control_maze_5.txt",
     "episodes": 2500, "max_steps": 150, "gamma": 0.95, "decay": 0.995, "dyna_eps": 200, "save": None},
    {"label": "6x9", "path": "configs/mazes/physical_6x9.txt",
     "episodes": 4000, "max_steps": 250, "gamma": 0.95, "decay": 0.995, "dyna_eps": 250, "save": None},
    {"label": "7x7", "path": "artifacts/thesis_eval/control_maze_7.txt",
     "episodes": 3500, "max_steps": 220, "gamma": 0.95, "decay": 0.995, "dyna_eps": 200, "save": None},
    {"label": "9x9", "path": "configs/mazes/physical_9x9.txt",
     "episodes": 5000, "max_steps": 324, "gamma": 0.95, "decay": 0.995, "dyna_eps": 300, "save": None},
    {"label": "11x11", "path": "configs/mazes/complex_11x11.txt",
     "episodes": 5000, "max_steps": 350, "gamma": 0.96, "decay": 0.996, "dyna_eps": 300, "save": None},
    {"label": "13x13", "path": "configs/mazes/complex_13x13.txt",
     "episodes": 6000, "max_steps": 400, "gamma": 0.97, "decay": 0.997, "dyna_eps": 350, "save": None},
    {"label": "15x15", "path": "configs/mazes/complex_15x15.txt",
     "episodes": 8000, "max_steps": 450, "gamma": 0.98, "decay": 0.998, "dyna_eps": 400, "save": None},
    {"label": "17x17", "path": "configs/mazes/complex_17x17.txt",
     "episodes": 8000, "max_steps": 550, "gamma": 0.985, "decay": 0.9985, "dyna_eps": 450, "save": None},
    {"label": "19x19", "path": "configs/mazes/complex_19x19.txt",
     "episodes": 8500, "max_steps": 650, "gamma": 0.99, "decay": 0.999, "dyna_eps": 500, "save": None},
    {"label": "21x21", "path": "configs/mazes/complex_21x21.txt",
     "episodes": 9000, "max_steps": 700, "gamma": 0.99, "decay": 0.999, "dyna_eps": 600,
     "save": "artifacts/policies/complex_21x21.json"},
    {"label": "25x25", "path": "configs/mazes/complex_25x25.txt",
     "episodes": 12000, "max_steps": 950, "gamma": 0.99, "decay": 0.9993, "dyna_eps": 800,
     "save": "artifacts/policies/complex_25x25.json"},
    {"label": "30x30", "path": "configs/mazes/complex_30x30.txt",
     "episodes": 16000, "max_steps": 1200, "gamma": 0.99, "decay": 0.9995, "dyna_eps": 1000,
     "save": "artifacts/policies/complex_30x30.json"},
    {"label": "35x35", "path": "configs/mazes/complex_35x35.txt",
     "episodes": 22000, "max_steps": 1200, "gamma": 0.995, "decay": 0.9996, "dyna_eps": 1200, "save": None},
    {"label": "40x40", "path": "configs/mazes/complex_40x40.txt",
     "episodes": 26000, "max_steps": 1400, "gamma": 0.995, "decay": 0.99965, "dyna_eps": 1500,
     "save": "artifacts/policies/complex_40x40.json"},
    {"label": "45x45", "path": "configs/mazes/complex_45x45.txt",
     "episodes": 42000, "max_steps": 1800, "gamma": 0.995, "decay": 0.99975, "dyna_eps": 1800, "save": None},
    {"label": "50x50", "path": "configs/mazes/complex_50x50.txt",
     "episodes": 45000, "max_steps": 2200, "gamma": 0.996, "decay": 0.9998, "dyna_eps": 2000,
     "save": "artifacts/policies/complex_50x50.json"},
    {"label": "60x60", "path": "configs/mazes/complex_60x60.txt",
     "episodes": 20000, "max_steps": 1500, "gamma": 0.996, "decay": 0.9997, "dyna_eps": 2800,
     "save": "artifacts/policies/complex_60x60.json"},
    {"label": "70x70", "path": "configs/mazes/complex_70x70.txt",
     "episodes": 20000, "max_steps": 1500, "gamma": 0.996, "decay": 0.9997, "dyna_eps": 3800, "save": None},
    {"label": "80x80", "path": "configs/mazes/complex_80x80.txt",
     "episodes": 20000, "max_steps": 1500, "gamma": 0.996, "decay": 0.9997, "dyna_eps": 5000,
     "save": "artifacts/policies/complex_80x80.json"},
    {"label": "90x90", "path": "configs/mazes/complex_90x90.txt",
     "episodes": 20000, "max_steps": 1500, "gamma": 0.996, "decay": 0.9997, "dyna_eps": 6200, "save": None},
    {"label": "100x100", "path": "configs/mazes/complex_100x100.txt",
     "episodes": 20000, "max_steps": 1500, "gamma": 0.996, "decay": 0.9997, "dyna_eps": 7500,
     "save": "artifacts/policies/complex_100x100.json"},
]

LARGE_CONTROL_SPECS: list[dict[str, Any]] = [
    {"label": "11x11", "path": "configs/mazes/complex_11x11.txt",
     "cell_pixels": 56, "robot_marker_px": 64, "border_pixels": 160,
     "max_commands": 600, "max_sim_time_s": 260.0, "max_steps": 350},
    {"label": "13x13", "path": "configs/mazes/complex_13x13.txt",
     "cell_pixels": 52, "robot_marker_px": 64, "border_pixels": 160,
     "max_commands": 700, "max_sim_time_s": 320.0, "max_steps": 400},
    {"label": "15x15", "path": "configs/mazes/complex_15x15.txt",
     "cell_pixels": 48, "robot_marker_px": 64, "border_pixels": 160,
     "max_commands": 900, "max_sim_time_s": 400.0, "max_steps": 450},
    {"label": "17x17", "path": "configs/mazes/complex_17x17.txt",
     "cell_pixels": 46, "robot_marker_px": 64, "border_pixels": 160,
     "max_commands": 1100, "max_sim_time_s": 500.0, "max_steps": 550},
    {"label": "19x19", "path": "configs/mazes/complex_19x19.txt",
     "cell_pixels": 44, "robot_marker_px": 64, "border_pixels": 160,
     "max_commands": 1250, "max_sim_time_s": 580.0, "max_steps": 650},
    {"label": "21x21", "path": "configs/mazes/complex_21x21.txt",
     "cell_pixels": 44, "robot_marker_px": 64, "border_pixels": 160,
     "max_commands": 1400, "max_sim_time_s": 650.0, "max_steps": 700},
    {"label": "25x25", "path": "configs/mazes/complex_25x25.txt",
     "cell_pixels": 42, "robot_marker_px": 68, "border_pixels": 160,
     "max_commands": 1800, "max_sim_time_s": 850.0, "max_steps": 950},
    {"label": "30x30", "path": "configs/mazes/complex_30x30.txt",
     "cell_pixels": 40, "robot_marker_px": 72, "border_pixels": 160,
     "max_commands": 2200, "max_sim_time_s": 1000.0, "max_steps": 1200},
    {"label": "35x35", "path": "configs/mazes/complex_35x35.txt",
     "cell_pixels": 38, "robot_marker_px": 64, "border_pixels": 180,
     "max_commands": 2800, "max_sim_time_s": 1300.0, "max_steps": 1200},
    {"label": "40x40", "path": "configs/mazes/complex_40x40.txt",
     "cell_pixels": 38, "robot_marker_px": 64, "border_pixels": 180,
     "max_commands": 3200, "max_sim_time_s": 1500.0, "max_steps": 1400},
    {"label": "45x45", "path": "configs/mazes/complex_45x45.txt",
     "cell_pixels": 36, "robot_marker_px": 64, "border_pixels": 180,
     "max_commands": 3800, "max_sim_time_s": 1800.0, "max_steps": 1800},
    {"label": "50x50", "path": "configs/mazes/complex_50x50.txt",
     "cell_pixels": 36, "robot_marker_px": 64, "border_pixels": 180,
     "max_commands": 4500, "max_sim_time_s": 2200.0, "max_steps": 2200},
    {"label": "60x60", "path": "configs/mazes/complex_60x60.txt",
     "cell_pixels": 32, "robot_marker_px": 60, "border_pixels": 180,
     "max_commands": 5500, "max_sim_time_s": 2600.0, "max_steps": 1500},
    {"label": "70x70", "path": "configs/mazes/complex_70x70.txt",
     "cell_pixels": 32, "robot_marker_px": 60, "border_pixels": 180,
     "max_commands": 6500, "max_sim_time_s": 3000.0, "max_steps": 1600},
    {"label": "80x80", "path": "configs/mazes/complex_80x80.txt",
     "cell_pixels": 32, "robot_marker_px": 60, "border_pixels": 180,
     "max_commands": 9500, "max_sim_time_s": 4200.0, "max_steps": 2000},
    {"label": "90x90", "path": "configs/mazes/complex_90x90.txt",
     "cell_pixels": 32, "robot_marker_px": 60, "border_pixels": 180,
     "max_commands": 11000, "max_sim_time_s": 4800.0, "max_steps": 2200},
    {"label": "100x100", "path": "configs/mazes/complex_100x100.txt",
     "cell_pixels": 32, "robot_marker_px": 60, "border_pixels": 180,
     "max_commands": 12500, "max_sim_time_s": 5400.0, "max_steps": 2500},
]

INTERMEDIATE_SEED11_SIZES = (11, 13, 17, 19, 21, 25)
ULTRA_SEED6_SIZES = (35, 40, 45, 50)
MEGA_SEED23_SIZES = (60, 70, 80, 90, 100)
GROUP1_MAX_WORKERS = 8
RL_METHODS = ("Q-Learning", "Q-Learning+ES", "Dyna-Q+PS")


def generate_any_size_maze(size: int, seed: int) -> MazeMap:
    """Generate odd mazes directly, or even mazes padded identically to complex_30x30."""
    if size % 2 == 1:
        return generate_maze(rows=size, cols=size, seed=seed)
    base = generate_maze(rows=size - 1, cols=size - 1, seed=seed)
    walls = [list(row) + [True] for row in base.walls]
    walls.append([True] * size)
    walls[size - 3][size - 2] = False
    walls[size - 2][size - 2] = False
    return MazeMap(tuple(tuple(r) for r in walls), base.start, (size - 2, size - 2))


def _wilson_ci(successes: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = 1.96
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _evaluate_all_cells(maze: MazeMap, q_values: dict, max_steps: int) -> tuple[float, float, int, int]:
    """O(V) exact full-map coverage & optimality check using one reverse BFS + memoized greedy graph."""
    dist: dict[Cell, int] = {maze.goal: 0}
    queue: deque[Cell] = deque([maze.goal])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (r + dr, c + dc)
            if maze.is_free(nb) and nb not in dist:
                dist[nb] = dist[(r, c)] + 1
                queue.append(nb)

    actions = tuple(Action)
    # Precompute deterministic greedy next cell matching rollout_greedy tie-breaking
    next_cell: dict[Cell, Cell] = {}
    for cell in dist:
        if cell == maze.goal:
            continue
        best_action = max(actions, key=lambda a: q_values.get((cell, a), 0.0))
        next_cell[cell] = step_maze(maze, cell, best_action, 0, max_steps=max_steps).position

    steps_to_goal: dict[Cell, int | None] = {maze.goal: 0}
    for cell in dist:
        if cell in steps_to_goal:
            continue
        trail: list[Cell] = []
        trail_idx: dict[Cell, int] = {}
        cur = cell
        while cur not in steps_to_goal and cur not in trail_idx:
            trail_idx[cur] = len(trail)
            trail.append(cur)
            nxt = next_cell[cur]
            if nxt == cur:
                break
            cur = nxt
        if cur in steps_to_goal and steps_to_goal[cur] is not None:
            base = steps_to_goal[cur]
            for offset, node in enumerate(reversed(trail), 1):
                steps_to_goal[node] = base + offset
        else:
            for node in trail:
                steps_to_goal[node] = None

    reached = 0
    optimal = 0
    for cell, bfs_len in dist.items():
        stg = steps_to_goal.get(cell)
        if stg is not None and stg <= max_steps:
            reached += 1
            if stg == bfs_len:
                optimal += 1
    total = len(dist)
    return 100.0 * reached / total, 100.0 * optimal / total, reached, total


def _count_turns(path: list[Cell]) -> int:
    if len(path) < 3:
        return 0
    turns = 0
    for i in range(1, len(path) - 1):
        d1 = (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        d2 = (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        if d1 != d2:
            turns += 1
    return turns


def _train_and_eval_q_job(
    spec: dict[str, Any],
    method_name: str,
    seed: int,
) -> tuple[tuple[str, str, int], dict[str, Any], dict | None]:
    """Top-level picklable worker for parallel Group 1 RL jobs (Q-Learning, +ES, Dyna-Q+PS)."""
    maze = MazeMap.from_ascii((ROOT / spec["path"]).read_text(encoding="utf-8"))
    bfs_route = shortest_path(maze)
    assert bfs_route is not None, f"Unsolvable maze: {spec['path']}"
    bfs_steps = len(bfs_route) - 1
    bfs_turns = _count_turns(bfs_route)

    t0 = time.perf_counter()
    if method_name == "Dyna-Q+PS":
        episodes = spec["dyna_eps"]
        res = train_dyna_q_prioritized_sweeping(
            maze,
            episodes=episodes,
            seed=seed,
            max_steps=16,
            alpha=0.9,
            gamma=0.999,
            planning_steps=12,
            theta=1e-4,
            q_init=-2000.0,
        )
        eval_cap = max(spec["max_steps"], bfs_steps + 200)
    else:
        episodes = spec["episodes"]
        res = train_q_learning(
            maze,
            episodes=episodes,
            seed=seed,
            max_steps=spec["max_steps"],
            gamma=spec["gamma"],
            epsilon_decay=spec["decay"],
            exploring_starts=(method_name == "Q-Learning+ES"),
        )
        eval_cap = spec["max_steps"]
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    route, ok = rollout_greedy(maze, res.q_values, max_steps=eval_cap)
    eval_ms = (time.perf_counter() - t1) * 1000.0
    eff = (bfs_steps / (len(route) - 1)) if ok and len(route) > 1 else 0.0
    cov_pct, opt_pct, reached, total_free = _evaluate_all_cells(maze, res.q_values, eval_cap)

    keep_q = None
    if method_name == "Dyna-Q+PS" and seed == 42:
        if spec["save"]:
            save_policy(ROOT / spec["save"], maze, res)
        keep_q = res.q_values

    row = {
        "shape": spec["label"], "rows": maze.rows, "cols": maze.cols,
        "free_cells": total_free, "bfs_steps": bfs_steps, "bfs_turns": bfs_turns,
        "method": method_name, "seed": seed, "episodes": episodes,
        "max_steps": eval_cap, "gamma": res.config.gamma if res.config else spec["gamma"],
        "start_success": ok, "start_efficiency": round(eff, 4),
        "coverage_cells": f"{reached}/{total_free}", "coverage_pct": round(cov_pct, 2),
        "optimal_all_pct": round(opt_pct, 2), "train_s": round(train_s, 4),
        "eval_ms": round(eval_ms, 4),
    }
    return (spec["label"], method_name, seed), row, keep_q


def run_group1_algorithms() -> tuple[list[dict], list[dict], dict[str, dict]]:
    print(
        f"=== GROUP 1: ALGORITHM SCALABILITY ({len(ALGO_SPECS)} MILESTONES: 5x5 -> 100x100, "
        f"{len(ALGO_SPECS) * 5 * len(SEEDS)} EVALS, {GROUP1_MAX_WORKERS} workers) ===",
        flush=True,
    )
    rows: list[dict] = []
    agg: list[dict] = []
    policies_for_group2: dict[str, dict] = {}
    meta_by_label: dict[str, tuple[MazeMap, int, int, int]] = {}

    for spec in ALGO_SPECS:
        maze = MazeMap.from_ascii((ROOT / spec["path"]).read_text(encoding="utf-8"))
        bfs_route = shortest_path(maze)
        assert bfs_route is not None, f"Unsolvable maze: {spec['path']}"
        bfs_steps = len(bfs_route) - 1
        bfs_turns = _count_turns(bfs_route)
        free_cells = sum(1 for r in range(maze.rows) for c in range(maze.cols) if maze.is_free((r, c)))
        meta_by_label[spec["label"]] = (maze, free_cells, bfs_steps, bfs_turns)

    # Submit largest RL jobs first so parallel workers stay saturated without tail drag
    q_results: dict[tuple[str, str, int], dict[str, Any]] = {}
    jobs = [
        (spec, method_name, seed)
        for spec in reversed(ALGO_SPECS)
        for method_name in RL_METHODS
        for seed in SEEDS
    ]
    t_g1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=GROUP1_MAX_WORKERS) as pool:
        futures = [
            pool.submit(_train_and_eval_q_job, spec, method_name, seed)
            for spec, method_name, seed in jobs
        ]
        done_cnt = 0
        for fut in futures:
            key, row, keep_q = fut.result()
            q_results[key] = row
            if keep_q is not None:
                policies_for_group2[key[0]] = keep_q
            done_cnt += 1
            if done_cnt % 18 == 0 or done_cnt == len(futures):
                print(
                    f"  [Group 1 progress] {done_cnt}/{len(futures)} RL jobs done "
                    f"({time.perf_counter() - t_g1:.1f}s elapsed)",
                    flush=True,
                )

    # Assemble deterministic rows and aggregates in milestone order
    for spec in ALGO_SPECS:
        label = spec["label"]
        maze, free_cells, bfs_steps, bfs_turns = meta_by_label[label]

        # Deterministic BFS & A* timings across 3 repeats for parity
        for algo_name, fn in (("BFS", shortest_path), ("A*", astar_path)):
            eval_ms_list = []
            for seed in SEEDS:
                t0 = time.perf_counter()
                path = fn(maze)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert path is not None and len(path) - 1 == bfs_steps
                eval_ms_list.append(dt_ms)
                rows.append({
                    "shape": label, "rows": maze.rows, "cols": maze.cols,
                    "free_cells": free_cells, "bfs_steps": bfs_steps, "bfs_turns": bfs_turns,
                    "method": algo_name, "seed": seed, "episodes": 0, "max_steps": spec["max_steps"],
                    "gamma": 0.0, "start_success": True, "start_efficiency": 1.0,
                    "coverage_cells": f"{free_cells}/{free_cells}", "coverage_pct": 100.0,
                    "optimal_all_pct": 100.0, "train_s": 0.0, "eval_ms": round(dt_ms, 4),
                })
            agg.append({
                "shape": label, "rows": maze.rows, "cols": maze.cols,
                "free_cells": free_cells, "bfs_steps": bfs_steps, "bfs_turns": bfs_turns,
                "method": algo_name, "episodes": 0, "start_success": "3/3",
                "mean_efficiency": 1.0, "mean_coverage_pct": 100.0, "sd_coverage_pct": 0.0,
                "mean_optimal_all_pct": 100.0, "mean_train_s": 0.0,
                "mean_eval_ms": round(statistics.mean(eval_ms_list), 4),
            })

        # Q-Learning standard vs. Exploring Starts vs. Dyna-Q+PS
        for method_name in RL_METHODS:
            sub_rows = [q_results[(label, method_name, seed)] for seed in SEEDS]
            rows.extend(sub_rows)
            covs = [r["coverage_pct"] for r in sub_rows]
            opts = [r["optimal_all_pct"] for r in sub_rows]
            train_ts = [r["train_s"] for r in sub_rows]
            eval_ms_list = [r["eval_ms"] for r in sub_rows]
            start_oks = [int(r["start_success"]) for r in sub_rows]
            effs = [r["start_efficiency"] for r in sub_rows]
            agg.append({
                "shape": label, "rows": maze.rows, "cols": maze.cols,
                "free_cells": free_cells, "bfs_steps": bfs_steps, "bfs_turns": bfs_turns,
                "method": method_name, "episodes": sub_rows[0]["episodes"],
                "start_success": f"{sum(start_oks)}/{len(SEEDS)}",
                "mean_efficiency": round(statistics.mean(effs), 4),
                "mean_coverage_pct": round(statistics.mean(covs), 2),
                "sd_coverage_pct": round(statistics.stdev(covs), 2),
                "mean_optimal_all_pct": round(statistics.mean(opts), 2),
                "mean_train_s": round(statistics.mean(train_ts), 4),
                "mean_eval_ms": round(statistics.mean(eval_ms_list), 4),
            })
            print(
                f"  {label:7s} | {method_name:13s} | start={sum(start_oks)}/3 "
                f"cov={statistics.mean(covs):6.2f}% (±{statistics.stdev(covs):.2f}) "
                f"opt={statistics.mean(opts):6.2f}% | train={statistics.mean(train_ts):6.2f}s "
                f"eval={statistics.mean(eval_ms_list):.3f}ms",
                flush=True,
            )

    return rows, agg, policies_for_group2


def run_single_large_trial(
    maze: MazeMap,
    q_values: dict,
    spec: dict[str, Any],
    *,
    condition: str,
    seed: int,
    mode: str,
    keep_trajectory: bool = False,
) -> tuple[dict, list[tuple[float, float]]]:
    cfg = {
        "training": {"max_steps": spec["max_steps"]},
        "kinematics": {
            "cell_size_m": 0.25, "robot_radius_m": 0.06,
            "max_linear_speed_mps": 0.28, "max_angular_speed_rps": 2.4,
        },
        "control": {
            "position_tolerance_m": 0.035, "heading_tolerance_rad": 0.22,
            "max_pose_age_s": 0.5, "max_missing_frames": 12, "confirm_frames": 2,
            "max_commands": spec["max_commands"], "min_pulse_s": 0.08, "max_pulse_s": 0.35,
            "settle_time_s": 0.12, "forward_speed_ratio": 0.45, "turn_speed_ratio": 0.40,
            "linear_speed_estimate_mps": 0.28, "angular_speed_estimate_rps": 2.4,
        },
        "max_sim_time_s": spec["max_sim_time_s"],
        "sim_dt_s": 0.02,
        "push_time_s": 5.0, "push_dx_m": 0.025, "push_dtheta_rad": 0.9,
        "occlusion_start_s": 8.0, "occlusion_end_s": 8.8,
    }
    route, policy_success = rollout_greedy(maze, q_values, max_steps=spec["max_steps"])
    kin = KinematicConfig(
        **cfg["kinematics"],
        seed=seed,
        linear_noise_std=0.0 if condition == "clean" else 0.08,
        angular_noise_std=0.0 if condition == "clean" else 0.06,
        heading_drift_rad_per_m=0.0 if condition == "clean" else 0.30,
    )
    disp = ArenaDisplayConfig(
        cell_pixels=spec["cell_pixels"],
        robot_marker_px=spec["robot_marker_px"],
        border_pixels=spec["border_pixels"],
    )
    engine = VirtualArenaEngine(maze, kinematic_config=kin, display_config=disp)
    transport = _ArenaTransport(engine)
    ctrl = ClosedLoopConfig(**cfg["control"])
    frame0, _ = engine.render_frame(show_hud=False)
    cal = calibrate_from_corner_markers(
        frame0, rows=maze.rows, cols=maze.cols,
        cell_size_m=kin.cell_size_m, board_margin_m=engine.board_margin_m,
    )
    # Cache static maze + corner ArUco background with zero-copy dirty-patch restore
    bg_raw, _ = render_calibrated_scene(
        maze,
        cell_size_m=kin.cell_size_m,
        cell_pixels=disp.cell_pixels,
        border_pixels=disp.border_pixels,
        corner_marker_px=disp.corner_marker_px,
        robot_marker_px=disp.robot_marker_px,
        board_margin_m=engine.board_margin_m,
        corner_marker_ids=disp.corner_marker_ids,
        robot_marker_id=disp.robot_marker_id,
        robot_world_pose=None,
        show_start_goal_hints=True,
    )
    bg_scaled = np.clip(bg_raw.astype(np.float32) * disp.anti_glare_scale, 0, 255).astype(np.uint8)
    work_raw = bg_raw.copy()
    work_out = bg_scaled.copy()
    prev_box: tuple[int, int, int, int] | None = None

    def fast_render_robot_frame() -> np.ndarray:
        nonlocal prev_box
        if prev_box is not None:
            px0, py0, px1, py1 = prev_box
            work_raw[py0:py1, px0:px1] = bg_raw[py0:py1, px0:px1]
            work_out[py0:py1, px0:px1] = bg_scaled[py0:py1, px0:px1]
        st = engine.state_dict()
        u_px = disp.border_pixels + (st["x_m"] / kin.cell_size_m) * disp.cell_pixels
        v_px = disp.border_pixels + (maze.rows - st["y_m"] / kin.cell_size_m) * disp.cell_pixels
        half = int(disp.robot_marker_px * 1.6) + 24
        x0 = max(0, int(u_px) - half)
        x1 = min(work_raw.shape[1], int(u_px) + half)
        y0 = max(0, int(v_px) - half)
        y1 = min(work_raw.shape[0], int(v_px) + half)
        _paste_rotated_marker(
            work_raw,
            marker_id=disp.robot_marker_id,
            center_uv=(u_px, v_px),
            size_px=disp.robot_marker_px,
            theta_world_rad=st["theta_rad"],
        )
        work_out[y0:y1, x0:x1] = np.clip(
            work_raw[y0:y1, x0:x1].astype(np.float32) * disp.anti_glare_scale, 0, 255
        ).astype(np.uint8)
        prev_box = (x0, y0, x1, y1)
        return work_out

    # Sanity-check exact pixel parity with VirtualArenaEngine.render_frame once at start
    assert np.array_equal(fast_render_robot_frame(), frame0), "Cached renderer must match engine.render_frame"
    nav = ClosedLoopNavigator(maze, cal, transport, config=ctrl, planner="qlearning", q_values=q_values)

    sim_time = 0.0
    push_applied = False
    commands_sent = 0
    traversed: list[Cell] = [maze.start]
    traj_xy: list[tuple[float, float]] = []
    roi_hint: dict | None = None
    roi_count = 0
    full_count = 0
    roi_ms_list: list[float] = []
    full_ms_list: list[float] = []
    occluded_frames = 0
    terminal = False
    reason = "policy_failure" if not policy_success else "time_limit"
    step_idx = 0

    def sample() -> None:
        st = engine.state_dict()
        cell = tuple(st["current_cell"]) if st["current_cell"] else None
        if cell is not None and cell != traversed[-1]:
            traversed.append(cell)
        if keep_trajectory:
            traj_xy.append((st["x_m"], st["y_m"]))

    def advance(duration: float) -> None:
        nonlocal sim_time, push_applied
        remaining = min(duration, cfg["max_sim_time_s"] - sim_time)
        while remaining > 1e-9:
            dt = min(cfg["sim_dt_s"], remaining)
            engine.step(dt)
            sim_time += dt
            remaining -= dt
            if (condition in ("slip_drift_push", "occlusion_push") and not push_applied
                    and sim_time + 1e-8 >= cfg["push_time_s"]):
                engine.disturb(dx_m=cfg["push_dx_m"], dtheta_rad=cfg["push_dtheta_rad"])
                push_applied = True
        sample()

    sample()
    t_wall0 = time.perf_counter()
    if policy_success:
        if mode == "open":
            for command in _open_loop_schedule(route, cfg):
                if sim_time >= cfg["max_sim_time_s"] or commands_sent >= ctrl.max_commands:
                    reason = "time_limit" if sim_time >= cfg["max_sim_time_s"] else "command_budget_exceeded"
                    break
                transport.send_timed(command)
                commands_sent += 1
                advance(round(command.duration_s * 1000) / 1000 + ctrl.settle_time_s)
            else:
                reason = "schedule_exhausted"
        else:
            while sim_time < cfg["max_sim_time_s"]:
                frame = fast_render_robot_frame()
                occluded = (
                    condition == "occlusion_push"
                    and cfg["occlusion_start_s"] <= sim_time < cfg["occlusion_end_s"]
                )
                if occluded:
                    occluded_frames += 1

                # Digital ROI tracking: crop native pixels around last marker pose
                # Periodic full-frame refresh every 100 steps (~98-99% ROI, matching Phone HIL)
                use_roi = (roi_hint is not None) and (step_idx % 100 != 0)
                if occluded:
                    if use_roi:
                        assert roi_hint is not None
                        x0, y0, w, h = roi_hint["x"], roi_hint["y"], roi_hint["width"], roi_hint["height"]
                        packet_img = np.full((h, w, 3), 240, dtype=np.uint8)
                        geom = FrameGeometry(frame.shape[1], frame.shape[0], x0, y0)
                    else:
                        packet_img = np.full_like(frame, 240)
                        geom = FrameGeometry(frame.shape[1], frame.shape[0])
                elif use_roi:
                    assert roi_hint is not None
                    x0, y0, w, h = roi_hint["x"], roi_hint["y"], roi_hint["width"], roi_hint["height"]
                    packet_img = frame[y0:y0 + h, x0:x0 + w]
                    geom = FrameGeometry(frame.shape[1], frame.shape[0], x0, y0)
                else:
                    packet_img = frame
                    geom = FrameGeometry(frame.shape[1], frame.shape[0])

                td0 = time.perf_counter()
                markers = detect_packet_markers(packet_img, geom, aruco_dict_name=cal.aruco_dict_name)
                td_ms = (time.perf_counter() - td0) * 1000.0
                if use_roi:
                    roi_count += 1
                    roi_ms_list.append(td_ms)
                else:
                    full_count += 1
                    full_ms_list.append(td_ms)

                robot_marker = markers.get(DEFAULT_ROBOT_MARKER_ID)
                # Automatic full-frame fallback when ROI misses the robot marker
                if use_roi and robot_marker is None:
                    tf0 = time.perf_counter()
                    full_img = np.full_like(frame, 240) if occluded else frame
                    markers = detect_packet_markers(
                        full_img, FrameGeometry(frame.shape[1], frame.shape[0]),
                        aruco_dict_name=cal.aruco_dict_name,
                    )
                    full_ms_list.append((time.perf_counter() - tf0) * 1000.0)
                    full_count += 1
                    robot_marker = markers.get(DEFAULT_ROBOT_MARKER_ID)

                estimate = (
                    marker_to_world_pose(robot_marker, cal, age_seconds=0.0, timestamp_s=sim_time)
                    if robot_marker is not None else None
                )
                tel = nav.process_pose(
                    estimate, now_s=sim_time,
                    markers_found=tuple(sorted(markers.keys())),
                    latency_ms=td_ms, auto_actuate=True,
                )
                roi_hint = (
                    robot_roi(robot_marker, (frame.shape[1], frame.shape[0]), size=320)
                    if robot_marker is not None else None
                )
                reason = tel.reason
                step_idx += 1
                if tel.state in ("GOAL_REACHED", "FAILED", "EMERGENCY_STOPPED"):
                    terminal = tel.state == "GOAL_REACHED"
                    break
                advance(max(0.08, tel.duration_s + ctrl.settle_time_s + 0.002))
            commands_sent = nav.commands_sent
    transport.stop()
    wall_s = time.perf_counter() - t_wall0

    final = engine.state_dict()
    gx, gy = cell_center_world(maze, maze.goal, kin.cell_size_m)
    final_err_cm = math.hypot(final["x_m"] - gx, final["y_m"] - gy) * 100.0
    success = (
        final_err_cm <= ctrl.position_tolerance_m * 100.0
        and policy_success
        and (terminal if mode == "closed" else reason == "schedule_exhausted")
    )
    shortest_steps = len(shortest_path(maze)) - 1
    grid_steps = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in pairwise(traversed))
    total_det = roi_count + full_count
    row = {
        "maze_id": maze_id(maze), "size": spec["label"], "condition": condition,
        "noise_seed": seed, "mode": mode, "success": success,
        "reason": "goal_reached" if success else ("false_goal_confirmation" if terminal else reason),
        "wall_collisions": final["wall_collisions"],
        "grid_steps": grid_steps, "shortest_steps": shortest_steps,
        "path_efficiency": round(shortest_steps / grid_steps, 4) if (success and grid_steps) else None,
        "commands_sent": commands_sent,
        "recoveries": nav.recoveries if mode == "closed" else 0,
        "occluded_frames": occluded_frames,
        "final_distance_to_goal_cm": round(final_err_cm, 4),
        "elapsed_sim_s": round(sim_time, 3),
        "wall_clock_s": round(wall_s, 3),
        "frame_w": int(frame0.shape[1]),
        "frame_h": int(frame0.shape[0]),
        "roi_pct": round(100.0 * roi_count / total_det, 2) if total_det else 0.0,
        "roi_detect_ms": round(statistics.mean(roi_ms_list), 3) if roi_ms_list else None,
        "full_detect_ms": round(statistics.mean(full_ms_list), 3) if full_ms_list else None,
    }
    return row, traj_xy


def run_group2_control(policies: dict[str, dict]) -> tuple[list[dict], list[dict], list[dict], dict[str, list[tuple[float, float]]]]:
    print(
        f"=== GROUP 2: LARGE MAZE CONTROL ({len(LARGE_CONTROL_SPECS)} MILESTONES: 11x11 -> 100x100, "
        f"{len(LARGE_CONTROL_SPECS) * len(CONDITIONS) * len(SEEDS) * 2} TRIALS) ===",
        flush=True,
    )
    rows: list[dict] = []
    trajectories: dict[str, list[tuple[float, float]]] = {}

    for spec in LARGE_CONTROL_SPECS:
        label = spec["label"]
        maze = MazeMap.from_ascii((ROOT / spec["path"]).read_text(encoding="utf-8"))
        q_values = policies[label]
        for condition in CONDITIONS:
            for mode in ("open", "closed"):
                ok_cnt = 0
                for seed in SEEDS:
                    keep = (label == "100x100" and condition == "occlusion_push" and seed == 7)
                    row, traj = run_single_large_trial(
                        maze, q_values, spec,
                        condition=condition, seed=seed, mode=mode, keep_trajectory=keep,
                    )
                    rows.append(row)
                    ok_cnt += int(row["success"])
                    if keep:
                        trajectories[mode] = traj
                sub = [r for r in rows if r["size"] == label and r["condition"] == condition and r["mode"] == mode]
                print(
                    f"  {label:5s} | {condition:16s} | {mode:6s} | ok={ok_cnt}/3 "
                    f"coll={statistics.mean(r['wall_collisions'] for r in sub):6.1f} "
                    f"err={statistics.mean(r['final_distance_to_goal_cm'] for r in sub):6.2f}cm "
                    f"roi={statistics.mean(r['roi_pct'] for r in sub):5.1f}% "
                    f"wall_t={sum(r['wall_clock_s'] for r in sub):.1f}s",
                    flush=True,
                )

    agg: list[dict] = []
    for spec in LARGE_CONTROL_SPECS:
        label = spec["label"]
        for condition in CONDITIONS:
            for mode in ("open", "closed"):
                sub = [r for r in rows if r["size"] == label and r["condition"] == condition and r["mode"] == mode]
                succ = sum(int(r["success"]) for r in sub)
                lo, hi = _wilson_ci(succ, len(sub))
                effs = [r["path_efficiency"] for r in sub if r["path_efficiency"] is not None]
                roi_ms = [r["roi_detect_ms"] for r in sub if r["roi_detect_ms"] is not None]
                full_ms = [r["full_detect_ms"] for r in sub if r["full_detect_ms"] is not None]
                agg.append({
                    "size": label, "condition": condition, "mode": mode,
                    "runs": len(sub), "successes": succ, "failures": len(sub) - succ,
                    "wilson_low": round(lo, 4), "wilson_high": round(hi, 4),
                    "mean_collisions": round(statistics.mean(r["wall_collisions"] for r in sub), 2),
                    "mean_commands": round(statistics.mean(r["commands_sent"] for r in sub), 2),
                    "mean_recoveries": round(statistics.mean(r["recoveries"] for r in sub), 2),
                    "mean_goal_err_cm": round(statistics.mean(r["final_distance_to_goal_cm"] for r in sub), 2),
                    "mean_sim_s": round(statistics.mean(r["elapsed_sim_s"] for r in sub), 2),
                    "mean_efficiency": round(statistics.mean(effs), 4) if effs else None,
                    "mean_roi_pct": round(statistics.mean(r["roi_pct"] for r in sub), 2),
                    "mean_roi_detect_ms": round(statistics.mean(roi_ms), 2) if roi_ms else None,
                    "mean_full_detect_ms": round(statistics.mean(full_ms), 2) if full_ms else None,
                })

    roi_agg: list[dict] = []
    for spec in LARGE_CONTROL_SPECS:
        label = spec["label"]
        closed_sub = [r for r in rows if r["size"] == label and r["mode"] == "closed"]
        roi_ms_vals = [r["roi_detect_ms"] for r in closed_sub if r["roi_detect_ms"] is not None]
        full_ms_vals = [r["full_detect_ms"] for r in closed_sub if r["full_detect_ms"] is not None]
        mean_roi_ms = statistics.mean(roi_ms_vals) if roi_ms_vals else 0.0
        mean_full_ms = statistics.mean(full_ms_vals) if full_ms_vals else 0.0
        speedup = (mean_full_ms / mean_roi_ms) if mean_roi_ms > 0 else 0.0
        roi_agg.append({
            "size": label,
            "frame_w": closed_sub[0]["frame_w"],
            "frame_h": closed_sub[0]["frame_h"],
            "megapixels": round(closed_sub[0]["frame_w"] * closed_sub[0]["frame_h"] / 1_000_000.0, 2),
            "cell_pixels": spec["cell_pixels"],
            "robot_marker_px": spec["robot_marker_px"],
            "mean_roi_pct": round(statistics.mean(r["roi_pct"] for r in closed_sub), 2),
            "mean_roi_detect_ms": round(mean_roi_ms, 2),
            "mean_full_detect_ms": round(mean_full_ms, 2),
            "speedup_x": round(speedup, 2),
        })
    return rows, agg, roi_agg, trajectories


def plot_figures(
    algo_agg: list[dict],
    ctrl_agg: list[dict],
    roi_agg: list[dict],
    trajectories: dict[str, list[tuple[float, float]]],
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})

    # Figure 5: Scalability across 21 milestones (5x5 -> 100x100): 3 RL algorithms
    labels = [s["label"] for s in ALGO_SPECS]
    x = np.arange(len(labels))
    std_cov = [next(a["mean_coverage_pct"] for a in algo_agg if a["shape"] == lb and a["method"] == "Q-Learning") for lb in labels]
    es_cov = [next(a["mean_coverage_pct"] for a in algo_agg if a["shape"] == lb and a["method"] == "Q-Learning+ES") for lb in labels]
    dy_cov = [next(a["mean_coverage_pct"] for a in algo_agg if a["shape"] == lb and a["method"] == "Dyna-Q+PS") for lb in labels]
    std_t = [next(a["mean_train_s"] for a in algo_agg if a["shape"] == lb and a["method"] == "Q-Learning") for lb in labels]
    es_t = [next(a["mean_train_s"] for a in algo_agg if a["shape"] == lb and a["method"] == "Q-Learning+ES") for lb in labels]
    dy_t = [next(a["mean_train_s"] for a in algo_agg if a["shape"] == lb and a["method"] == "Dyna-Q+PS") for lb in labels]

    idx_50 = labels.index("50x50")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.3), dpi=300)
    ax1.plot(x, std_cov, marker="o", markersize=4.6, linewidth=2.0, color="#64748B", label="Q-Learning chuẩn (1-step)")
    ax1.plot(x, es_cov, marker="s", markersize=4.6, linewidth=2.0, color="#2563EB", label="Q-Learning + Exploring Starts")
    ax1.plot(x, dy_cov, marker="^", markersize=5.2, linewidth=2.3, color="#16A34A", label="Dyna-Q + Prioritized Sweeping (PS)")
    ax1.axvline(idx_50 + 0.5, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.8, label="Ngưỡng 50×50 (giới hạn 1-step TD)")
    ax1.set_ylabel("Độ phủ ô trống về đích (%)")
    ax1.set_title("(a) Độ phủ toàn bản đồ qua 21 mốc (5×5 đến 100×100)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=40, ha="right", fontsize=7.6)
    ax1.set_ylim(-4, 112)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    for lb in ("5x5", "21x21", "30x30", "50x50", "60x60", "100x100"):
        xi = labels.index(lb)
        ax1.text(xi, std_cov[xi] - 4.0, f"{std_cov[xi]:.0f}%", ha="center", va="top", fontsize=6.2, color="#475569")
        if lb in ("60x60", "100x100"):
            ax1.text(xi, es_cov[xi] + 3.0, f"{es_cov[xi]:.1f}%", ha="center", va="bottom", fontsize=6.2, color="#1E3A8A")
    ax1.text(labels.index("100x100"), dy_cov[-1] + 2.8, f"{dy_cov[-1]:.0f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#15803D")

    ax2.plot(x, std_t, marker="o", markersize=4.6, linewidth=2.0, color="#64748B", label="Q-Learning chuẩn (1-step)")
    ax2.plot(x, es_t, marker="s", markersize=4.6, linewidth=2.0, color="#2563EB", label="Q-Learning + Exploring Starts")
    ax2.plot(x, dy_t, marker="^", markersize=5.2, linewidth=2.3, color="#16A34A", label="Dyna-Q + Prioritized Sweeping (PS)")
    ax2.axvline(idx_50 + 0.5, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.set_yscale("log")
    ax2.set_ylabel("Thời gian huấn luyện TB (giây, thang log)")
    ax2.set_title("(b) Thời gian huấn luyện qua 21 mốc kích thước (thang log)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=40, ha="right", fontsize=7.6)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    for lb in ("50x50", "100x100"):
        xi = labels.index(lb)
        ax2.text(xi, es_t[xi] * 1.28, f"{es_t[xi]:.1f}s", ha="center", va="bottom", fontsize=6.6, color="#1E3A8A")
        ax2.text(xi, dy_t[xi] * 0.72, f"{dy_t[xi]:.1f}s", ha="center", va="top", fontsize=6.6, color="#15803D")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_scalability_100x100.png", dpi=300)
    plt.close(fig)

    # Figure 6: Wall collisions vs 17 maze sizes (noisy conditions) + 100x100 trajectory
    sizes = [s["label"] for s in LARGE_CONTROL_SPECS]
    noisy_conds = ("slip_drift", "slip_drift_push", "occlusion_push")
    xs = np.arange(len(sizes))

    open_mean_coll = []
    open_min_coll = []
    open_max_coll = []
    open_ok_noisy = []
    closed_mean_coll = []
    closed_ok_noisy = []
    for sz in sizes:
        o_vals = [next(a["mean_collisions"] for a in ctrl_agg if a["size"] == sz and a["condition"] == c and a["mode"] == "open") for c in noisy_conds]
        c_vals = [next(a["mean_collisions"] for a in ctrl_agg if a["size"] == sz and a["condition"] == c and a["mode"] == "closed") for c in noisy_conds]
        o_ok = sum(next(a["successes"] for a in ctrl_agg if a["size"] == sz and a["condition"] == c and a["mode"] == "open") for c in noisy_conds)
        c_ok = sum(next(a["successes"] for a in ctrl_agg if a["size"] == sz and a["condition"] == c and a["mode"] == "closed") for c in noisy_conds)
        open_mean_coll.append(statistics.mean(o_vals))
        open_min_coll.append(min(o_vals))
        open_max_coll.append(max(o_vals))
        open_ok_noisy.append(o_ok)
        closed_mean_coll.append(statistics.mean(c_vals))
        closed_ok_noisy.append(c_ok)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.26, 1.0]})

    ax1.fill_between(xs, open_min_coll, open_max_coll, color="#EF4444", alpha=0.14, label="Biên min–max Open-loop (3 ĐK nhiễu)")
    ax1.plot(xs, open_mean_coll, marker="o", markersize=4.5, linewidth=2.1, color="#DC2626", linestyle="--", label="Open-loop TB (3 ĐK nhiễu)")
    ax1.plot(xs, closed_mean_coll, marker="s", markersize=4.5, linewidth=2.1, color="#16A34A", label="Closed-loop Dyna-Q+PS + ROI (3 ĐK nhiễu)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(sizes, rotation=38, ha="right", fontsize=7.6)
    ax1.set_ylabel("Số lần va chạm tường trung bình")
    ax1.set_title("(a) Va chạm & thành công (ĐK nhiễu) qua 17 mốc 11×11 → 100×100")
    ymax_c = max(open_max_coll + [10.0])
    ax1.set_ylim(-ymax_c * 0.13, ymax_c * 1.22)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    for xi, ym, ok in zip(xs, open_mean_coll, open_ok_noisy):
        y_off = ymax_c * 0.045 if xi % 2 == 0 else ymax_c * 0.092
        ax1.text(xi, ym + y_off, f"{ym:.0f}\n({ok}/9)", ha="center", va="bottom", fontsize=5.7, color="#7F1D1D")
    for xi, ym, ok in zip(xs, closed_mean_coll, closed_ok_noisy):
        ax1.text(xi, ym - ymax_c * 0.042, f"{ok}/9", ha="center", va="top", fontsize=5.9, color="#14532D")

    # (b) 100x100 maze trajectory under occlusion_push (seed 7)
    maze100 = MazeMap.from_ascii((ROOT / "configs/mazes/complex_100x100.txt").read_text(encoding="utf-8"))
    grid = np.array([[1 if maze100.walls[r][c] else 0 for c in range(maze100.cols)] for r in range(maze100.rows)])
    s = 0.25
    ax2.imshow(grid, cmap="Greys", origin="upper", extent=[0, maze100.cols * s, 0, maze100.rows * s], alpha=0.80)
    if trajectories.get("open"):
        ox, oy = zip(*trajectories["open"])
        ax2.plot(ox, oy, color="#DC2626", linewidth=1.1, linestyle="--", label="Open-loop (lệch & va tường)")
    if trajectories.get("closed"):
        cx, cy = zip(*trajectories["closed"])
        ax2.plot(cx, cy, color="#16A34A", linewidth=1.05, label="Closed-loop Dyna-Q+PS + ROI")
    sx, sy = cell_center_world(maze100, maze100.start, s)
    gx, gy = cell_center_world(maze100, maze100.goal, s)
    ax2.scatter([sx], [sy], color="#2563EB", s=40, zorder=5, label="Start S")
    ax2.scatter([gx], [gy], color="#F59E0B", s=55, marker="*", zorder=5, label="Goal G")
    ax2.set_title("(b) Quỹ đạo trên 100×100 (25×25 m, occlusion_push, seed 7)")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.set_aspect("equal")
    ax2.legend(loc="lower left", fontsize=7.0, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig6_large_maze_closed_loop.png", dpi=300)
    plt.close(fig)

    # Figure 7: Full-frame vs Digital ROI ArUco detection scaling across 17 sizes (11x11 -> 100x100)
    r_labels = [r["size"] for r in roi_agg]
    xr = np.arange(len(r_labels))
    full_ms = [r["mean_full_detect_ms"] for r in roi_agg]
    roi_ms = [r["mean_roi_detect_ms"] for r in roi_agg]
    speedups = [r["speedup_x"] for r in roi_agg]
    res_ticks = [f"{r['size']}\n({r['megapixels']:.2f} MP)" for r in roi_agg]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.2), dpi=300)
    ax1.plot(xr, full_ms, marker="o", markersize=4.6, linewidth=2.2, color="#EA580C", label="Phát hiện toàn khung (Full-frame)")
    ax1.plot(xr, roi_ms, marker="s", markersize=4.6, linewidth=2.2, color="#2563EB", label="Theo dõi Digital ROI (320×320 px)")
    ax1.set_xticks(xr)
    ax1.set_xticklabels(res_ticks, fontsize=6.0, rotation=32, ha="right")
    ax1.set_ylabel("Độ trễ phát hiện ArUco TB (ms)")
    ax1.set_title("(a) Độ trễ Full-frame vs. Digital ROI (0,88 MP → 12,67 MP)")
    ymax_ms = max(full_ms + [5.0])
    ax1.set_ylim(0, ymax_ms * 1.22)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.2, framealpha=0.92)
    for xi, yf, yr in zip(xr, full_ms, roi_ms):
        if xi in (0, 2, 5, 7, 10, 11, 12, 13, 14, 15, 16):
            y_off = ymax_ms * 0.028 if xi % 2 == 0 else ymax_ms * 0.056
            ax1.text(xi, yf + y_off, f"{yf:.1f}", ha="center", va="bottom", fontsize=6.1, color="#9A3412")
        if xi in (0, 7, 11, 16):
            ax1.text(xi, yr + ymax_ms * 0.024, f"{yr:.1f}", ha="center", va="bottom", fontsize=6.2, color="#1E3A8A")

    bars = ax2.bar(xr, speedups, width=0.62, color="#0EA5E9", edgecolor="#0369A1", label="Hệ số tăng tốc ROI")
    ax2.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.3, label="Ngưỡng hòa vốn (1,0×)")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(r_labels, rotation=38, ha="right", fontsize=7.6)
    ax2.set_ylabel("Hệ số tăng tốc (Full-frame / ROI)")
    ax2.set_title("(b) Hệ số tăng tốc qua 17 mốc 11×11 → 100×100")
    ymax_sp = max(speedups + [2.0])
    ax2.set_ylim(0, ymax_sp * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.2, framealpha=0.92)
    for bar, sp in zip(bars, speedups):
        ax2.text(bar.get_x() + bar.get_width() / 2, sp + ymax_sp * 0.022, f"{sp:.1f}×", ha="center", va="bottom", fontsize=5.8, color="#0C4A6E", rotation=90)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig7_roi_scaling_100x100.png", dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Persist reproducible seed-11 intermediate maps (11x11 -> 25x25)
    for sz in INTERMEDIATE_SEED11_SIZES:
        maze_sz = generate_any_size_maze(sz, seed=11)
        (ROOT / f"configs/mazes/complex_{sz}x{sz}.txt").write_text(
            maze_to_ascii(maze_sz) + "\n", encoding="utf-8"
        )
    # Persist reproducible seed-6 ultra-large maps (35x35 -> 50x50)
    for sz in ULTRA_SEED6_SIZES:
        maze_sz = generate_any_size_maze(sz, seed=6)
        (ROOT / f"configs/mazes/complex_{sz}x{sz}.txt").write_text(
            maze_to_ascii(maze_sz) + "\n", encoding="utf-8"
        )
    # Persist reproducible seed-23 mega maps (60x60 -> 100x100)
    for sz in MEGA_SEED23_SIZES:
        maze_sz = generate_any_size_maze(sz, seed=23)
        (ROOT / f"configs/mazes/complex_{sz}x{sz}.txt").write_text(
            maze_to_ascii(maze_sz) + "\n", encoding="utf-8"
        )

    algo_rows, algo_agg, policies = run_group1_algorithms()
    # Persist Group 1 CSV immediately so progress survives any interruption
    with (OUT_DIR / "algo_scalability.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(algo_rows[0].keys()))
        w.writeheader()
        w.writerows(algo_rows)

    ctrl_rows, ctrl_agg, roi_agg, trajectories = run_group2_control(policies)

    with (OUT_DIR / "large_control_trials.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ctrl_rows[0].keys()))
        w.writeheader()
        w.writerows(ctrl_rows)

    (OUT_DIR / "trajectory_100x100.json").write_text(
        json.dumps(trajectories), encoding="utf-8"
    )

    summary = {
        "seeds": list(SEEDS),
        "algo_milestones": len(ALGO_SPECS),
        "algo_evaluations": len(algo_rows),
        "control_milestones": len(LARGE_CONTROL_SPECS),
        "control_trials": len(ctrl_rows),
        "algo_aggregate": algo_agg,
        "control_aggregate": ctrl_agg,
        "roi_scaling_aggregate": roi_agg,
        "note": "Offline simulation with real VirtualArenaEngine ArUco rendering, Dyna-Q+PS policies, and Digital ROI tracking; hardware not actuated.",
    }
    (OUT_DIR / "large_maze_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_figures(algo_agg, ctrl_agg, roi_agg, trajectories)
    print("DONE! Outputs saved to:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
