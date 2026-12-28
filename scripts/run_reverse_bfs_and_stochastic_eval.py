"""Reverse BFS 21-milestone comparison + stochastic hidden-risk MDP evaluation.

Part 1: Single-process, unloaded timing comparison across all 21 milestones
        (5x5 -> 100x100) comparing BFS, A*, Reverse BFS, and saved Dyna-Q+PS
        policies (plus training/coverage metrics loaded verbatim from
        artifacts/large_maze_eval/large_maze_summary.json).
Part 2: Stochastic hidden-risk MDP experiment on configs/mazes/
        stochastic_corridor_9x13.txt comparing static Reverse BFS (blind to
        unmapped slip risk) against tabular Q-Learning across 6 slip levels
        and 5 seeds.
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from maze_robot.core.maze import Action, Cell, MazeMap
from maze_robot.planning.astar import astar_path
from maze_robot.planning.bfs import shortest_path
from maze_robot.planning.reverse_bfs import build_reverse_bfs_policy, choose_action, rollout_reverse_bfs
from maze_robot.rl.checkpoint import load_policy
from maze_robot.rl.dyna_q import train_dyna_q_prioritized_sweeping
from maze_robot.rl.qlearning import rollout_greedy

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts/large_maze_eval"
THESIS_FIGS = Path(r"D:\Projects\Doan\SOICT___DATN___NguyenBinhAn___20250122E___GVHD_DamQuangTuan\Hinh_ve")

ALGO_SPECS: list[dict[str, Any]] = [
    {"label": "5x5", "path": "artifacts/thesis_eval/control_maze_5.txt", "dyna_eps": 200, "saved": None},
    {"label": "6x9", "path": "configs/mazes/physical_6x9.txt", "dyna_eps": 250, "saved": None},
    {"label": "7x7", "path": "artifacts/thesis_eval/control_maze_7.txt", "dyna_eps": 200, "saved": None},
    {"label": "9x9", "path": "configs/mazes/physical_9x9.txt", "dyna_eps": 300, "saved": None},
    {"label": "11x11", "path": "configs/mazes/complex_11x11.txt", "dyna_eps": 300, "saved": None},
    {"label": "13x13", "path": "configs/mazes/complex_13x13.txt", "dyna_eps": 350, "saved": None},
    {"label": "15x15", "path": "configs/mazes/complex_15x15.txt", "dyna_eps": 400, "saved": None},
    {"label": "17x17", "path": "configs/mazes/complex_17x17.txt", "dyna_eps": 450, "saved": None},
    {"label": "19x19", "path": "configs/mazes/complex_19x19.txt", "dyna_eps": 500, "saved": None},
    {"label": "21x21", "path": "configs/mazes/complex_21x21.txt", "dyna_eps": 600, "saved": "artifacts/policies/complex_21x21.json"},
    {"label": "25x25", "path": "configs/mazes/complex_25x25.txt", "dyna_eps": 800, "saved": "artifacts/policies/complex_25x25.json"},
    {"label": "30x30", "path": "configs/mazes/complex_30x30.txt", "dyna_eps": 1000, "saved": "artifacts/policies/complex_30x30.json"},
    {"label": "35x35", "path": "configs/mazes/complex_35x35.txt", "dyna_eps": 1200, "saved": None},
    {"label": "40x40", "path": "configs/mazes/complex_40x40.txt", "dyna_eps": 1500, "saved": "artifacts/policies/complex_40x40.json"},
    {"label": "45x45", "path": "configs/mazes/complex_45x45.txt", "dyna_eps": 1800, "saved": None},
    {"label": "50x50", "path": "configs/mazes/complex_50x50.txt", "dyna_eps": 2000, "saved": "artifacts/policies/complex_50x50.json"},
    {"label": "60x60", "path": "configs/mazes/complex_60x60.txt", "dyna_eps": 2800, "saved": "artifacts/policies/complex_60x60.json"},
    {"label": "70x70", "path": "configs/mazes/complex_70x70.txt", "dyna_eps": 3800, "saved": None},
    {"label": "80x80", "path": "configs/mazes/complex_80x80.txt", "dyna_eps": 5000, "saved": "artifacts/policies/complex_80x80.json"},
    {"label": "90x90", "path": "configs/mazes/complex_90x90.txt", "dyna_eps": 6200, "saved": None},
    {"label": "100x100", "path": "configs/mazes/complex_100x100.txt", "dyna_eps": 7500, "saved": "artifacts/policies/complex_100x100.json"},
]

# Hazardous floor cells along the 10-step shortcut (row 4, cols 4..8 = 5 cells).
# Safe bypass through row 3 ((4,3)->(3,3)..(3,9)->(4,9)) takes 12 steps with 0 slip risk.
HAZARD_CELLS: frozenset[Cell] = frozenset({(4, 4), (4, 5), (4, 6), (4, 7), (4, 8)})
SLIP_PROBS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
STOCH_SEEDS = (7, 42, 99, 123, 2026)
STEP_COST = -1.0
SLIP_PENALTY = -5.0  # matches thesis wall_penalty
GOAL_REWARD = 100.0


def _count_turns(path: list[Cell]) -> int:
    turns = 0
    for i in range(1, len(path) - 1):
        d1 = (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        d2 = (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        if d1 != d2:
            turns += 1
    return turns


def _median_time_ms(fn, repeats: int = 5) -> float:
    vals = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        vals.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(vals)


def _lookup_us_reverse_bfs(policy, cells: list[Cell], loops: int = 50) -> float:
    t0 = time.perf_counter()
    for _ in range(loops):
        for c in cells:
            choose_action(policy, c)
    elapsed_us = (time.perf_counter() - t0) * 1e6
    return elapsed_us / (loops * len(cells))


def _lookup_us_q(q_values: dict, cells: list[Cell], loops: int = 50) -> float:
    actions = tuple(Action)
    t0 = time.perf_counter()
    for _ in range(loops):
        for c in cells:
            max(actions, key=lambda a: q_values.get((c, a), 0.0))
    elapsed_us = (time.perf_counter() - t0) * 1e6
    return elapsed_us / (loops * len(cells))


def run_part1_reverse_bfs() -> list[dict[str, Any]]:
    print("=== PART 1: REVERSE BFS & SINGLE-PROCESS TIMING (21 MILESTONES) ===", flush=True)
    summary_path = OUT_DIR / "large_maze_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    agg_by_key = {(r["shape"], r["method"]): r for r in summary["algo_aggregate"]}

    rows: list[dict[str, Any]] = []
    for spec in ALGO_SPECS:
        label = spec["label"]
        maze = MazeMap.from_ascii((ROOT / spec["path"]).read_text(encoding="utf-8"))
        bfs_path = shortest_path(maze)
        assert bfs_path is not None
        free_cells = [
            (r, c) for r in range(maze.rows) for c in range(maze.cols) if maze.is_free((r, c))
        ]
        bfs_steps = len(bfs_path) - 1
        bfs_turns = _count_turns(bfs_path)

        # Single-process unloaded timings
        bfs_ms = _median_time_ms(lambda m=maze: shortest_path(m), repeats=7)
        astar_ms = _median_time_ms(lambda m=maze: astar_path(m), repeats=7)
        rbfs_build_ms = _median_time_ms(lambda m=maze: build_reverse_bfs_policy(m), repeats=7)
        rbfs_policy = build_reverse_bfs_policy(maze)
        rbfs_rollout_ms = _median_time_ms(
            lambda m=maze, p=rbfs_policy: rollout_reverse_bfs(m, p, max_steps=bfs_steps + 200),
            repeats=11,
        )
        rbfs_lookup_us = _lookup_us_reverse_bfs(rbfs_policy, free_cells, loops=20)

        # Verify 100% coverage & optimality on Reverse BFS
        assert len(rbfs_policy.distances) == len(free_cells)
        route, ok = rollout_reverse_bfs(maze, rbfs_policy, max_steps=bfs_steps + 200)
        assert ok and len(route) - 1 == bfs_steps

        # Single-process Dyna-Q+PS inference timing (load saved policy if available; train fast for small maps)
        dyna_rollout_ms: float | None = None
        dyna_lookup_us: float | None = None
        if spec["saved"] and (ROOT / spec["saved"]).exists():
            saved = load_policy(ROOT / spec["saved"])
            q_vals = saved.training.q_values
            dyna_rollout_ms = _median_time_ms(
                lambda m=maze, q=q_vals: rollout_greedy(m, q, max_steps=bfs_steps + 200),
                repeats=11,
            )
            dyna_lookup_us = _lookup_us_q(q_vals, free_cells, loops=20)
        elif maze.rows <= 50:
            res = train_dyna_q_prioritized_sweeping(
                maze, episodes=spec["dyna_eps"], seed=42, max_steps=16,
                alpha=0.9, gamma=0.999, planning_steps=12, theta=1e-4, q_init=-2000.0,
            )
            q_vals = res.q_values
            dyna_rollout_ms = _median_time_ms(
                lambda m=maze, q=q_vals: rollout_greedy(m, q, max_steps=bfs_steps + 200),
                repeats=11,
            )
            dyna_lookup_us = _lookup_us_q(q_vals, free_cells, loops=20)

        q_agg = agg_by_key[(label, "Q-Learning")]
        qes_agg = agg_by_key[(label, "Q-Learning+ES")]
        dyna_agg = agg_by_key[(label, "Dyna-Q+PS")]

        row = {
            "shape": label,
            "free_cells": len(free_cells),
            "bfs_steps": bfs_steps,
            "bfs_turns": bfs_turns,
            "rbfs_cov_pct": 100.0,
            "rbfs_opt_pct": 100.0,
            "rbfs_build_ms": round(rbfs_build_ms, 4),
            "rbfs_rollout_ms": round(rbfs_rollout_ms, 4),
            "rbfs_lookup_us": round(rbfs_lookup_us, 3),
            "bfs_ms": round(bfs_ms, 4),
            "astar_ms": round(astar_ms, 4),
            "dyna_train_s": round(dyna_agg["mean_train_s"], 4),
            "dyna_cov_pct": round(dyna_agg["mean_coverage_pct"], 2),
            "dyna_rollout_ms": round(dyna_rollout_ms, 4) if dyna_rollout_ms is not None else None,
            "dyna_lookup_us": round(dyna_lookup_us, 3) if dyna_lookup_us is not None else None,
            "q_cov_pct": round(q_agg["mean_coverage_pct"], 2),
            "q_train_s": round(q_agg["mean_train_s"], 4),
            "qes_cov_pct": round(qes_agg["mean_coverage_pct"], 2),
            "qes_train_s": round(qes_agg["mean_train_s"], 4),
        }
        rows.append(row)
        print(
            f"  {label:>7} | free={len(free_cells):4d} | rBFS build={rbfs_build_ms:6.3f}ms "
            f"roll={rbfs_rollout_ms:5.3f}ms lk={rbfs_lookup_us:5.3f}us | "
            f"BFS={bfs_ms:5.3f}ms A*={astar_ms:5.3f}ms | "
            f"Dyna train={row['dyna_train_s']:6.2f}s roll={row['dyna_rollout_ms']}ms lk={row['dyna_lookup_us']}us",
            flush=True,
        )

    out_json = OUT_DIR / "reverse_bfs_21_milestones.json"
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    out_csv = OUT_DIR / "reverse_bfs_21_milestones.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def _step_stochastic(
    maze: MazeMap,
    cell: Cell,
    action: Action,
    p_slip: float,
    rng: random.Random,
) -> tuple[Cell, float, bool, bool]:
    """Return (next_cell, reward, done, slipped)."""
    if cell in HAZARD_CELLS and rng.random() < p_slip:
        # Wheel slip hits corridor edge: stays in place with slip penalty.
        return cell, STEP_COST + SLIP_PENALTY, False, True
    nxt, collided = maze.move(cell, action)
    if collided:
        return cell, STEP_COST + SLIP_PENALTY, False, False
    if nxt == maze.goal:
        return nxt, GOAL_REWARD, True, False
    return nxt, STEP_COST, False, False


def _train_stochastic_q(
    maze: MazeMap,
    p_slip: float,
    seed: int,
    episodes: int = 3000,
    max_steps: int = 120,
    alpha: float = 0.15,
    gamma: float = 0.99,
) -> dict[tuple[Cell, Action], float]:
    rng = random.Random(seed)
    actions = tuple(Action)
    q: dict[tuple[Cell, Action], float] = {}
    eps = 1.0
    for _ in range(episodes):
        s = maze.start
        for _ in range(max_steps):
            if rng.random() < eps:
                a = rng.choice(actions)
            else:
                a = max(actions, key=lambda act: q.get((s, act), 0.0))
            nxt, r, done, _ = _step_stochastic(maze, s, a, p_slip, rng)
            old = q.get((s, a), 0.0)
            target = r if done else r + gamma * max(q.get((nxt, a2), 0.0) for a2 in actions)
            q[(s, a)] = old + alpha * (target - old)
            s = nxt
            if done:
                break
        eps = max(0.05, eps * 0.997)
    return q


def _eval_stochastic_policy(
    maze: MazeMap,
    action_fn,
    p_slip: float,
    seed: int,
    episodes: int = 200,
    max_steps: int = 120,
) -> tuple[list[float], list[int], list[bool], list[bool]]:
    rng = random.Random(seed)
    returns: list[float] = []
    slips: list[int] = []
    successes: list[bool] = []
    took_safe: list[bool] = []
    for _ in range(episodes):
        s = maze.start
        total_r = 0.0
        n_slip = 0
        used_hazard = False
        done = False
        for _ in range(max_steps):
            a = action_fn(s)
            if a is None:
                break
            nxt, r, done, slipped = _step_stochastic(maze, s, a, p_slip, rng)
            total_r += r
            if slipped:
                n_slip += 1
            if nxt in HAZARD_CELLS:
                used_hazard = True
            s = nxt
            if done:
                break
        returns.append(total_r)
        slips.append(n_slip)
        successes.append(done)
        took_safe.append(done and not used_hazard)
    return returns, slips, successes, took_safe


def run_part2_stochastic_mdp() -> list[dict[str, Any]]:
    print("\n=== PART 2: STOCHASTIC HIDDEN-RISK MDP (REVERSE BFS VS Q-LEARNING) ===", flush=True)
    maze = MazeMap.from_ascii(
        (ROOT / "configs/mazes/stochastic_corridor_9x13.txt").read_text(encoding="utf-8")
    )
    rbfs_policy = build_reverse_bfs_policy(maze)
    short_route, ok = rollout_reverse_bfs(maze, rbfs_policy)
    assert ok and len(short_route) - 1 == 10
    print(f"  Map: {maze.rows}x{maze.cols}, shortcut={len(short_route)-1} steps, hazard_cells={len(HAZARD_CELLS)}")

    # Analytic expected return for comparison
    rows: list[dict[str, Any]] = []
    actions = tuple(Action)
    for p in SLIP_PROBS:
        analytic_short = 9 * STEP_COST + GOAL_REWARD + len(HAZARD_CELLS) * (p / (1.0 - p)) * (STEP_COST + SLIP_PENALTY)
        analytic_safe = 11 * STEP_COST + GOAL_REWARD

        rbfs_ret_all: list[float] = []
        rbfs_slip_all: list[int] = []
        rbfs_ok_all: list[bool] = []
        rbfs_safe_all: list[bool] = []

        q_ret_all: list[float] = []
        q_slip_all: list[int] = []
        q_ok_all: list[bool] = []
        q_safe_all: list[bool] = []

        for seed in STOCH_SEEDS:
            rr, rs, rok, rsafe = _eval_stochastic_policy(
                maze, lambda s, pol=rbfs_policy: choose_action(pol, s), p, seed=seed + 1000, episodes=200
            )
            rbfs_ret_all.extend(rr)
            rbfs_slip_all.extend(rs)
            rbfs_ok_all.extend(rok)
            rbfs_safe_all.extend(rsafe)

            q = _train_stochastic_q(maze, p, seed=seed, episodes=3000)
            qr, qs, qok, qsafe = _eval_stochastic_policy(
                maze, lambda s, qv=q: max(actions, key=lambda a: qv.get((s, a), 0.0)),
                p, seed=seed + 2000, episodes=200,
            )
            q_ret_all.extend(qr)
            q_slip_all.extend(qs)
            q_ok_all.extend(qok)
            q_safe_all.extend(qsafe)

        row = {
            "p_slip": p,
            "analytic_short_return": round(analytic_short, 2),
            "analytic_safe_return": round(analytic_safe, 2),
            "rbfs_return_mean": round(statistics.mean(rbfs_ret_all), 2),
            "rbfs_return_sd": round(statistics.stdev(rbfs_ret_all), 2),
            "rbfs_slips_mean": round(statistics.mean(rbfs_slip_all), 2),
            "rbfs_safe_pct": round(100.0 * sum(rbfs_safe_all) / len(rbfs_safe_all), 1),
            "rbfs_success_pct": round(100.0 * sum(rbfs_ok_all) / len(rbfs_ok_all), 1),
            "q_return_mean": round(statistics.mean(q_ret_all), 2),
            "q_return_sd": round(statistics.stdev(q_ret_all), 2),
            "q_slips_mean": round(statistics.mean(q_slip_all), 2),
            "q_safe_pct": round(100.0 * sum(q_safe_all) / len(q_safe_all), 1),
            "q_success_pct": round(100.0 * sum(q_ok_all) / len(q_ok_all), 1),
        }
        rows.append(row)
        print(
            f"  p={p:.1f} | rBFS ret={row['rbfs_return_mean']:6.2f}±{row['rbfs_return_sd']:5.2f} "
            f"slips={row['rbfs_slips_mean']:4.2f} safe={row['rbfs_safe_pct']:5.1f}% | "
            f"Q ret={row['q_return_mean']:6.2f}±{row['q_return_sd']:5.2f} "
            f"slips={row['q_slips_mean']:4.2f} safe={row['q_safe_pct']:5.1f}%",
            flush=True,
        )

    out_json = OUT_DIR / "stochastic_mdp_summary.json"
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    out_csv = OUT_DIR / "stochastic_mdp_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def plot_fig5_with_reverse_bfs(rows: list[dict[str, Any]]) -> None:
    x = np.arange(len(rows))
    labels = [r["shape"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300)
    # Panel (a): Full-map coverage (%)
    ax1.plot(x, [r["rbfs_cov_pct"] for r in rows], "^--", color="#0f766e", lw=2.0, ms=6, label="Reverse BFS (O(|V|))")
    ax1.plot(x, [r["dyna_cov_pct"] for r in rows], "o-", color="#1d4ed8", lw=2.0, ms=5, label="Dyna-Q+PS")
    ax1.plot(x, [r["qes_cov_pct"] for r in rows], "s-", color="#d97706", lw=1.8, ms=4.5, label="Q-Learning+ES")
    ax1.plot(x, [r["q_cov_pct"] for r in rows], "d:", color="#dc2626", lw=1.8, ms=4.5, label="Q-Learning chuẩn")
    ax1.axvline(x=15, color="#6b7280", ls="--", lw=1.1, alpha=0.8)
    ax1.text(15.2, 12, "50×50", fontsize=8, color="#4b5563")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=48, ha="right", fontsize=7.8)
    ax1.set_ylim(-3, 107)
    ax1.set_ylabel("Độ phủ toàn bản đồ (%)", fontsize=9.5)
    ax1.set_title("(a) Độ phủ tối ưu toàn bản đồ qua 21 mốc", fontsize=10.5)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8, frameon=True)

    # Panel (b): Preprocessing / training time (log scale, seconds)
    rbfs_s = [max(1e-5, r["rbfs_build_ms"] / 1000.0) for r in rows]
    ax2.plot(x, rbfs_s, "^--", color="#0f766e", lw=2.0, ms=6, label="Reverse BFS (tiền xử lý)")
    ax2.plot(x, [r["dyna_train_s"] for r in rows], "o-", color="#1d4ed8", lw=2.0, ms=5, label="Dyna-Q+PS (huấn luyện)")
    ax2.plot(x, [r["qes_train_s"] for r in rows], "s-", color="#d97706", lw=1.8, ms=4.5, label="Q-Learning+ES")
    ax2.plot(x, [r["q_train_s"] for r in rows], "d:", color="#dc2626", lw=1.8, ms=4.5, label="Q-Learning chuẩn")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=48, ha="right", fontsize=7.8)
    ax2.set_ylabel("Thời gian tiền xử lý / huấn luyện (s, thang log)", fontsize=9.5)
    ax2.set_title("(b) Chi phí xây dựng chính sách theo kích thước", fontsize=10.5)
    ax2.grid(axis="y", which="both", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8, frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "fig5_scalability_100x100.png"
    fig.savefig(out, dpi=300)
    fig.savefig(THESIS_FIGS / "fig5_scalability_100x100.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out} and copied to thesis Hinh_ve/", flush=True)


def plot_fig8_stochastic_mdp(rows: list[dict[str, Any]]) -> None:
    ps = np.array([r["p_slip"] for r in rows])
    rbfs_m = np.array([r["rbfs_return_mean"] for r in rows])
    rbfs_sd = np.array([r["rbfs_return_sd"] for r in rows])
    q_m = np.array([r["q_return_mean"] for r in rows])
    q_sd = np.array([r["q_return_sd"] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    ax1.plot(ps, q_m, "o-", color="#1d4ed8", lw=2.1, ms=6, label="Q-Learning (học qua tương tác)")
    ax1.fill_between(ps, q_m - q_sd, q_m + q_sd, color="#1d4ed8", alpha=0.14)
    ax1.plot(ps, rbfs_m, "^--", color="#dc2626", lw=2.1, ms=6, label="Reverse BFS (chỉ biết lưới tường)")
    ax1.fill_between(ps, rbfs_m - rbfs_sd, rbfs_m + rbfs_sd, color="#dc2626", alpha=0.12)
    ax1.axhline(89.0, color="#0f766e", ls=":", lw=1.2, label="Giá trị nhánh an toàn 12 bước (+89)")
    ax1.set_xlabel("Xác suất trượt tại mỗi ô rủi ro ẩn", fontsize=9.5)
    ax1.set_ylabel("Phần thưởng kỳ vọng TB ± SD", fontsize=9.5)
    ax1.set_title("(a) Phần thưởng kỳ vọng theo mức rủi ro trượt", fontsize=10.5)
    ax1.set_xticks(ps)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8, frameon=True)

    ax2.plot(ps, [r["q_safe_pct"] for r in rows], "o-", color="#1d4ed8", lw=2.1, ms=6, label="Q-Learning: tỷ lệ chọn nhánh an toàn (%)")
    ax2.plot(ps, [r["rbfs_safe_pct"] for r in rows], "^--", color="#dc2626", lw=2.1, ms=6, label="Reverse BFS: tỷ lệ chọn nhánh an toàn (%)")
    ax2.set_xlabel("Xác suất trượt tại mỗi ô rủi ro ẩn", fontsize=9.5)
    ax2.set_ylabel("Tỷ lệ chọn nhánh an toàn (%)", fontsize=9.5)
    ax2.set_ylim(-4, 106)
    ax2.set_xticks(ps)
    ax2.grid(alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot(ps, [r["rbfs_slips_mean"] for r in rows], "s:", color="#b45309", lw=1.7, ms=5, label="Số lần trượt TB của Reverse BFS")
    ax2_r.plot(ps, [r["q_slips_mean"] for r in rows], "d:", color="#0f766e", lw=1.7, ms=5, label="Số lần trượt TB của Q-Learning")
    ax2_r.set_ylabel("Số sự cố trượt trung bình / lượt", fontsize=9.5, color="#78350f")
    ax2.set_title("(b) Chuyển đổi tuyến đi và số lần trượt trung bình", fontsize=10.5)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center left", fontsize=7.6, frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "fig8_stochastic_mdp.png"
    fig.savefig(out, dpi=300)
    fig.savefig(THESIS_FIGS / "fig8_stochastic_mdp.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out} and copied to thesis Hinh_ve/", flush=True)


def main() -> None:
    rbfs_rows = run_part1_reverse_bfs()
    stoch_rows = run_part2_stochastic_mdp()
    plot_fig5_with_reverse_bfs(rbfs_rows)
    plot_fig8_stochastic_mdp(stoch_rows)


if __name__ == "__main__":
    main()
