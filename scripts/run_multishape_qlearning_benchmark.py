"""Multi-aspect-ratio & Exploring-Starts Q-Learning benchmark (offline, never touches hardware)."""
from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from maze_robot.core.maze import MazeMap
from maze_robot.planning.bfs import shortest_path
from maze_robot.rl.checkpoint import save_policy
from maze_robot.rl.qlearning import rollout_greedy, train_q_learning

ROOT = Path(__file__).resolve().parents[1]

MAZE_SPECS = [
    ("5x5 (1:1)",   "artifacts/thesis_eval/control_maze_5.txt",  2500, 150, None),
    ("6x9 (2:3)",   "configs/mazes/physical_6x9.txt",            4000, 250, "artifacts/policies/physical_6x9.json"),
    ("7x7 (1:1)",   "artifacts/thesis_eval/control_maze_7.txt",  2500, 200, None),
    ("7x11 (2:3)",  "configs/mazes/rect_7x11.txt",               5000, 300, "artifacts/policies/rect_7x11.json"),
    ("9x9 (1:1)",   "configs/mazes/physical_9x9.txt",            5000, 324, "artifacts/policies/physical_9x9.json"),
    ("9x15 (3:5)",  "configs/mazes/rect_9x15.txt",               7000, 400, "artifacts/policies/rect_9x15.json"),
    ("15x15 (1:1)", "configs/mazes/complex_15x15.txt",           8000, 450, "artifacts/policies/complex_15x15.json"),
]
SEEDS = (7, 42, 123)


def evaluate_all_cells(maze: MazeMap, q_values: dict, max_steps: int) -> tuple[float, float, int, int]:
    free = [(r, c) for r in range(maze.rows) for c in range(maze.cols) if maze.is_free((r, c))]
    reachable = []
    for cell in free:
        bfs = shortest_path(MazeMap(maze.walls, start=cell, goal=maze.goal))
        if bfs is not None:
            reachable.append((cell, len(bfs) - 1))
    reached = 0
    optimal = 0
    for cell, bfs_len in reachable:
        route, ok = rollout_greedy(MazeMap(maze.walls, start=cell, goal=maze.goal), q_values, max_steps=max_steps)
        if ok:
            reached += 1
            if len(route) - 1 == bfs_len:
                optimal += 1
    total = len(reachable)
    return 100.0 * reached / total, 100.0 * optimal / total, reached, total


def main() -> None:
    out_dir = ROOT / "artifacts/multishape_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    agg: list[dict] = []

    for label, rel_path, episodes, max_steps, save_target in MAZE_SPECS:
        maze = MazeMap.from_ascii((ROOT / rel_path).read_text(encoding="utf-8"))
        bfs_start = shortest_path(maze)
        assert bfs_start is not None, f"Unsolvable maze: {rel_path}"
        bfs_steps = len(bfs_start) - 1

        for mode_name, exp_starts in (("standard", False), ("exploring_starts", True)):
            covs, opts, times_s, start_oks, effs = [], [], [], [], []
            for seed in SEEDS:
                t0 = time.perf_counter()
                res = train_q_learning(
                    maze,
                    episodes=episodes,
                    seed=seed,
                    max_steps=max_steps,
                    exploring_starts=exp_starts,
                )
                dt = time.perf_counter() - t0
                route, ok = rollout_greedy(maze, res.q_values, max_steps=max_steps)
                eff = (bfs_steps / (len(route) - 1)) if ok and len(route) > 1 else 0.0
                cov_pct, opt_pct, reached, total_free = evaluate_all_cells(maze, res.q_values, max_steps)

                if exp_starts and seed == 42 and save_target:
                    save_policy(ROOT / save_target, maze, res)

                covs.append(cov_pct)
                opts.append(opt_pct)
                times_s.append(dt)
                start_oks.append(int(ok))
                effs.append(eff)
                rows.append({
                    "shape": label,
                    "rows": maze.rows,
                    "cols": maze.cols,
                    "free_cells": total_free,
                    "bfs_steps": bfs_steps,
                    "mode": mode_name,
                    "seed": seed,
                    "episodes": episodes,
                    "max_steps": max_steps,
                    "start_success": ok,
                    "start_efficiency": round(eff, 4),
                    "coverage_cells": f"{reached}/{total_free}",
                    "coverage_pct": round(cov_pct, 2),
                    "optimal_all_cells_pct": round(opt_pct, 2),
                    "train_seconds": round(dt, 4),
                })

            agg.append({
                "shape": label,
                "rows": maze.rows,
                "cols": maze.cols,
                "free_cells": total_free,
                "bfs_steps": bfs_steps,
                "mode": mode_name,
                "episodes": episodes,
                "start_success_rate": f"{sum(start_oks)}/{len(SEEDS)}",
                "mean_efficiency": round(statistics.mean(effs), 4),
                "mean_coverage_pct": round(statistics.mean(covs), 2),
                "sd_coverage_pct": round(statistics.stdev(covs), 2),
                "mean_optimal_all_pct": round(statistics.mean(opts), 2),
                "mean_train_s": round(statistics.mean(times_s), 4),
            })

    # Write CSV & JSON
    csv_path = out_dir / "multishape_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = out_dir / "multishape_summary.json"
    json_path.write_text(json.dumps({"aggregate": agg, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot 300 DPI comparison chart
    labels = [s[0] for s in MAZE_SPECS]
    x = np.arange(len(labels))
    w = 0.36
    std_cov = [next(a["mean_coverage_pct"] for a in agg if a["shape"] == lb and a["mode"] == "standard") for lb in labels]
    std_sd  = [next(a["sd_coverage_pct"] for a in agg if a["shape"] == lb and a["mode"] == "standard") for lb in labels]
    exp_cov = [next(a["mean_coverage_pct"] for a in agg if a["shape"] == lb and a["mode"] == "exploring_starts") for lb in labels]
    exp_sd  = [next(a["sd_coverage_pct"] for a in agg if a["shape"] == lb and a["mode"] == "exploring_starts") for lb in labels]
    std_t   = [next(a["mean_train_s"] for a in agg if a["shape"] == lb and a["mode"] == "standard") for lb in labels]
    exp_t   = [next(a["mean_train_s"] for a in agg if a["shape"] == lb and a["mode"] == "exploring_starts") for lb in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    b1 = ax1.bar(x - w/2, std_cov, w, yerr=std_sd, capsize=3, label="Q-Learning chuẩn (Fixed Start)", color="#94A3B8", edgecolor="#334155")
    b2 = ax1.bar(x + w/2, exp_cov, w, yerr=exp_sd, capsize=3, label="Q-Learning + Exploring Starts", color="#2563EB", edgecolor="#1E3A8A")
    ax1.set_ylabel("Độ phủ toàn bản đồ (% ô trống về được đích)")
    ax1.set_title("(a) Khả năng phục hồi từ mọi ô trống trên 7 tỷ lệ mê cung")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=8.5)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#334155")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E3A8A")

    ax2.plot(x, std_t, marker="o", linewidth=2, color="#64748B", label="Q-Learning chuẩn (Fixed Start)")
    ax2.plot(x, exp_t, marker="s", linewidth=2, color="#2563EB", label="Q-Learning + Exploring Starts")
    ax2.set_ylabel("Thời gian huấn luyện trung bình (giây)")
    ax2.set_title("(b) Thời gian huấn luyện theo kích thước & tỷ lệ")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.5)
    for xi, yt in zip(x, exp_t):
        ax2.text(xi, yt + 0.04, f"{yt:.2f}s", ha="center", va="bottom", fontsize=7.5, color="#1E3A8A")

    plt.tight_layout()
    fig_path = out_dir / "fig5_multishape_coverage.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    print("=== AGGREGATE RESULTS (42 RUNS) ===")
    for a in agg:
        print(f"{a['shape']:12s} | {a['mode']:16s} | start={a['start_success_rate']} eff={a['mean_efficiency']:.4f} | cov={a['mean_coverage_pct']:6.2f}% (±{a['sd_coverage_pct']:4.2f}) | opt_all={a['mean_optimal_all_pct']:6.2f}% | t={a['mean_train_s']:.3f}s")
    print("SAVED_FIG:", fig_path)


if __name__ == "__main__":
    main()
