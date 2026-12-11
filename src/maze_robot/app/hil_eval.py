"""Reproducible Part A evaluation, using existing M00-M09/PA3 public APIs.

Rendered ArUco frames are measured by OpenCV; kinematic ground truth never enters
the closed-loop controller. This module does not connect to physical equipment.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from maze_robot.app.experiments import git_revision, rows_to_csv, run_experiment, write_experiment
from maze_robot.control.proportional import Command, normalize_angle
from maze_robot.core.maze import Cell, MazeMap
from maze_robot.hardware.transports import TimedCommand
from maze_robot.integration.closed_loop import ClosedLoopConfig, ClosedLoopNavigator
from maze_robot.integration.virtual_arena import ArenaDisplayConfig, VirtualArenaEngine
from maze_robot.planning.bfs import shortest_path
from maze_robot.rl.checkpoint import maze_data, maze_id
from maze_robot.rl.qlearning import TrainingConfig, rollout_greedy
from maze_robot.sim.generation import generate_maze, maze_to_ascii
from maze_robot.sim.kinematics import KinematicConfig, cell_center_world
from maze_robot.vision.calibration import (
    calibrate_from_corner_markers,
    locate_robot_world_pose,
    render_calibrated_scene,
)

PROJECT = Path(__file__).resolve().parents[3]
CONDITIONS = ("clean", "slip_drift", "slip_drift_push", "occlusion_push")
ALGORITHMS = ("BFS", "A*", "Q-Learning")
FIGURES = ("fig1_algo_comparison.png", "fig2_qlearning_curves.png",
           "fig3_open_vs_closed.png", "fig4_vision_error.png")


def read_eval_config(path: str | Path | None = None) -> dict:
    data = json.loads(Path(path or PROJECT / "configs/evaluation.json").read_text(encoding="utf-8"))
    for key in ("sizes", "maze_seeds", "training_seeds", "noise_seeds"):
        values = data[key]
        if (not isinstance(values, list) or not values or len(set(values)) != len(values)
                or any(type(v) is not int for v in values)):
            raise ValueError(f"{key} must contain unique integers")
    for size in data["sizes"]:
        generate_maze(rows=size, cols=size, seed=data["maze_seeds"][0])
    TrainingConfig(**data["training"])
    KinematicConfig(**data["kinematics"])
    ClosedLoopConfig(**data["control"])
    for key in ("max_sim_time_s", "sim_dt_s", "push_time_s", "occlusion_start_s", "occlusion_end_s"):
        if not math.isfinite(data[key]) or data[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if data["sim_dt_s"] > .05 or data["occlusion_end_s"] <= data["occlusion_start_s"]:
        raise ValueError("Invalid integration step or occlusion window")
    if type(data["vision_positions"]) is not int or data["vision_positions"] < 1:
        raise ValueError("vision_positions must be a positive integer")
    if (not data["vision_headings_deg"]
            or not all(math.isfinite(v) for v in data["vision_headings_deg"])
            or not all(math.isfinite(data[k]) for k in ("push_dx_m", "push_dtheta_rad"))):
        raise ValueError("Invalid vision headings or disturbance")
    return data


def protocol_id(config: dict) -> str:
    """Shared experiment identity, independent of OS, timing and output directory."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def _json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _stats(values: list[float]) -> dict:
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "std": statistics.stdev(values) if len(values) > 1 else 0.0 if values else None}


def aggregate_rows(rows: list[dict], keys: tuple[str, ...], metrics: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    output = []
    for key, group in groups.items():
        successes = sum(row["success"] for row in group)
        item = {**dict(zip(keys, key, strict=True)), "runs": len(group), "successes": successes,
                "failures": len(group) - successes, "success_rate": successes / len(group)}
        # Wilson 95% interval includes failures and remains defined at 0% / 100%.
        n, z = len(group), 1.96
        p = successes / n
        center = (p + z*z/(2*n)) / (1+z*z/n)
        half = z * math.sqrt(p*(1-p)/n+z*z/(4*n*n)) / (1+z*z/n)
        item.update(success_ci_low=max(0.0,center-half), success_ci_high=min(1.0,center+half))
        for metric in metrics:
            stats = _stats([row[metric] for row in group if row[metric] is not None])
            item.update({f"{metric}_{k}": v for k, v in stats.items()})
        output.append(item)
    return output


class _ArenaTransport:
    """In-process PA3 adapter with the same quantized packet as HttpWifiTransport."""

    def __init__(self, engine: VirtualArenaEngine) -> None:
        self.engine = engine
        self.records: list[dict] = []

    def send_timed(self, command: TimedCommand) -> None:
        payload = command.to_payload()
        self.records.append({"sim_time_s": self.engine.state_dict()["elapsed_s"], **payload})
        self.engine.apply_command_payload(payload)

    def stop(self) -> None:
        self.engine.stop()


def _open_loop_schedule(route: list[Cell], cfg: dict) -> list[TimedCommand]:
    """Precompute nominal pulses once. No ground-truth or camera feedback in execution."""
    kin, ctrl = cfg["kinematics"], cfg["control"]
    heading = 0.0
    commands = []

    def append(command: Command, speed: float, duration: float) -> None:
        count = max(1, math.ceil(duration / ctrl["max_pulse_s"]))
        commands.extend(TimedCommand(command, speed, duration/count) for _ in range(count))

    for before, after in pairwise(route):
        desired = math.atan2(before[0]-after[0], after[1]-before[1])
        angle = normalize_angle(desired-heading)
        if abs(angle) > 1e-9:
            append(Command.LEFT if angle > 0 else Command.RIGHT, ctrl["turn_speed_ratio"],
                   abs(angle)/(kin["max_angular_speed_rps"]*ctrl["turn_speed_ratio"]))
        append(Command.FORWARD, ctrl["forward_speed_ratio"],
               kin["cell_size_m"]/(kin["max_linear_speed_mps"]*ctrl["forward_speed_ratio"]))
        heading = desired
    return commands


def run_control_trial(maze: MazeMap, q_values: dict, cfg: dict, *, condition: str,
                      seed: int, mode: str) -> tuple[dict, dict]:
    """Paired initial map/policy/seed; true pose is used only for measurement."""
    if condition not in CONDITIONS or mode not in ("open", "closed"):
        raise ValueError("Unsupported control trial")
    route, policy_success = rollout_greedy(maze, q_values, max_steps=cfg["training"]["max_steps"])
    kin = KinematicConfig(**cfg["kinematics"], seed=seed,
                          linear_noise_std=0.0 if condition == "clean" else .08,
                          angular_noise_std=0.0 if condition == "clean" else .06,
                          heading_drift_rad_per_m=0.0 if condition == "clean" else .30)
    engine = VirtualArenaEngine(maze, kinematic_config=kin,
                               display_config=ArenaDisplayConfig())
    transport = _ArenaTransport(engine)
    ctrl = ClosedLoopConfig(**cfg["control"])
    frame, _ = engine.render_frame()
    cal = calibrate_from_corner_markers(frame, rows=maze.rows, cols=maze.cols,
            cell_size_m=kin.cell_size_m, board_margin_m=engine.board_margin_m)
    nav = ClosedLoopNavigator(maze, cal, transport, config=ctrl, planner="qlearning", q_values=q_values)
    sim_time = distance = 0.0
    traversed = [maze.start]
    events, trajectory, telemetry = [], [], []
    push_applied = False
    occluded_frames = 0
    commands_sent = 0
    reason = "policy_failure" if not policy_success else "time_limit"
    terminal = False

    def sample() -> None:
        state = engine.state_dict()
        cell = tuple(state["current_cell"]) if state["current_cell"] else None
        if cell is not None and cell != traversed[-1]:
            traversed.append(cell)
        trajectory.append({"timestamp_s": round(sim_time, 8), **state})

    def advance(duration: float) -> None:
        nonlocal sim_time, distance, push_applied
        remaining = min(duration, cfg["max_sim_time_s"]-sim_time)
        while remaining > 1e-9:
            dt = min(cfg["sim_dt_s"], remaining)
            before = engine.state_dict()
            engine.step(dt)
            sim_time += dt
            remaining -= dt
            after = engine.state_dict()
            distance += math.hypot(after["x_m"]-before["x_m"], after["y_m"]-before["y_m"])
            if (condition in ("slip_drift_push", "occlusion_push") and not push_applied
                    and sim_time+1e-8 >= cfg["push_time_s"]):
                engine.disturb(dx_m=cfg["push_dx_m"], dtheta_rad=cfg["push_dtheta_rad"])
                pushed = engine.state_dict()
                events.append({"event": "push", "sim_time_s": round(sim_time, 8),
                               "requested_dx_m": cfg["push_dx_m"],
                               "actual_dx_m": pushed["x_m"]-after["x_m"],
                               "dtheta_rad": cfg["push_dtheta_rad"]})
                push_applied = True
            sample()

    sample()
    started = time.perf_counter()
    if policy_success:
        if mode == "open":
            for command in _open_loop_schedule(route, cfg):
                if sim_time >= cfg["max_sim_time_s"] or commands_sent >= ctrl.max_commands:
                    reason = "time_limit" if sim_time >= cfg["max_sim_time_s"] else "command_budget_exceeded"
                    break
                transport.send_timed(command)
                commands_sent += 1
                advance(round(command.duration_s*1000)/1000 + ctrl.settle_time_s)
            else:
                reason = "schedule_exhausted"
        else:
            while sim_time < cfg["max_sim_time_s"]:
                frame, _ = engine.render_frame()
                if (condition == "occlusion_push"
                        and cfg["occlusion_start_s"] <= sim_time < cfg["occlusion_end_s"]):
                    frame[:] = 240
                    occluded_frames += 1
                tel, _ = nav.process_frame(frame, now_s=sim_time)
                telemetry.append(tel.to_dict())
                reason = tel.reason
                if tel.state in ("GOAL_REACHED", "FAILED", "EMERGENCY_STOPPED"):
                    terminal = tel.state == "GOAL_REACHED"
                    break
                advance(max(.08, tel.duration_s+ctrl.settle_time_s+.002))
            commands_sent = nav.commands_sent
    transport.stop()
    elapsed_wall = time.perf_counter()-started
    final = engine.state_dict()
    gx, gy = cell_center_world(maze, maze.goal, kin.cell_size_m)
    final_error = math.hypot(final["x_m"]-gx, final["y_m"]-gy)
    success = (final_error <= ctrl.position_tolerance_m and policy_success
               and (terminal if mode == "closed" else reason == "schedule_exhausted"))
    reference = shortest_path(maze)
    shortest_steps = len(reference)-1 if reference else None
    grid_steps = sum(abs(a[0]-b[0])+abs(a[1]-b[1]) for a,b in pairwise(traversed))
    valid_latencies = [t["latency_ms"] for t in telemetry]
    row = {"maze_id": maze_id(maze), "size": maze.rows, "condition": condition,
           "noise_seed": seed, "mode": mode, "planner": "qlearning", "success": success,
           "reason": ("goal_reached" if success else "false_goal_confirmation"
                      if terminal else reason),
           "navigator_goal_confirmed": terminal if mode == "closed" else None,
           "wall_collisions": final["wall_collisions"], "path_length_m": distance,
           "grid_steps": grid_steps, "shortest_steps": shortest_steps,
           "path_efficiency": (shortest_steps/grid_steps if grid_steps else 1.0) if success else None,
           "commands_sent": commands_sent, "recoveries": nav.recoveries if mode == "closed" else 0,
           "disturbances_applied": len(events),
           "disturbance_recovered": success if events else None,
           "occluded_frames": occluded_frames,
           "final_distance_to_goal_cm": final_error*100, "elapsed_sim_s": sim_time,
           "wall_clock_s": elapsed_wall,
           "latency_ms": statistics.mean(valid_latencies) if valid_latencies else None,
           "camera_fps": ((len(telemetry)-1)/(telemetry[-1]["timestamp_s"]-telemetry[0]["timestamp_s"])
                          if len(telemetry)>1 and telemetry[-1]["timestamp_s"]>telemetry[0]["timestamp_s"] else None),
           "processing_fps": len(telemetry)/elapsed_wall if telemetry else None}
    detail = {"schema_version": 1, "mode": "rendered_simulation", "metrics": row,
              "maze": maze_data(maze), "kinematics": asdict(kin), "control": asdict(ctrl),
              "calibration": cal.to_dict(), "events": events, "telemetry": telemetry,
              "commands": transport.records, "trajectory": trajectory}
    return row, detail


def run_vision_trials(cfg: dict, output: Path) -> list[dict]:
    rows = []
    fixtures = output / "vision_fixtures"
    fixtures.mkdir()
    for size in cfg["sizes"]:
        maze = generate_maze(rows=size, cols=size, seed=cfg["maze_seeds"][0])
        cells = [(r,c) for r in range(maze.rows) for c in range(maze.cols) if maze.is_free((r,c))]
        for seed in cfg["noise_seeds"]:
            rng = random.Random(seed)
            positions = rng.sample(cells, min(cfg["vision_positions"], len(cells)))
            for view in ("straight", "perspective_tilt"):
                tilt = None if view == "straight" else tuple(
                    (x+rng.uniform(-5,5), y+rng.uniform(-5,5))
                    for x,y in ((65,40),(-60,30),(-35,-50),(40,-35)))
                empty, gt = render_calibrated_scene(maze, perspective_shift=tilt)
                cal = calibrate_from_corner_markers(empty, rows=size, cols=size,
                            cell_size_m=gt.cell_size_m, board_margin_m=gt.board_margin_m)
                for index, cell in enumerate(positions):
                    x,y = cell_center_world(maze, cell, gt.cell_size_m)
                    x,y = x+rng.uniform(-.02,.02), y+rng.uniform(-.02,.02)
                    for angle in cfg["vision_headings_deg"]:
                        theta = math.radians(angle)
                        frame, _ = render_calibrated_scene(maze, robot_world_pose=(x,y,theta),
                                                          perspective_shift=tilt)
                        t0 = time.perf_counter()
                        estimate = locate_robot_world_pose(frame, cal)
                        latency = (time.perf_counter()-t0)*1000
                        row = {"size": size, "seed": seed, "view": view, "position_index": index,
                               "true_x_m": x, "true_y_m": y, "true_theta_deg": angle,
                               "success": estimate is not None,
                               "estimated_x_m": estimate.x_m if estimate else None,
                               "estimated_y_m": estimate.y_m if estimate else None,
                               "estimated_theta_deg": math.degrees(estimate.theta_rad) if estimate else None,
                               "position_error_cm": math.hypot(estimate.x_m-x,estimate.y_m-y)*100 if estimate else None,
                               "position_error_mm": math.hypot(estimate.x_m-x,estimate.y_m-y)*1000 if estimate else None,
                               "angular_error_deg": abs(math.degrees(normalize_angle(estimate.theta_rad-theta))) if estimate else None,
                               "latency_ms": latency}
                        rows.append(row)
                        if seed == cfg["noise_seeds"][0] and index == 0 and angle == cfg["vision_headings_deg"][0]:
                            stem = f"{size}-{view}"
                            cv2.imwrite(str(fixtures / f"{stem}.png"), frame)
                            _json(fixtures / f"{stem}.json", {"measurement": row, "calibration": cal.to_dict()})
    return rows


def _scientific_digest(rows: list[dict]) -> str:
    excluded = {"run_id", "timestamp", "evaluation_seconds", "training_seconds",
                "wall_clock_s", "latency_ms", "processing_fps"}
    cleaned = [{k:v for k,v in row.items() if k not in excluded} for row in rows]
    return hashlib.sha256(json.dumps(cleaned, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_eval_suite(output: str | Path, config: dict | None = None,
                   progress: Callable[[str], None] | None = None) -> Path:
    cfg = config or read_eval_config()
    # Validate custom configs with the same constructors used by CLI.
    training = TrainingConfig(**cfg["training"])
    ctrl = ClosedLoopConfig(**cfg["control"])
    destination = Path(output)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Evaluation output must be empty; use a new directory to preserve earlier runs")
    destination.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    report = progress or (lambda _: None)
    run_id = uuid4().hex
    created = datetime.now(UTC).isoformat()
    _json(destination / "config.json", cfg)
    source_snapshot = {p.relative_to(PROJECT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (PROJECT / "src").rglob("*.py")}
    algo_rows, curves, control_rows = [], [], []
    policies = {}
    runs = destination / "algorithm_runs"
    for size in cfg["sizes"]:
        report(f"Algorithms {size}x{size}: {len(cfg['maze_seeds'])} maze seeds x {len(cfg['training_seeds'])} training seeds")
        for maze_seed in cfg["maze_seeds"]:
            maze = generate_maze(rows=size, cols=size, seed=maze_seed)
            for seed in cfg["training_seeds"]:
                exp = run_experiment(maze, replace(training, seed=seed))
                run_dir = write_experiment(runs, maze, exp)
                for row in exp.evaluations:
                    algo_rows.append({"size": size, "maze_seed": maze_seed, "training_seed": seed,
                                      "run_id": run_dir.name, **asdict(row)})
                if exp.training:
                    for point in exp.training.history:
                        curves.append({"size": size, "maze_seed": maze_seed, "training_seed": seed,
                                       **asdict(point)})
                    if maze_seed == cfg["maze_seeds"][0] and seed == cfg["training_seeds"][0]:
                        policies[size] = (maze, exp.training.q_values)
                        (destination / f"control_policy_{size}.json").write_bytes((run_dir / "policy.json").read_bytes())
                        (destination / f"control_maze_{size}.txt").write_text(maze_to_ascii(maze)+"\n", encoding="utf-8")
    detail_dir = destination / "control_runs"
    detail_dir.mkdir()
    for size, (maze, q_values) in policies.items():
        for condition in CONDITIONS:
            report(f"Control {size}x{size} / {condition}: {len(cfg['noise_seeds'])} paired seeds")
            for seed in cfg["noise_seeds"]:
                for mode in ("open", "closed"):
                    row, detail = run_control_trial(maze, q_values, cfg, condition=condition, seed=seed, mode=mode)
                    row.update(maze_seed=cfg["maze_seeds"][0], training_seed=cfg["training_seeds"][0])
                    control_rows.append(row)
                    _json(detail_dir / f"{size}-{condition}-{seed}-{mode}.json", detail)
    report("ArUco position / angle measurement: straight and perspective views")
    vision_rows = run_vision_trials(cfg, destination)
    algo_aggregate = aggregate_rows(algo_rows, ("size", "algorithm"),
                                    ("path_length", "path_efficiency", "evaluation_seconds", "training_seconds"))
    control_aggregate = aggregate_rows(control_rows, ("size", "condition", "mode"),
        ("wall_collisions", "path_efficiency", "commands_sent", "recoveries", "final_distance_to_goal_cm",
         "elapsed_sim_s", "path_length_m", "disturbance_recovered", "latency_ms", "processing_fps"))
    vision_aggregate = aggregate_rows(vision_rows, ("size", "view"),
        ("position_error_cm", "position_error_mm", "angular_error_deg", "latency_ms"))
    for name, rows in (("multi_size_summary.csv", algo_rows), ("multi_size_aggregate.csv", algo_aggregate),
                       ("qlearning_history.csv", curves), ("open_vs_closed.csv", control_rows),
                       ("vision_accuracy.csv", vision_rows)):
        (destination / name).write_text(rows_to_csv(rows), encoding="utf-8")
    shared = {"schema_version": 1, "run_id": run_id, "timestamp": created,
              "mode": "rendered_simulation", "protocol_id": protocol_id(cfg)}
    _json(destination / "multi_size_summary.json", {**shared, "scope": "fixed_maze_retraining",
                                                   "rows": algo_rows, "aggregate": algo_aggregate})
    _json(destination / "open_vs_closed_summary.json", {**shared, "control_config": asdict(ctrl),
           "kinematics": cfg["kinematics"], "rows": control_rows, "aggregate": control_aggregate})
    _json(destination / "vision_accuracy_summary.json", {**shared, "ground_truth": "renderer_pose",
                                                        "rows": vision_rows, "aggregate": vision_aggregate})
    report("Rendering 4 figures at 300 DPI")
    render_eval_figures(destination)
    git_commit = git_revision()
    files = {p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in destination.rglob("*") if p.is_file()}
    _json(destination / "manifest.json", {**shared, "git_commit": git_commit,
        "source_sha256": source_snapshot,
        "source_changed_during_run": any(hashlib.sha256((PROJECT/p).read_bytes()).hexdigest()!=digest
                                         for p,digest in source_snapshot.items()),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: version(p) for p in ("numpy", "opencv-contrib-python", "matplotlib", "pandas")},
        "scientific_digests": {"algorithms": _scientific_digest(algo_rows),
                               "learning_curves": _scientific_digest(curves),
                               "control": _scientific_digest(control_rows),
                               "vision": _scientific_digest(vision_rows)},
        "counts": {"algorithm_evaluations": len(algo_rows), "training_runs": len(algo_rows)//3,
                   "control_trials": len(control_rows), "vision_samples": len(vision_rows)},
        "reproducibility": "Scientific metrics are deterministic for pinned dependencies; runtime, UUIDs and timestamps vary.",
        "physical_validation": "PENDING_DEVICE_EXPERIMENT", "files": files})
    return destination


def render_eval_figures(directory: str | Path) -> None:
    """Regenerate every figure from exported CSV; no retraining or fabricated values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    root = Path(directory)
    manifest_path = root / "manifest.json"
    existing_manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                         if manifest_path.exists() else None)
    if existing_manifest is not None:
        for name in ("multi_size_aggregate.csv", "qlearning_history.csv", "open_vs_closed.csv", "vision_accuracy.csv"):
            if hashlib.sha256((root/name).read_bytes()).hexdigest() != existing_manifest["files"][name]:
                raise ValueError(f"Cannot plot modified/unverified input: {name}")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = ("#35618c", "#c07a32", "#378569")
    algo = pd.read_csv(root / "multi_size_aggregate.csv")
    sizes = sorted(algo["size"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(14,4.5), layout="constrained")
    for index, name in enumerate(ALGORITHMS):
        group = algo[algo.algorithm == name].set_index("size").loc[sizes]
        x = np.arange(len(sizes)) + (index-1)*.24
        errors=np.maximum(0,np.vstack([(group.success_rate-group.success_ci_low)*100,
                                      (group.success_ci_high-group.success_rate)*100]))
        axes[0].bar(x, group.success_rate*100, .24, label=name, color=colors[index],
                    yerr=errors,capsize=3)
        style=("o-","s--","^:")[index]
        axes[1].plot(sizes, group.path_length_mean, style, label=name, color=colors[index])
        axes[2].plot(sizes, group.evaluation_seconds_mean*1000, style, label=name, color=colors[index])
    axes[0].set(xticks=np.arange(len(sizes)), xticklabels=[f"{s}×{s}" for s in sizes],
                ylabel="Tỷ lệ đến đích (%)", ylim=(0,110), title="Đánh giá greedy / tìm đường")
    axes[1].set(xlabel="Kích thước lưới", ylabel="Số bước chuyển ô", title="Độ dài đường đi")
    axes[2].set(xlabel="Kích thước lưới", ylabel="Thời gian đánh giá (ms)", title="Không gồm thời gian training")
    axes[0].legend()
    fig.suptitle("BFS, A* và Q-Learning — train riêng từng maze; CI 95% Wilson cho tỷ lệ")
    fig.savefig(root / FIGURES[0], dpi=300)
    plt.close(fig)

    hist = pd.read_csv(root / "qlearning_history.csv")
    fig, axes = plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    for index,size in enumerate(sizes):
        subset=hist[hist["size"] == size].copy()
        metrics=["reward","steps","success"]
        subset[metrics]=subset.groupby(["maze_seed","training_seed"])[metrics].transform(
            lambda column: column.rolling(50,min_periods=1).mean())
        grouped=subset.groupby("episode")[metrics]
        smooth=grouped.mean()
        spread=grouped.std().fillna(0)
        for ax,metric in zip(axes,("reward","steps","success"),strict=True):
            ax.plot(smooth.index, smooth[metric], color=colors[index%3], label=f"{size}×{size}")
            low,high=smooth[metric]-spread[metric],smooth[metric]+spread[metric]
            if metric=="success":
                low,high=low.clip(0,1),high.clip(0,1)
            if metric=="steps":
                low=low.clip(0)
            ax.fill_between(smooth.index,low,high,color=colors[index%3],alpha=.12)
            ax.set_xlabel("Episode")
    for ax,label in zip(axes,("Reward trung bình","Số bước trung bình","Tỷ lệ đạt trong training"),strict=True):
        ax.set_ylabel(label)
    axes[0].legend()
    fig.suptitle("Q-Learning — trung bình ± SD mọi maze/seed; cửa sổ 50 episode (có khám phá)")
    fig.savefig(root / FIGURES[1],dpi=300)
    plt.close(fig)

    control = pd.read_csv(root / "open_vs_closed.csv")
    labels = ("Không nhiễu", "Trượt + drift", "+ Đẩy lệch", "Che khuất + đẩy")
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for index,mode in enumerate(("open","closed")):
        group=control[control["mode"]==mode].groupby("condition").agg(success=("success","mean"),
            n=("success","count"),collisions=("wall_collisions","mean"),collision_std=("wall_collisions","std"))
        group=group.reindex(CONDITIONS)
        x=np.arange(4)+(index-.5)*.36
        for ax,metric in zip(axes,("success","collisions"),strict=True):
            if metric=="success":
                p,n,z=group.success,group.n,1.96
                center=(p+z*z/(2*n))/(1+z*z/n)
                half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
                error=np.maximum(0,np.vstack([p-center+half,center+half-p])*100)
            else:
                error=group.collision_std.fillna(0).to_numpy()
            ax.bar(x,group[metric]*(100 if metric=="success" else 1),.36,
                   color=colors[index],label="Open-loop" if mode=="open" else "Closed-loop",
                   yerr=error,capsize=3)
            ax.set_xticks(np.arange(4),labels,rotation=12)
    axes[0].set(ylabel="Tỷ lệ đến đích (%)",ylim=(0,110))
    axes[1].set_ylabel("Va chạm trung bình / lượt")
    axes[0].legend()
    fig.suptitle("Q-Learning + ArUco render — tỷ lệ: CI 95% Wilson; va chạm: ± SD")
    fig.savefig(root / FIGURES[2],dpi=300)
    plt.close(fig)

    vision=pd.read_csv(root / "vision_accuracy.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for ax,metric,label in zip(axes,("position_error_mm","angular_error_deg"),
                              ("Sai số vị trí (mm)","Sai số góc (độ)"),strict=True):
        groups=[vision.loc[vision["view"]==view,metric].dropna().to_numpy()
                for view in ("straight","perspective_tilt")]
        ax.boxplot(groups,tick_labels=["Nhìn thẳng","Nghiêng phối cảnh"],showmeans=True)
        ax.set_ylabel(label)
    fig.suptitle(f"ArUco — {int(vision.success.sum())}/{len(vision)} mẫu phát hiện; ground truth từ renderer")
    fig.savefig(root / FIGURES[3],dpi=300)
    plt.close(fig)
    if existing_manifest is not None:
        for name in FIGURES:
            existing_manifest["files"][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
        existing_manifest["figures_regenerated_at"]=datetime.now(UTC).isoformat()
        existing_manifest["figure_generator_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        _json(manifest_path,existing_manifest)


def verify_eval_artifacts(directory: str | Path) -> dict:
    root=Path(directory).resolve()
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    for name,digest in manifest["files"].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Artifact integrity check failed: {name}")
    if protocol_id(json.loads((root/"config.json").read_text(encoding="utf-8")))!=manifest["protocol_id"]:
        raise ValueError("Protocol hash mismatch")
    return manifest


def verify_reproduction(original: str | Path, repeated: str | Path) -> dict:
    left = verify_eval_artifacts(original)
    right = verify_eval_artifacts(repeated)
    result = {"same_protocol": left["protocol_id"] == right["protocol_id"],
              "scientific_metrics_equal": left["scientific_digests"] == right["scientific_digests"],
              "same_source": left["source_sha256"] == right["source_sha256"],
              "same_packages": left["packages"] == right["packages"],
              "source_stable_during_runs": not left.get("source_changed_during_run",True)
                                           and not right.get("source_changed_during_run",True)}
    if not all(result.values()):
        raise ValueError(f"Reproducibility check failed: {result}")
    return result


def summarize_hil_or_real_logs(logs: str | Path, sim_summary: str | Path,
                               output: str | Path) -> dict:
    """Validate exported PA3 runs, retain failures, and compare only matching protocols.

    Camera/robot provenance is a declaration in the captured log, not an independent
    certification of physical execution. Missing/legacy metadata never becomes zero error.
    """
    simulation = json.loads(Path(sim_summary).read_text(encoding="utf-8"))
    if (simulation.get("schema_version") != 1 or simulation.get("mode") != "rendered_simulation"
            or not isinstance(simulation.get("rows"), list)):
        raise ValueError("Expected rendered simulation control summary")
    destination = Path(output)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Use an empty output directory to preserve earlier summaries")
    root = Path(logs)
    files = sorted(root.rglob("*.json")) if root.is_dir() else [root] if root.is_file() else []
    rows, issues, pending = [], [], []
    seen: dict[str, str] = {}
    for path in files:
        try:
            exported = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(exported, dict):
                raise TypeError("Log must be a JSON object")
            candidates = [*exported.get("archived_runs", []),
                          {k:v for k,v in exported.items() if k != "archived_runs"}]
        except (OSError, ValueError, TypeError) as exc:
            issues.append({"file": str(path), "error": str(exc)})
            continue
        for data in candidates:
            try:
                if data.get("schema_version") != 2:
                    raise ValueError("Legacy/missing run schema; cannot establish trial boundaries")
                if data.get("outcome") in ("not_started", "running"):
                    pending.append({"file": str(path), "run_id": data.get("run_id"), "outcome": data["outcome"]})
                    continue
                if data.get("outcome") not in ("goal_reached", "failed", "stopped"):
                    raise ValueError("Invalid terminal outcome")
                capture = data["capture_source"]
                hardware = data["hardware_mode"]
                if capture not in ("phone_browser", "ip_camera", "usb_camera") or hardware not in ("virtual_arena", "wifi", "serial"):
                    raise ValueError("Log is mock/shadow/synthetic or camera provenance is unverified")
                run = data["run_id"]
                if not isinstance(run, str) or not run:
                    raise ValueError("Missing run_id")
                encoded = json.dumps(data, sort_keys=True, allow_nan=False)
                if run in seen:
                    if seen[run] != encoded:
                        raise ValueError("Conflicting copies of the same run_id")
                    continue
                timestamp = datetime.fromisoformat(data["started_at"])
                if timestamp.tzinfo is None:
                    raise ValueError("Run timestamp requires a timezone")
                raw = data["maze"]
                if not all(type(v) is bool for row in raw["walls"] for v in row):
                    raise ValueError("Maze walls must be booleans")
                maze = MazeMap(tuple(tuple(row) for row in raw["walls"]), tuple(raw["start"]), tuple(raw["goal"]))
                if maze_id(maze) != data["maze_id"]:
                    raise ValueError("Maze hash mismatch")
                control = ClosedLoopConfig(**data["control_config"])
                records = data["telemetry"]
                if not isinstance(records, list) or not records:
                    raise ValueError("Completed run has no telemetry")
                times = [t["timestamp_s"] for t in records]
                latencies = [t["latency_ms"] for t in records]
                if (not all(math.isfinite(t) for t in times) or times != sorted(times)
                        or not all(math.isfinite(v) and v >= 0 for v in latencies)):
                    raise ValueError("Invalid timestamps/processing latencies")
                success = data["outcome"] == "goal_reached"
                if success and not any(t["state"] == "GOAL_REACHED" for t in records):
                    raise ValueError("Success has no GOAL_REACHED evidence")
                for key in ("commands_sent", "recoveries", "frame_count"):
                    if type(data[key]) is not int or data[key] < 0:
                        raise ValueError(f"Invalid {key}")
                elapsed = data["elapsed_s"]
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("Completed run needs positive elapsed_s")
                meta = data.get("run_metadata", {})
                matches = [row for row in simulation["rows"] if row["mode"] == "closed"
                           and row["maze_id"] == data["maze_id"] and row["planner"] == data["planner"]
                           and row["condition"] == meta.get("condition") and row["noise_seed"] == meta.get("noise_seed")]
                comparable = (bool(matches) and meta.get("protocol_id") == simulation["protocol_id"]
                              and asdict(control) == simulation["control_config"]
                              and data["calibration"]["cell_size_m"] == simulation["kinematics"]["cell_size_m"])
                camera_fps = ((len(times)-1)/(times[-1]-times[0]) if times[-1] > times[0] else None)
                rows.append({"run_id": run, "file": str(path), "environment": "phone_hil" if hardware == "virtual_arena" else "real",
                             "capture_source": capture, "maze_id": data["maze_id"], "planner": data["planner"],
                             "condition": meta.get("condition"), "noise_seed": meta.get("noise_seed"),
                             "outcome": data["outcome"], "success": success, "comparable": comparable,
                             "commands_sent": data["commands_sent"], "recoveries": data["recoveries"],
                             "latency_ms": statistics.mean(latencies), "camera_fps": camera_fps,
                             "elapsed_s": elapsed,
                             "comparison_issue": None if comparable else "Unmatched map/planner/condition/seed/protocol/control/cell scale"})
                seen[run] = encoded
            except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
                issues.append({"file": str(path), "error": str(exc)})
    metrics = ("commands_sent", "recoveries", "latency_ms", "camera_fps")
    groups = aggregate_rows(rows, ("environment", "maze_id", "condition", "planner", "noise_seed", "comparable"), metrics)
    gaps = []
    for group in groups:
        if not group["comparable"]:
            continue
        sim_rows = [r for r in simulation["rows"] if r["mode"] == "closed"
                    and all(r[key] == group[key] for key in ("maze_id", "condition", "planner", "noise_seed"))]
        item = {key:group[key] for key in ("environment", "maze_id", "condition", "planner", "noise_seed", "runs")}
        sim_rate = statistics.mean(r["success"] for r in sim_rows)
        item.update(sim_success_rate=sim_rate, measured_success_rate=group["success_rate"],
                    success_rate_gap=group["success_rate"]-sim_rate)
        for metric in metrics:
            values = [r[metric] for r in sim_rows if r.get(metric) is not None]
            baseline = statistics.mean(values) if values else None
            measured = group[f"{metric}_mean"]
            item.update({f"sim_{metric}": baseline, f"measured_{metric}": measured,
                         f"gap_{metric}": measured-baseline if measured is not None and baseline is not None else None})
        gaps.append(item)
    destination.mkdir(parents=True, exist_ok=True)
    result = {"schema_version": 1, "timestamp": datetime.now(UTC).isoformat(),
              "status": "measured_logs_available" if rows else "waiting_for_physical_experiment",
              "provenance": "Captured log declarations; physical setup must be verified by the experimenter",
              "gap_definition": "measured minus simulation; success rate in fraction units",
              "rows": rows, "aggregate": groups, "gaps": gaps, "issues": issues, "pending": pending}
    _json(destination / "sim_to_real_summary.json", result)
    for name, content in (("measured_runs.csv",rows),("sim_to_real_gap.csv",gaps)):
        (destination/name).write_text(rows_to_csv(content) or "run_id\n",encoding="utf-8")
    return result
