"""Headless fixed-maze experiments shared by CLI and Streamlit; stdlib only."""
from __future__ import annotations

import csv
import io
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

from maze_robot.core.maze import Action, Cell, MazeMap
from maze_robot.planning.astar import astar_path
from maze_robot.planning.bfs import shortest_path
from maze_robot.rl.checkpoint import ENVIRONMENT_VERSION, maze_data, maze_id, save_policy
from maze_robot.rl.qlearning import TrainingConfig, TrainingResult, rollout_greedy, train_q_learning


@dataclass(frozen=True)
class Evaluation:
    map_id: str
    algorithm: str
    seed: int
    max_steps: int
    success: bool
    reason: str
    action_steps: int
    path_length: int
    collisions: int
    reward: float
    shortest_steps: int | None
    path_efficiency: float | None
    evaluation_seconds: float
    training_seconds: float = 0.0


@dataclass(frozen=True)
class ExperimentResult:
    config: TrainingConfig
    training: TrainingResult | None
    evaluations: tuple[Evaluation, ...]
    routes: dict[str, list[Cell]]


def git_revision() -> str | None:
    """Return a verified object ID, including None for an unborn repository."""
    try:
        result = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], check=False,
            capture_output=True, text=True, timeout=3, cwd=Path(__file__).resolve().parents[3])
    except (OSError, subprocess.TimeoutExpired):
        return None
    revision = result.stdout.strip()
    if (result.returncode != 0 or len(revision) not in (40, 64)
            or any(ch not in "0123456789abcdefABCDEF" for ch in revision)):
        return None
    return revision


def score_route(maze: MazeMap, route: list[Cell], *, algorithm: str,
                config: TrainingConfig, evaluation_seconds: float = 0.0,
                training_seconds: float = 0.0) -> Evaluation:
    """Score attempted actions separately from actual cell transitions.

    Adjacent moves and repeated cells (collisions) are allowed. All algorithms
    use the same action budget; shortest_steps remains the full BFS reference.
    """
    reference = shortest_path(maze)
    if not route or route[0] != maze.start:
        raise ValueError("Evaluation route must start at maze.start")
    if len(route) - 1 > config.max_steps:
        raise ValueError("Evaluation route exceeds max_steps")
    deltas = {(-1, 0): Action.UP, (1, 0): Action.DOWN,
              (0, -1): Action.LEFT, (0, 1): Action.RIGHT}
    reward = 0.0
    collisions = 0
    moves = 0
    for before, after in pairwise(route):
        if not maze.is_free(after) or before == maze.goal:
            raise ValueError("Invalid evaluation route")
        delta = (after[0] - before[0], after[1] - before[1])
        if delta == (0, 0):
            collisions += 1
            reward += -1.0 + config.wall_penalty
        elif delta in deltas:
            moves += 1
            reward += 100.0 if after == maze.goal else -1.0
        else:
            raise ValueError("Non-adjacent evaluation route")
    success = route[-1] == maze.goal
    shortest = len(reference) - 1 if reference is not None else None
    efficiency = ((1.0 if shortest == 0 else shortest / moves)
                  if success and shortest is not None else None)
    reason = ("goal_reached" if success else "no_path" if reference is None
              else "step_limit" if len(route) - 1 == config.max_steps else "incomplete_route")
    return Evaluation(maze_id(maze), algorithm, config.seed, config.max_steps, success,
                      reason, len(route) - 1, moves, collisions, reward, shortest,
                      efficiency, evaluation_seconds, training_seconds)


def evaluate_policy(maze: MazeMap, training: TrainingResult, *,
                    max_steps: int | None = None) -> tuple[Evaluation, list[Cell]]:
    if training.config is None:
        raise ValueError("Evaluation requires saved training configuration")
    config_data = asdict(training.config)
    if max_steps is not None:
        config_data["max_steps"] = max_steps
    config = TrainingConfig(**config_data)
    started = time.perf_counter()
    route, _ = rollout_greedy(maze, training.q_values, max_steps=config.max_steps)
    elapsed = time.perf_counter() - started
    return score_route(maze, route, algorithm="Q-Learning", config=config,
                       evaluation_seconds=elapsed), route


def run_experiment(maze: MazeMap, config: TrainingConfig) -> ExperimentResult:
    """Train one fresh table per maze/seed, evaluate greedy with no BFS fallback.

    No-path maps are logged explicitly and training is skipped. This measures
    per-map learning, not transfer/generalization to previously unseen maps.
    """
    rows = []
    routes = {}
    reference = None
    for name, planner in (("BFS", shortest_path), ("A*", astar_path)):
        started = time.perf_counter()
        path = planner(maze)
        elapsed = time.perf_counter() - started
        if name == "BFS":
            reference = path
        route = path[:config.max_steps + 1] if path is not None else [maze.start]
        routes[name] = route
        rows.append(score_route(maze, route, algorithm=name, config=config,
                                evaluation_seconds=elapsed))
    training = None
    training_seconds = 0.0
    started = time.perf_counter()
    if reference is not None:
        training = train_q_learning(maze, **asdict(config))
        training_seconds = time.perf_counter() - started
        evaluation, route = evaluate_policy(maze, training)
        rows.append(Evaluation(**{**asdict(evaluation), "training_seconds": training_seconds}))
        routes["Q-Learning"] = route
    else:
        routes["Q-Learning"] = [maze.start]
        rows.append(score_route(maze, [maze.start], algorithm="Q-Learning", config=config))
    return ExperimentResult(config, training, tuple(rows), routes)


def rows_to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def write_experiment(output_root: str | Path, maze: MazeMap,
                     experiment: ExperimentResult) -> Path:
    """Create a unique run directory so failures and previous runs are retained."""
    run_id = uuid4().hex
    destination = Path(output_root) / run_id
    destination.mkdir(parents=True, exist_ok=False)
    commit = git_revision()
    timestamp = datetime.now(UTC).isoformat()
    packages = {}
    for name in ("gymnasium", "pygame", "numpy", "opencv-contrib-python", "streamlit"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    rows = [{"run_id": run_id, "timestamp": timestamp, **asdict(row)}
            for row in experiment.evaluations]
    report = {"schema_version": 1, "run_id": run_id, "timestamp": timestamp,
              "mode": "simulation", "environment_version": ENVIRONMENT_VERSION,
              "git_commit": commit, "python": platform.python_version(),
              "platform": platform.platform(), "packages": packages,
              "map_id": maze_id(maze), "maze": maze_data(maze),
              "config": asdict(experiment.config),
              "reward": {"step_penalty": -1, "goal_reward": 100,
                         "wall_penalty_extra": experiment.config.wall_penalty},
              "evaluation_epsilon": 0, "scope": "fixed_maze_retraining",
              "training_skipped": experiment.training is None,
              "evaluations": rows, "routes": experiment.routes}
    (destination / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                            encoding="utf-8")
    (destination / "evaluation.csv").write_text(rows_to_csv(rows), encoding="utf-8")
    if experiment.training is not None:
        training = experiment.training
        save_policy(destination / "policy.json", maze, training)
        (destination / "training.csv").write_text(
            rows_to_csv([asdict(entry) for entry in training.history]), encoding="utf-8")
    return destination
