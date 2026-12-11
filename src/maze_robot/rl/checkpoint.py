"""Versioned JSON policies bound to one exact maze/start/goal and action contract."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from maze_robot.core.maze import Action, MazeMap
from maze_robot.rl.qlearning import EpisodeStats, TrainingConfig, TrainingResult

ENVIRONMENT_VERSION = "grid-v1"
ACTION_MAPPING = {action.name: int(action) for action in Action}


def maze_data(maze: MazeMap) -> dict:
    return {"walls": [list(row) for row in maze.walls],
            "start": list(maze.start), "goal": list(maze.goal)}


def maze_id(maze: MazeMap) -> str:
    encoded = json.dumps(maze_data(maze), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SavedPolicy:
    maze: MazeMap
    training: TrainingResult


def policy_to_json(maze: MazeMap, result: TrainingResult) -> str:
    if result.config is None:
        raise ValueError("Policy requires the original training configuration")
    data = {"schema_version": 1, "algorithm": "q_learning",
            "environment_version": ENVIRONMENT_VERSION, "action_mapping": ACTION_MAPPING,
            "created_at": datetime.now(UTC).isoformat(),
            "maze_id": maze_id(maze), "maze": maze_data(maze),
            "config": asdict(result.config), "successes": result.successes,
            "history": [asdict(item) for item in result.history],
            "q_values": [[cell[0], cell[1], int(action), value]
                         for (cell, action), value in sorted(result.q_values.items())]}
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False)
    policy_from_json(encoded, expected_maze=maze)
    return encoded


def policy_from_json(text: str | bytes, *, expected_maze: MazeMap | None = None) -> SavedPolicy:
    """Reject corrupt, incompatible and wrong-maze policies before inference."""
    try:
        data = json.loads(text)
        if (type(data["schema_version"]) is not int or data["schema_version"] != 1
                or data["algorithm"] != "q_learning"
                or data["environment_version"] != ENVIRONMENT_VERSION
                or data["action_mapping"] != ACTION_MAPPING):
            raise ValueError("Incompatible policy version/action mapping")
        if any(type(v) is not int for v in data["action_mapping"].values()):
            raise ValueError("Action mapping must contain integers")
        raw = data["maze"]
        if not all(isinstance(row, list) and all(type(v) is bool for v in row)
                   for row in raw["walls"]):
            raise ValueError("Policy walls must be booleans")
        for endpoint in (raw["start"], raw["goal"]):
            if len(endpoint) != 2 or any(type(v) is not int for v in endpoint):
                raise ValueError("Policy endpoints must be integer cells")
        maze = MazeMap(tuple(tuple(row) for row in raw["walls"]),
                       tuple(raw["start"]), tuple(raw["goal"]))
        if data["maze_id"] != maze_id(maze):
            raise ValueError("Policy maze hash does not match its map")
        if expected_maze is not None and maze_id(expected_maze) != maze_id(maze):
            raise ValueError("Policy belongs to a different maze/start/goal")
        config = TrainingConfig(**data["config"])
        q_values = {}
        for row, col, action, value in data["q_values"]:
            if any(type(v) is not int for v in (row, col, action)):
                raise ValueError("Q-table cell/action must be integers")
            key = ((row, col), Action(action))
            if (not maze.is_free(key[0]) or key in q_values
                    or type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError("Invalid/duplicate Q-table entry")
            q_values[key] = float(value)
        history = tuple(EpisodeStats(**entry) for entry in data["history"])
        if len(history) != config.episodes:
            raise ValueError("Incomplete training history")
        for index, entry in enumerate(history, 1):
            if (type(entry.episode) is not int or entry.episode != index
                    or type(entry.steps) is not int or not 0 <= entry.steps <= config.max_steps
                    or type(entry.collisions) is not int or not 0 <= entry.collisions <= entry.steps
                    or type(entry.success) is not bool or type(entry.truncated) is not bool
                    or entry.success == entry.truncated
                    or not math.isfinite(entry.reward) or not math.isfinite(entry.epsilon)
                    or not 0 <= entry.epsilon <= 1):
                raise ValueError("Invalid episode history")
        successes = data["successes"]
        if type(successes) is not int or successes != sum(item.success for item in history):
            raise ValueError("Invalid training success count")
        return SavedPolicy(maze, TrainingResult(q_values, successes, config.episodes,
                                               history, config))
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid policy file") from exc


def save_policy(path: str | Path, maze: MazeMap, result: TrainingResult) -> None:
    encoded = policy_to_json(maze, result)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(encoded, encoding="utf-8")


def load_policy(path: str | Path, *, expected_maze: MazeMap | None = None) -> SavedPolicy:
    return policy_from_json(Path(path).read_text(encoding="utf-8"), expected_maze=expected_maze)
