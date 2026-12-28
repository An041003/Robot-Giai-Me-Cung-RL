"""Tabular Q-learning for one fixed maze; pure stdlib demonstration."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from maze_robot.core.maze import Action, Cell, MazeMap, step_maze

QTable = dict[tuple[Cell, Action], float]


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = 2500
    seed: int = 42
    max_steps: int = 100
    alpha: float = 0.20
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    wall_penalty: float = -5.0
    exploring_starts: bool = False

    def __post_init__(self) -> None:
        if type(self.exploring_starts) is not bool:
            raise ValueError("exploring_starts must be a boolean")
        if any(type(v) is not int or v < 1 for v in (self.episodes, self.max_steps)):
            raise ValueError("episodes and max_steps must be positive integers")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        numeric = (self.alpha, self.gamma, self.epsilon_start, self.epsilon_min,
                   self.epsilon_decay, self.wall_penalty)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in numeric):
            raise ValueError("Training parameters must be finite numbers")
        if not (0 < self.alpha <= 1 and 0 <= self.gamma <= 1):
            raise ValueError("Invalid alpha/gamma")
        if not (0 <= self.epsilon_min <= self.epsilon_start <= 1
                and 0 < self.epsilon_decay <= 1):
            raise ValueError("Invalid epsilon schedule")
        if self.wall_penalty > 0:
            raise ValueError("wall_penalty must be <=0")


@dataclass(frozen=True)
class EpisodeStats:
    episode: int
    reward: float
    steps: int
    collisions: int
    success: bool
    truncated: bool
    epsilon: float


@dataclass(frozen=True)
class TrainingResult:
    q_values: QTable
    successes: int
    episodes: int
    history: tuple[EpisodeStats, ...] = ()
    config: TrainingConfig | None = None


def choose_action(q_values: QTable, state: Cell, rng: random.Random, epsilon: float) -> Action:
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be in [0, 1]")
    if rng.random() < epsilon:
        return rng.choice(list(Action))
    best_q = max(q_values.get((state, a), 0.0) for a in Action)
    best_actions = [a for a in Action if q_values.get((state, a), 0.0) == best_q]
    return rng.choice(best_actions)


def train_q_learning(
    maze: MazeMap,
    *,
    episodes: int = 2500,
    seed: int = 42,
    max_steps: int = 100,
    alpha: float = 0.20,
    gamma: float = 0.95,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.995,
    wall_penalty: float = -5.0,
    exploring_starts: bool = False,
) -> TrainingResult:
    config = TrainingConfig(episodes, seed, max_steps, alpha, gamma, epsilon_start,
                            epsilon_min, epsilon_decay, wall_penalty, exploring_starts)
    rng = random.Random(seed)
    start_candidates = (
        [(r, c) for r in range(maze.rows) for c in range(maze.cols)
         if maze.is_free((r, c)) and (r, c) != maze.goal]
        if exploring_starts else []
    )
    q_values: QTable = {}
    epsilon = epsilon_start
    successes = 0
    history: list[EpisodeStats] = []
    for episode in range(1, episodes + 1):
        current = (
            rng.choice(start_candidates)
            if exploring_starts and start_candidates and (episode % 2 == 1)
            else maze.start
        )
        total_reward = 0.0
        collisions = 0
        steps = 0
        success = current == maze.goal
        truncated = False
        for step_index in range(max_steps):
            if success:
                break
            action = choose_action(q_values, current, rng, epsilon)
            result = step_maze(
                maze, current, action, step_index, max_steps=max_steps, wall_penalty=wall_penalty
            )
            old_q = q_values.get((current, action), 0.0)
            next_max_q = (
                0.0 if result.terminated else max(q_values.get((result.position, a), 0.0) for a in Action)
            )
            # Truncation ends the episode too: don't bootstrap past the evaluation horizon.
            if result.truncated:
                next_max_q = 0.0
            target = result.reward + gamma * next_max_q
            q_values[(current, action)] = old_q + alpha * (target - old_q)
            current = result.position
            total_reward += result.reward
            collisions += int(result.collided)
            steps += 1
            success, truncated = result.terminated, result.truncated
            if result.terminated:
                break
            if result.truncated:
                break
        successes += int(success)
        history.append(EpisodeStats(episode, total_reward, steps, collisions,
                                    success, truncated, epsilon))
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
    return TrainingResult(q_values, successes, episodes, tuple(history), config)


def rollout_greedy(
    maze: MazeMap, q_values: QTable, *, max_steps: int = 100
) -> tuple[list[Cell], bool]:
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    position = maze.start
    route = [position]
    if position == maze.goal:
        return route, True
    for step_index in range(max_steps):
        # Explicit stable tie-break for deterministic evaluation.
        best_action = max(Action, key=lambda a: q_values.get((position, a), 0.0))
        result = step_maze(maze, position, best_action, step_index, max_steps=max_steps)
        position = result.position
        route.append(position)
        if result.terminated:
            return route, True
        if result.truncated:
            return route, False
    return route, False
