"""Model-based Dyna-Q with Prioritized Sweeping, Exploring Starts, and pessimistic init.

Designed for large-scale fixed mazes (up to 100x100) where standard 1-step tabular
Q-learning suffers from slow credit propagation and the negative-return horizon trap
(optimal value V*(d) < 0 whenever step cost -1 exceeds the +100 goal reward).

Reference:
    Moore & Atkeson (1993), "Prioritized Sweeping: Reinforcement Learning with Less Data
    and Less Time"; Sutton & Barto (2018), Section 8.4.
"""

from __future__ import annotations

import heapq
import random

from maze_robot.core.maze import Action, Cell, MazeMap, step_maze
from maze_robot.rl.qlearning import EpisodeStats, QTable, TrainingConfig, TrainingResult


def train_dyna_q_prioritized_sweeping(
    maze: MazeMap,
    *,
    episodes: int,
    seed: int = 42,
    max_steps: int = 16,
    alpha: float = 0.9,
    gamma: float = 0.999,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.1,
    epsilon_decay: float = 0.9995,
    wall_penalty: float = -5.0,
    planning_steps: int = 12,
    theta: float = 1e-4,
    q_init: float = -2000.0,
) -> TrainingResult:
    """Train a tabular policy using Dyna-Q + Prioritized Sweeping with Exploring Starts.

    Returns a standard `TrainingResult` compatible with `maze_robot.rl.checkpoint`
    (`save_policy` / `load_policy`) and `rollout_greedy`.
    """
    if type(planning_steps) is not int or planning_steps < 0:
        raise ValueError("planning_steps must be a non-negative integer")
    if theta < 0:
        raise ValueError("theta must be >= 0")

    config = TrainingConfig(
        episodes=episodes,
        seed=seed,
        max_steps=max_steps,
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        wall_penalty=wall_penalty,
        exploring_starts=True,
    )
    rng = random.Random(seed)
    actions = tuple(Action)
    free_cells: list[Cell] = [
        (r, c) for r in range(maze.rows) for c in range(maze.cols) if maze.is_free((r, c))
    ]
    start_candidates: list[Cell] = [cell for cell in free_cells if cell != maze.goal]

    q_values: QTable = {}
    max_q_cache: dict[Cell, float] = {}
    model: dict[tuple[Cell, Action], tuple[float, Cell, bool]] = {}
    preds: dict[Cell, set[tuple[Cell, Action]]] = {}
    pq: list[tuple[float, int, Cell, Action]] = []
    in_pq: dict[tuple[Cell, Action], float] = {}
    tie = 0
    epsilon = epsilon_start
    successes = 0
    history: list[EpisodeStats] = []

    def get_q(state: Cell, action: Action) -> float:
        return q_values.get((state, action), q_init)

    def get_max_q(state: Cell) -> float:
        return max_q_cache.get(state, q_init)

    def push_priority(state: Cell, action: Action, priority: float) -> None:
        nonlocal tie
        if priority > theta and priority > in_pq.get((state, action), 0.0):
            in_pq[(state, action)] = priority
            tie += 1
            heapq.heappush(pq, (-priority, tie, state, action))

    def process_one_sweeping_update() -> bool:
        while pq:
            neg_p, _, ps, pa = heapq.heappop(pq)
            if in_pq.get((ps, pa), 0.0) == -neg_p:
                del in_pq[(ps, pa)]
                break
        else:
            return False

        pr, ps2, pdone = model[(ps, pa)]
        ptarget = pr + (0.0 if pdone else gamma * get_max_q(ps2))
        pold = get_q(ps, pa)
        q_values[(ps, pa)] = pold + alpha * (ptarget - pold)

        old_ms = get_max_q(ps)
        new_ms = max(get_q(ps, act) for act in actions)
        max_q_cache[ps] = new_ms
        if abs(new_ms - old_ms) > theta:
            for pre_s, pre_a in preds.get(ps, ()):
                rr, _, rdone = model[(pre_s, pre_a)]
                rtarget = rr + (0.0 if rdone else gamma * new_ms)
                push_priority(pre_s, pre_a, abs(rtarget - get_q(pre_s, pre_a)))
        return True

    for episode in range(1, episodes + 1):
        # Deterministic Exploring Starts sweep first, then alternate random cell / start
        if episode <= len(start_candidates):
            current = start_candidates[episode - 1]
        elif start_candidates and (episode % 2 == 1):
            current = rng.choice(start_candidates)
        else:
            current = maze.start

        total_reward = 0.0
        collisions = 0
        steps = 0
        success = current == maze.goal
        truncated = False

        for step_index in range(max_steps):
            if success:
                break
            untried = [act for act in actions if (current, act) not in model]
            if untried:
                action = rng.choice(untried)
            elif rng.random() < epsilon:
                action = rng.choice(actions)
            else:
                best = get_max_q(current)
                action = rng.choice([act for act in actions if get_q(current, act) == best])

            result = step_maze(
                maze,
                current,
                action,
                step_index,
                max_steps=max_steps,
                wall_penalty=wall_penalty,
            )
            next_state = result.position
            done = result.terminated
            reward = result.reward

            model[(current, action)] = (reward, next_state, done)
            if next_state != current:
                preds.setdefault(next_state, set()).add((current, action))

            target = reward + (0.0 if done else gamma * get_max_q(next_state))
            push_priority(current, action, abs(target - get_q(current, action)))

            for _ in range(planning_steps):
                if not process_one_sweeping_update():
                    break

            current = next_state
            total_reward += reward
            collisions += int(result.collided)
            steps += 1
            success, truncated = result.terminated, result.truncated
            if done or truncated:
                break

        successes += int(success)
        history.append(
            EpisodeStats(episode, total_reward, steps, collisions, success, truncated, epsilon)
        )
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    # Drain remaining priority updates so negative-return propagation completes fully
    while process_one_sweeping_update():
        pass

    # Populate any unvisited free (s, a) with q_init so rollout_greedy (default 0.0)
    # never selects an untried wall move over a negative optimal path value.
    for state in start_candidates:
        for action in actions:
            if (state, action) not in q_values:
                q_values[(state, action)] = q_init

    return TrainingResult(q_values, successes, episodes, tuple(history), config)
