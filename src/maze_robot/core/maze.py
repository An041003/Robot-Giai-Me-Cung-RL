"""Grid contracts and a stdlib-only transition function for a fixed maze.

Coordinates are (row, col), with row increasing downwards, col to the right.
This demo is not a Gymnasium implementation (the full MazeEnv is planned).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


DELTAS = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}

Cell = tuple[int, int]


@dataclass(frozen=True)
class MazeMap:
    walls: tuple[tuple[bool, ...], ...]
    start: Cell
    goal: Cell

    def __post_init__(self) -> None:
        if not self.walls or not self.walls[0]:
            raise ValueError("Maze must be non-empty")
        width = len(self.walls[0])
        if any(len(row) != width for row in self.walls):
            raise ValueError("Maze must be rectangular")
        if not self.is_free(self.start) or not self.is_free(self.goal):
            raise ValueError("Start and goal must be in free cells")

    @property
    def rows(self) -> int:
        return len(self.walls)

    @property
    def cols(self) -> int:
        return len(self.walls[0])

    def is_free(self, cell: Cell) -> bool:
        row, col = cell
        return 0 <= row < self.rows and 0 <= col < self.cols and not self.walls[row][col]

    def move(self, cell: Cell, action: Action) -> tuple[Cell, bool]:
        drow, dcol = DELTAS[Action(action)]
        candidate = (cell[0] + drow, cell[1] + dcol)
        if self.is_free(candidate):
            return candidate, False
        return cell, True

    @classmethod
    def from_ascii(cls, text: str) -> MazeMap:
        """Parse #=wall, .=free, S=start, G=goal; reject unknown symbols."""
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        if not lines or any(len(line) != len(lines[0]) for line in lines):
            raise ValueError("ASCII maze must be non-empty and rectangular")
        if any(symbol not in "#.SG" for line in lines for symbol in line):
            raise ValueError("ASCII maze uses only # . S G")
        starts = [(r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "S"]
        goals = [(r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch == "G"]
        if len(starts) != 1 or len(goals) != 1:
            raise ValueError("Expected exactly one S and one G")
        walls = tuple(tuple(ch == "#" for ch in line) for line in lines)
        return cls(walls=walls, start=starts[0], goal=goals[0])


@dataclass(frozen=True)
class StepResult:
    position: Cell
    reward: float
    terminated: bool
    truncated: bool
    collided: bool


def step_maze(
    maze: MazeMap,
    position: Cell,
    action: Action,
    steps_taken: int,
    *,
    max_steps: int = 100,
    step_penalty: float = -1.0,
    wall_penalty: float = -5.0,
    goal_reward: float = 100.0,
) -> StepResult:
    """Advance one step. Wall penalty is extra to the ordinary step cost."""
    if steps_taken < 0 or max_steps < 1:
        raise ValueError("Invalid steps_taken or max_steps")
    if not maze.is_free(position):
        raise ValueError("Current cell is invalid")
    if position == maze.goal:
        raise ValueError("Cannot step an already-terminated episode")
    next_position, collided = maze.move(position, Action(action))
    terminated = next_position == maze.goal
    truncated = not terminated and steps_taken + 1 >= max_steps
    reward = goal_reward if terminated else step_penalty + (wall_penalty if collided else 0)
    return StepResult(next_position, reward, terminated, truncated, collided)
