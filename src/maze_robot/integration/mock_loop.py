"""Mock closed-loop integration: grid route -> pose/controller -> mock transport.

Discrete simulation only: does not model robot dynamics or claim real-world accuracy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

from maze_robot.control.proportional import Command, Pose2D, decide_control
from maze_robot.core.maze import Cell, MazeMap
from maze_robot.hardware.transport import MockTransport


@dataclass(frozen=True)
class IntegrationResult:
    success: bool
    commands: tuple[Command, ...]
    visited: tuple[Cell, ...]
    reason: str


def cell_to_world(maze: MazeMap, cell: Cell, cell_size_m: float = 1.0) -> tuple[float, float]:
    if not maze.is_free(cell) or not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("Cell must be free, size positive")
    return ((cell[1] + 0.5) * cell_size_m,
            (maze.rows - cell[0] - 0.5) * cell_size_m)


def run_mock_closed_loop(maze: MazeMap, path: list[Cell], *,
                         cell_size_m: float = 1.0, max_commands: int = 500,
                         force_stale_pose: bool = False) -> IntegrationResult:
    """Run a valid grid path using synthetic pose and 90-degree turn/1-cell mock motion."""
    if not path or path[0] != maze.start or path[-1] != maze.goal:
        raise ValueError("Expected full start-to-goal route")
    if type(max_commands) is not int or max_commands < 1:
        raise ValueError("Invalid command budget")
    for current, target in pairwise(path):
        if not maze.is_free(target) or abs(current[0]-target[0]) + abs(current[1]-target[1]) != 1:
            raise ValueError("Route has non-adjacent/invalid cell")
    transport = MockTransport()
    visited: list[Cell] = [maze.start]
    x, y = cell_to_world(maze, maze.start, cell_size_m)
    heading = 0.0
    count = 0
    try:
        for cell in path[1:]:
            target = cell_to_world(maze, cell, cell_size_m)
            while True:
                if count >= max_commands:
                    # Emergency STOP is always allowed outside the normal command budget.
                    transport.stop()
                    return IntegrationResult(False, tuple(transport.history),
                                             tuple(visited), "command_budget_exceeded")
                pose = Pose2D(x, y, heading, 5.0 if force_stale_pose else 0.0)
                decision = decide_control(pose, target,
                                          position_tolerance_m=cell_size_m * 0.1)
                transport.send(decision.command)
                count += 1
                if decision.command == Command.STOP:
                    if decision.reason == "target_reached":
                        visited.append(cell)
                        break
                    return IntegrationResult(False, tuple(transport.history),
                                             tuple(visited), decision.reason)
                if decision.command == Command.LEFT:
                    heading = (heading + math.pi/2) % (2*math.pi)
                elif decision.command == Command.RIGHT:
                    heading = (heading - math.pi/2) % (2*math.pi)
                else:
                    # The mock instantly advances to the intended target cell.
                    x, y = target
        transport.stop()
        return IntegrationResult(True, tuple(transport.history), tuple(visited), "goal_reached")
    except Exception:
        transport.stop()
        raise
