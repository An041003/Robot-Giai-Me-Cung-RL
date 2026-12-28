"""Continuous 2D differential-drive robot kinematics inside a MazeMap (M01).

Pure Python/stdlib simulation (no OpenCV/hardware imports) used for:
- Virtual Robot Arena on the PC screen (PA3 camera-in-the-loop HIL).
- Open-loop vs closed-loop disturbance/slip benchmarks without real hardware.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from maze_robot.core.maze import Cell, MazeMap


def _normalize_angle(radians: float) -> float:
    return (radians + math.pi) % (2.0 * math.pi) - math.pi


def cell_center_world(maze: MazeMap, cell: Cell, cell_size_m: float) -> tuple[float, float]:
    """World (x_m, y_m) center of a grid cell (+x right, +y up)."""
    if not maze.is_free(cell) or not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("Cell must be free and cell_size_m positive")
    return (
        (cell[1] + 0.5) * cell_size_m,
        (maze.rows - cell[0] - 0.5) * cell_size_m,
    )


def _in_bounds(maze: MazeMap, cell: Cell) -> bool:
    return 0 <= cell[0] < maze.rows and 0 <= cell[1] < maze.cols


def world_to_cell(maze: MazeMap, x_m: float, y_m: float, cell_size_m: float) -> Cell | None:
    """Map world (x_m, y_m) back to grid (row, col), or None if out of bounds."""
    if not (math.isfinite(x_m) and math.isfinite(y_m) and math.isfinite(cell_size_m)):
        return None
    if cell_size_m <= 0:
        return None
    col = math.floor(x_m / cell_size_m)
    row = math.floor(maze.rows - (y_m / cell_size_m))
    cell = (int(row), int(col))
    return cell if _in_bounds(maze, cell) else None


@dataclass(frozen=True)
class KinematicConfig:
    """Physical parameters for the 2D virtual robot (all SI units)."""

    cell_size_m: float = 0.25
    robot_radius_m: float = 0.06
    max_linear_speed_mps: float = 0.28
    max_angular_speed_rps: float = 2.4
    linear_noise_std: float = 0.0       # fractional std on forward speed
    angular_noise_std: float = 0.0      # fractional std on turn rate
    heading_drift_rad_per_m: float = 0.0  # systematic pull when driving straight
    seed: int = 42

    def __post_init__(self) -> None:
        if not math.isfinite(self.cell_size_m) or self.cell_size_m <= 0:
            raise ValueError("cell_size_m must be finite and positive")
        if not math.isfinite(self.robot_radius_m) or not (
            0 < self.robot_radius_m < self.cell_size_m * 0.48
        ):
            raise ValueError("robot_radius_m must fit inside half a cell")
        if not math.isfinite(self.max_linear_speed_mps) or self.max_linear_speed_mps <= 0:
            raise ValueError("max_linear_speed_mps must be finite and positive")
        if not math.isfinite(self.max_angular_speed_rps) or self.max_angular_speed_rps <= 0:
            raise ValueError("max_angular_speed_rps must be finite and positive")
        if not math.isfinite(self.linear_noise_std) or self.linear_noise_std < 0:
            raise ValueError("linear_noise_std must be finite and >= 0")
        if not math.isfinite(self.angular_noise_std) or self.angular_noise_std < 0:
            raise ValueError("angular_noise_std must be finite and >= 0")
        if not math.isfinite(self.heading_drift_rad_per_m):
            raise ValueError("heading_drift_rad_per_m must be finite")


@dataclass(frozen=True)
class RobotState2D:
    """Snapshot of the virtual robot's ground-truth state."""

    x_m: float
    y_m: float
    theta_rad: float
    active_command: str
    remaining_pulse_s: float
    speed_ratio: float
    wall_collisions: int
    total_commands: int
    elapsed_s: float


class KinematicRobotSim:
    """Continuous 2D robot executing timed FORWARD/BACKWARD/LEFT/RIGHT/STOP pulses inside a maze."""

    VALID_COMMANDS = frozenset({"STOP", "FORWARD", "BACKWARD", "LEFT", "RIGHT"})

    def __init__(self, maze: MazeMap, config: KinematicConfig | None = None) -> None:
        self.maze = maze
        self.config = config or KinematicConfig()
        self._rng = random.Random(self.config.seed)
        self._x_m = 0.0
        self._y_m = 0.0
        self._theta_rad = 0.0
        self._active_cmd = "STOP"
        self._speed_ratio = 0.0
        self._remaining_s = 0.0
        self._collisions = 0
        self._total_commands = 0
        self._elapsed_s = 0.0
        self.reset()

    def reset(self, *, heading_rad: float = 0.0, seed: int | None = None) -> RobotState2D:
        if not math.isfinite(heading_rad):
            raise ValueError("heading_rad must be finite")
        if seed is not None:
            self._rng = random.Random(seed)
        else:
            self._rng = random.Random(self.config.seed)
        self._x_m, self._y_m = cell_center_world(
            self.maze, self.maze.start, self.config.cell_size_m
        )
        self._theta_rad = _normalize_angle(heading_rad)
        self._active_cmd = "STOP"
        self._speed_ratio = 0.0
        self._remaining_s = 0.0
        self._collisions = 0
        self._total_commands = 0
        self._elapsed_s = 0.0
        return self.state()

    def state(self) -> RobotState2D:
        return RobotState2D(
            x_m=self._x_m,
            y_m=self._y_m,
            theta_rad=self._theta_rad,
            active_command=self._active_cmd,
            remaining_pulse_s=self._remaining_s,
            speed_ratio=self._speed_ratio,
            wall_collisions=self._collisions,
            total_commands=self._total_commands,
            elapsed_s=self._elapsed_s,
        )

    def current_cell(self) -> Cell | None:
        return world_to_cell(self.maze, self._x_m, self._y_m, self.config.cell_size_m)

    def set_command(
        self,
        command: str,
        *,
        speed_ratio: float = 0.5,
        duration_s: float = 0.25,
    ) -> RobotState2D:
        cmd = str(command).upper()
        if cmd not in self.VALID_COMMANDS:
            raise ValueError(f"Unsupported command: {command}")
        if not math.isfinite(speed_ratio) or not (0.0 <= speed_ratio <= 1.0):
            raise ValueError("speed_ratio must be in [0, 1]")
        if not math.isfinite(duration_s) or duration_s < 0.0:
            raise ValueError("duration_s must be finite and >= 0")
        self._total_commands += 1
        if cmd == "STOP" or duration_s == 0.0 or speed_ratio == 0.0:
            self._active_cmd = "STOP"
            self._speed_ratio = 0.0
            self._remaining_s = 0.0
        else:
            self._active_cmd = cmd
            self._speed_ratio = float(speed_ratio)
            self._remaining_s = float(duration_s)
        return self.state()

    def stop(self) -> RobotState2D:
        self._active_cmd = "STOP"
        self._speed_ratio = 0.0
        self._remaining_s = 0.0
        return self.state()

    def _collides(self, x_m: float, y_m: float) -> bool:
        s = self.config.cell_size_m
        r = self.config.robot_radius_m
        w_m = self.maze.cols * s
        h_m = self.maze.rows * s
        if x_m - r < 0.0 or x_m + r > w_m or y_m - r < 0.0 or y_m + r > h_m:
            return True
        # Check circle vs wall cell AABB for the local 3x3 neighborhood.
        center_cell = world_to_cell(self.maze, x_m, y_m, s)
        if center_cell is None:
            return True
        cr, cc = center_cell
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = cr + dr, cc + dc
                if not _in_bounds(self.maze, (nr, nc)):
                    continue
                if not self.maze.walls[nr][nc]:
                    continue
                x_min = nc * s
                x_max = (nc + 1) * s
                y_max = (self.maze.rows - nr) * s
                y_min = y_max - s
                closest_x = min(max(x_m, x_min), x_max)
                closest_y = min(max(y_m, y_min), y_max)
                if math.hypot(x_m - closest_x, y_m - closest_y) < r:
                    return True
        return False

    def nudge(
        self,
        *,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dtheta_rad: float = 0.0,
    ) -> RobotState2D:
        """Inject a physical disturbance (e.g., manual push/wheel slip) if collision-free."""
        if not all(math.isfinite(v) for v in (dx_m, dy_m, dtheta_rad)):
            raise ValueError("Disturbance offsets must be finite")
        new_x = self._x_m + dx_m
        new_y = self._y_m + dy_m
        if not self._collides(new_x, new_y):
            self._x_m = new_x
            self._y_m = new_y
        self._theta_rad = _normalize_angle(self._theta_rad + dtheta_rad)
        return self.state()

    def step(self, dt_s: float) -> RobotState2D:
        """Advance continuous physics by `dt_s` seconds (with pulse expiration watchdog)."""
        if not math.isfinite(dt_s) or dt_s < 0:
            raise ValueError("dt_s must be finite and >= 0")
        if dt_s == 0.0:
            return self.state()
        self._elapsed_s += dt_s
        if self._active_cmd == "STOP" or self._remaining_s <= 0.0:
            self._active_cmd = "STOP"
            self._remaining_s = 0.0
            return self.state()

        active_dt = min(dt_s, self._remaining_s)
        self._remaining_s = max(0.0, self._remaining_s - dt_s)

        if self._active_cmd in ("FORWARD", "BACKWARD"):
            move_sign = 1.0 if self._active_cmd == "FORWARD" else -1.0
            noise = (
                self._rng.gauss(0.0, self.config.linear_noise_std)
                if self.config.linear_noise_std > 0
                else 0.0
            )
            speed = max(0.0, self.config.max_linear_speed_mps * self._speed_ratio * (1.0 + noise))
            dist = speed * active_dt
            # Sub-step movement so we never tunnel through thin walls.
            substeps = max(1, math.ceil(dist / max(0.005, self.config.robot_radius_m * 0.25)))
            step_dist = dist / substeps
            for _ in range(substeps):
                nx = self._x_m + move_sign * math.cos(self._theta_rad) * step_dist
                ny = self._y_m + move_sign * math.sin(self._theta_rad) * step_dist
                if self._collides(nx, ny):
                    self._collisions += 1
                    self._active_cmd = "STOP"
                    self._remaining_s = 0.0
                    break
                self._x_m, self._y_m = nx, ny
                if self.config.heading_drift_rad_per_m != 0.0:
                    self._theta_rad = _normalize_angle(
                        self._theta_rad + self.config.heading_drift_rad_per_m * step_dist
                    )
        elif self._active_cmd in ("LEFT", "RIGHT"):
            sign = 1.0 if self._active_cmd == "LEFT" else -1.0
            noise = (
                self._rng.gauss(0.0, self.config.angular_noise_std)
                if self.config.angular_noise_std > 0
                else 0.0
            )
            omega = max(0.0, self.config.max_angular_speed_rps * self._speed_ratio * (1.0 + noise))
            self._theta_rad = _normalize_angle(self._theta_rad + sign * omega * active_dt)

        if self._remaining_s <= 0.0:
            self._active_cmd = "STOP"
            self._speed_ratio = 0.0
        return self.state()

    def run_pulse(
        self,
        command: str,
        *,
        speed_ratio: float = 0.5,
        duration_s: float = 0.25,
        sim_dt_s: float = 0.02,
    ) -> RobotState2D:
        """Convenience helper: apply a timed command and step until completion."""
        if not math.isfinite(sim_dt_s) or sim_dt_s <= 0:
            raise ValueError("sim_dt_s must be finite and positive")
        self.set_command(command, speed_ratio=speed_ratio, duration_s=duration_s)
        if command.upper() == "STOP" or duration_s == 0.0:
            return self.state()
        steps = max(1, math.ceil(duration_s / sim_dt_s))
        dt = duration_s / steps
        for _ in range(steps):
            self.step(dt)
            if self._active_cmd == "STOP":
                break
        return self.state()
