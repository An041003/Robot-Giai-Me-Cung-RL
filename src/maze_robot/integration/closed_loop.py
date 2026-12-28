"""Unified camera-feedback closed-loop navigator (M07).

Shared identically across:
- Virtual Robot Arena + Phone Camera HIL (PA3)
- IP Webcam / USB Webcam + Virtual Arena or Real Robot
- Headless kinematic open-loop vs closed-loop disturbance benchmarks
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from maze_robot.control.proportional import Command, Pose2D, decide_control, normalize_angle
from maze_robot.core.maze import Action, Cell, MazeMap
from maze_robot.hardware.transports import TimedCommand
from maze_robot.integration.hil_display import display_font, display_message
from maze_robot.planning.astar import astar_path
from maze_robot.planning.bfs import shortest_path
from maze_robot.sim.kinematics import cell_center_world, world_to_cell
from maze_robot.vision.calibration import (
    CalibrationConfig,
    DetectedMarker,
    WorldPoseEstimate,
    compute_homography_world_to_px,
    marker_to_world_pose,
)
from maze_robot.vision.roi import FrameGeometry, detect_packet_markers


class NavigatorState(str, Enum):
    IDLE = "IDLE"
    NAVIGATING = "NAVIGATING"
    RECOVERING = "RECOVERING"
    GOAL_REACHED = "GOAL_REACHED"
    EMERGENCY_STOPPED = "EMERGENCY_STOPPED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class ClosedLoopConfig:
    """Move-and-look safety and timing parameters for closed-loop visual control."""

    position_tolerance_m: float = 0.045
    heading_tolerance_rad: float = 0.22
    max_pose_age_s: float = 0.6
    max_missing_frames: int = 12
    confirm_frames: int = 2
    max_commands: int = 300
    min_pulse_s: float = 0.08
    max_pulse_s: float = 0.35
    settle_time_s: float = 0.12
    forward_speed_ratio: float = 0.45
    turn_speed_ratio: float = 0.40
    linear_speed_estimate_mps: float = 0.28
    angular_speed_estimate_rps: float = 2.4
    stall_max_attempts: int = 0
    stall_min_progress_m: float = 0.015
    stall_min_turn_rad: float = 0.08
    backup_pulse_s: float = 0.25

    def __post_init__(self) -> None:
        positives = (
            self.position_tolerance_m,
            self.heading_tolerance_rad,
            self.max_pose_age_s,
            self.min_pulse_s,
            self.max_pulse_s,
            self.linear_speed_estimate_mps,
            self.angular_speed_estimate_rps,
            self.stall_min_progress_m,
            self.stall_min_turn_rad,
            self.backup_pulse_s,
        )
        if not all(math.isfinite(v) and v > 0 for v in positives):
            raise ValueError("Positive finite closed-loop parameters required")
        if self.min_pulse_s > self.max_pulse_s:
            raise ValueError("min_pulse_s must be <= max_pulse_s")
        if not math.isfinite(self.settle_time_s) or self.settle_time_s < 0:
            raise ValueError("settle_time_s must be finite and >= 0")
        if not (0 < self.forward_speed_ratio <= 1.0) or not (0 < self.turn_speed_ratio <= 1.0):
            raise ValueError("speed ratios must be in (0, 1]")
        if any(type(v) is not int or v < 1 for v in
               (self.max_missing_frames, self.confirm_frames, self.max_commands)):
            raise ValueError("counts must be positive integers")
        if type(self.stall_max_attempts) is not int or self.stall_max_attempts < 0:
            raise ValueError("stall_max_attempts must be a non-negative integer")


@dataclass(frozen=True)
class StepTelemetry:
    """Single closed-loop camera/control tick record."""

    timestamp_s: float
    state: str
    x_m: float | None
    y_m: float | None
    theta_rad: float | None
    current_cell: Cell | None
    target_cell: Cell | None
    command: str
    reason: str
    duration_s: float
    latency_ms: float
    markers_found: tuple[int, ...]
    recoveries: int

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["current_cell"] = list(self.current_cell) if self.current_cell is not None else None
        raw["target_cell"] = list(self.target_cell) if self.target_cell is not None else None
        raw["markers_found"] = list(self.markers_found)
        return raw


def _send_safe_command(transport: Any, cmd: TimedCommand) -> None:
    if cmd.command == Command.STOP:
        transport.stop()
        return
    if hasattr(transport, "send_timed"):
        transport.send_timed(cmd)
    else:
        transport.send(cmd.command)


def _select_q_next_cell(
    maze: MazeMap,
    cell: Cell,
    q_values: dict[tuple[Cell, int], float],
) -> Cell | None:
    """Choose the best adjacent free cell from a Q-table without silently falling back to BFS."""
    if cell == maze.goal:
        return cell
    best_action = max(range(4), key=lambda a: q_values.get((cell, a), 0.0))
    nxt, collided = maze.move(cell, Action(best_action))
    if collided or nxt == cell:
        return None
    return nxt


def plan_next_cell(
    maze: MazeMap,
    current_cell: Cell,
    *,
    planner: str = "bfs",
    q_values: dict[tuple[Cell, int], float] | None = None,
) -> tuple[Cell | None, list[Cell] | None]:
    """Compute the immediate next target cell and full planned path from current_cell."""
    if not maze.is_free(current_cell):
        return None, None
    if current_cell == maze.goal:
        return maze.goal, [maze.goal]
    mode = planner.lower()
    if mode == "qlearning":
        if q_values is None:
            return None, None
        nxt = _select_q_next_cell(maze, current_cell, q_values)
        if nxt is None:
            return None, None
        # Trace greedy path for overlay visualization only; stop on loop/collision.
        path: list[Cell] = [current_cell]
        seen = {current_cell}
        cur = current_cell
        for _ in range(maze.rows * maze.cols):
            step = _select_q_next_cell(maze, cur, q_values)
            if step is None or step in seen:
                break
            path.append(step)
            seen.add(step)
            cur = step
            if cur == maze.goal:
                break
        return nxt, path
    sub_maze = MazeMap(walls=maze.walls, start=current_cell, goal=maze.goal)
    path = astar_path(sub_maze) if mode == "astar" else shortest_path(sub_maze)
    if not path or len(path) < 2:
        return None, path
    return path[1], path


class ClosedLoopNavigator:
    """State-machine visual feedback navigator supporting online disturbance recovery."""

    def __init__(
        self,
        maze: MazeMap,
        calibration: CalibrationConfig,
        transport: Any,
        *,
        config: ClosedLoopConfig | None = None,
        planner: str = "bfs",
        q_values: dict[tuple[Cell, int], float] | None = None,
    ) -> None:
        if planner.lower() not in ("bfs", "astar", "qlearning"):
            raise ValueError(f"Unsupported planner: {planner}")
        if (maze.rows, maze.cols) != (calibration.rows, calibration.cols):
            raise ValueError("Calibration grid must match maze dimensions")
        self.maze = maze
        self.calibration = calibration
        self.transport = transport
        self.config = config or ClosedLoopConfig(
            position_tolerance_m=max(0.02, calibration.cell_size_m * 0.18)
        )
        self.planner = planner.lower()
        self.q_values = q_values
        self.state = NavigatorState.IDLE
        self.missing_streak = 0
        self.goal_confirm_streak = 0
        self.commands_sent = 0
        self.recoveries = 0
        self.visited_cells: list[Cell] = []
        self.telemetry: list[StepTelemetry] = []
        self.last_path: list[Cell] | None = None
        self.last_target_cell: Cell | None = None
        self._next_actuate_s = 0.0
        self._expected_cell: Cell | None = maze.start
        self._seq = 0
        self._target_confirm_streak = 0
        self._last_motion_cmd: Command | None = None
        self._last_motion_pose: tuple[float, float, float] | None = None
        self._stall_streak = 0
        self.failure_reason: str | None = None

    def reset_session(self) -> None:
        self.transport.stop()
        self.state = NavigatorState.IDLE
        self.missing_streak = 0
        self.goal_confirm_streak = 0
        self.commands_sent = 0
        self.recoveries = 0
        self.visited_cells.clear()
        self.telemetry.clear()
        self.last_path = None
        self.last_target_cell = None
        self._next_actuate_s = 0.0
        self._expected_cell = self.maze.start
        self._seq = 0
        self._target_confirm_streak = 0
        self._last_motion_cmd = None
        self._last_motion_pose = None
        self._stall_streak = 0
        self.failure_reason = None

    def emergency_stop(self) -> None:
        self.state = NavigatorState.EMERGENCY_STOPPED
        self.transport.stop()

    def _compute_pulse_duration(
        self,
        command: Command,
        distance_m: float,
        heading_error_rad: float,
    ) -> tuple[float, float]:
        cfg = self.config
        if command == Command.FORWARD:
            est_speed = max(0.05, cfg.linear_speed_estimate_mps * cfg.forward_speed_ratio)
            raw = (distance_m * 0.85) / est_speed
            dur = min(cfg.max_pulse_s, max(cfg.min_pulse_s, raw))
            return cfg.forward_speed_ratio, dur
        if command == Command.BACKWARD:
            dur = min(cfg.max_pulse_s, max(cfg.min_pulse_s, cfg.backup_pulse_s))
            return cfg.forward_speed_ratio, dur
        if command in (Command.LEFT, Command.RIGHT):
            est_omega = max(0.2, cfg.angular_speed_estimate_rps * cfg.turn_speed_ratio)
            raw = (abs(heading_error_rad) * 0.85) / est_omega
            dur = min(cfg.max_pulse_s, max(cfg.min_pulse_s, raw))
            return cfg.turn_speed_ratio, dur
        return 0.0, 0.0

    def process_pose(
        self, estimate: WorldPoseEstimate | None, **kwargs: Any,
    ) -> StepTelemetry:
        """Fail closed on controller/transport exceptions; reset is required to resume."""
        try:
            return self._process_pose(estimate, **kwargs)
        except Exception:
            self.state = NavigatorState.FAILED
            self.failure_reason = "control_or_transport_error"
            self.transport.stop()
            raise

    def _process_pose(
        self,
        estimate: WorldPoseEstimate | None,
        *,
        now_s: float | None = None,
        markers_found: tuple[int, ...] = (),
        latency_ms: float = 0.0,
        auto_actuate: bool = True,
    ) -> StepTelemetry:
        """Advance one closed-loop control tick from a calibrated world pose estimate."""
        now = time.monotonic() if now_s is None else float(now_s)
        if not math.isfinite(now):
            raise ValueError("Control timestamp must be finite")

        if self.state in (NavigatorState.EMERGENCY_STOPPED, NavigatorState.GOAL_REACHED,
                          NavigatorState.FAILED):
            record = StepTelemetry(
                timestamp_s=now,
                state=self.state.value,
                x_m=estimate.x_m if estimate else None,
                y_m=estimate.y_m if estimate else None,
                theta_rad=estimate.theta_rad if estimate else None,
                current_cell=None,
                target_cell=self.last_target_cell,
                command=Command.STOP.value,
                reason=self.failure_reason or self.state.value.lower(),
                duration_s=0.0,
                latency_ms=latency_ms,
                markers_found=markers_found,
                recoveries=self.recoveries,
            )
            self.telemetry.append(record)
            return record

        if estimate is None:
            self.missing_streak += 1
            self.goal_confirm_streak = 0
            if auto_actuate:
                self.transport.stop()
            if self.missing_streak >= self.config.max_missing_frames:
                self.state = NavigatorState.FAILED
                reason = "marker_missing_timeout"
                self.failure_reason = reason
            else:
                self.state = NavigatorState.RECOVERING
                reason = "pose_missing"
            record = StepTelemetry(
                timestamp_s=now,
                state=self.state.value,
                x_m=None,
                y_m=None,
                theta_rad=None,
                current_cell=None,
                target_cell=self.last_target_cell,
                command=Command.STOP.value,
                reason=reason,
                duration_s=0.0,
                latency_ms=latency_ms,
                markers_found=markers_found,
                recoveries=self.recoveries,
            )
            self.telemetry.append(record)
            return record

        # Pose is present: check recovery transition from missing/stale state.
        was_recovering = self.state == NavigatorState.RECOVERING
        self.missing_streak = 0

        invalid_pose = (not all(math.isfinite(v) for v in
                        (estimate.x_m, estimate.y_m, estimate.theta_rad,
                         estimate.age_seconds, estimate.confidence))
                        or estimate.age_seconds < 0 or not 0 < estimate.confidence <= 1)
        if invalid_pose or estimate.age_seconds > self.config.max_pose_age_s:
            self.state = NavigatorState.RECOVERING
            if auto_actuate:
                self.transport.stop()
            record = StepTelemetry(
                timestamp_s=now,
                state=self.state.value,
                x_m=estimate.x_m,
                y_m=estimate.y_m,
                theta_rad=estimate.theta_rad,
                current_cell=world_to_cell(
                    self.maze, estimate.x_m, estimate.y_m, self.calibration.cell_size_m
                ),
                target_cell=self.last_target_cell,
                command=Command.STOP.value,
                reason="invalid_pose" if invalid_pose else "pose_stale",
                duration_s=0.0,
                latency_ms=latency_ms,
                markers_found=markers_found,
                recoveries=self.recoveries,
            )
            self.telemetry.append(record)
            return record

        cell = world_to_cell(
            self.maze, estimate.x_m, estimate.y_m, self.calibration.cell_size_m
        )
        if cell is None or not self.maze.is_free(cell):
            self.state = NavigatorState.RECOVERING
            if auto_actuate:
                self.transport.stop()
            record = StepTelemetry(
                timestamp_s=now,
                state=self.state.value,
                x_m=estimate.x_m,
                y_m=estimate.y_m,
                theta_rad=estimate.theta_rad,
                current_cell=cell,
                target_cell=self.last_target_cell,
                command=Command.STOP.value,
                reason="pose_outside_free_cell",
                duration_s=0.0,
                latency_ms=latency_ms,
                markers_found=markers_found,
                recoveries=self.recoveries,
            )
            self.telemetry.append(record)
            return record

        unexpected_cell = (
            self._expected_cell is not None
            and cell != self._expected_cell
            and cell != self.last_target_cell
        )
        if was_recovering or unexpected_cell:
            # Robot was displaced to an unexpected cell; online replanning recovers it.
            self.recoveries += 1
        if unexpected_cell:
            self.last_target_cell = None
            self._target_confirm_streak = 0
            self._stall_streak = 0
            self._last_motion_cmd = None
            self._last_motion_pose = None

        if not self.visited_cells or self.visited_cells[-1] != cell:
            self.visited_cells.append(cell)
        self._expected_cell = cell

        # Check goal arrival with multi-frame confirmation.
        goal_xy = cell_center_world(self.maze, self.maze.goal, self.calibration.cell_size_m)
        dist_to_goal = math.hypot(goal_xy[0] - estimate.x_m, goal_xy[1] - estimate.y_m)
        if cell == self.maze.goal and dist_to_goal <= self.config.position_tolerance_m:
            self._stall_streak = 0
            self._last_motion_cmd = None
            self._last_motion_pose = None
            self.goal_confirm_streak += 1
            if auto_actuate:
                self.transport.stop()
            if self.goal_confirm_streak >= self.config.confirm_frames:
                self.state = NavigatorState.GOAL_REACHED
                reason = "goal_reached"
            else:
                self.state = NavigatorState.NAVIGATING
                reason = "confirming_goal"
            record = StepTelemetry(
                timestamp_s=now,
                state=self.state.value,
                x_m=estimate.x_m,
                y_m=estimate.y_m,
                theta_rad=estimate.theta_rad,
                current_cell=cell,
                target_cell=self.maze.goal,
                command=Command.STOP.value,
                reason=reason,
                duration_s=0.0,
                latency_ms=latency_ms,
                markers_found=markers_found,
                recoveries=self.recoveries,
            )
            self.telemetry.append(record)
            return record
        self.goal_confirm_streak = 0

        # Keep a waypoint until its CENTER is confirmed, rather than cutting a corner
        # as soon as the detected robot crosses the cell boundary.
        pending = self.last_target_cell
        if pending is not None:
            px, py = cell_center_world(self.maze, pending, self.calibration.cell_size_m)
            reached = math.hypot(px - estimate.x_m, py - estimate.y_m) <= self.config.position_tolerance_m
            self._target_confirm_streak = self._target_confirm_streak + 1 if reached else 0
            if self._target_confirm_streak >= self.config.confirm_frames:
                pending = None
                self._target_confirm_streak = 0
                self._stall_streak = 0
                self._last_motion_cmd = None
                self._last_motion_pose = None
        if pending is None:
            next_cell, full_path = plan_next_cell(
                self.maze, cell, planner=self.planner, q_values=self.q_values
            )
        else:
            next_cell, full_path = pending, self.last_path
        self.last_path = full_path
        self.last_target_cell = next_cell
        if next_cell is None:
            self.state = NavigatorState.FAILED
            self.failure_reason = "no_valid_policy_action"
            if auto_actuate:
                self.transport.stop()
            record = StepTelemetry(
                timestamp_s=now,
                state=self.state.value,
                x_m=estimate.x_m,
                y_m=estimate.y_m,
                theta_rad=estimate.theta_rad,
                current_cell=cell,
                target_cell=None,
                command=Command.STOP.value,
                reason="no_valid_policy_action",
                duration_s=0.0,
                latency_ms=latency_ms,
                markers_found=markers_found,
                recoveries=self.recoveries,
            )
            self.telemetry.append(record)
            return record

        target_xy = cell_center_world(self.maze, next_cell, self.calibration.cell_size_m)
        pose2d = Pose2D(
            x_m=estimate.x_m,
            y_m=estimate.y_m,
            theta_rad=estimate.theta_rad,
            age_seconds=estimate.age_seconds,
        )
        decision = decide_control(
            pose2d,
            target_xy,
            position_tolerance_m=self.config.position_tolerance_m,
            heading_tolerance_rad=self.config.heading_tolerance_rad,
            max_pose_age_s=self.config.max_pose_age_s,
        )

        # Move-and-look settle gate: wait for previous pulse + camera settle before issuing another.
        if not auto_actuate:
            self.state = NavigatorState.IDLE
            cmd_out = Command.STOP
            dur_out = 0.0
            reason = f"preview:{decision.reason}"
        elif now < self._next_actuate_s:
            self.state = NavigatorState.NAVIGATING
            cmd_out = Command.STOP
            dur_out = 0.0
            reason = "settling_after_pulse"
        elif self.commands_sent >= self.config.max_commands:
            self.state = NavigatorState.FAILED
            self.failure_reason = "command_budget_exceeded"
            self.transport.stop()
            cmd_out = Command.STOP
            dur_out = 0.0
            reason = "command_budget_exceeded"
        else:
            self.state = NavigatorState.NAVIGATING
            cfg = self.config
            if (
                cfg.stall_max_attempts > 0
                and self._last_motion_pose is not None
                and self._last_motion_cmd in (Command.FORWARD, Command.LEFT, Command.RIGHT)
            ):
                lx, ly, ltheta = self._last_motion_pose
                if self._last_motion_cmd == Command.FORWARD:
                    stalled = math.hypot(estimate.x_m - lx, estimate.y_m - ly) < cfg.stall_min_progress_m
                else:
                    stalled = abs(normalize_angle(estimate.theta_rad - ltheta)) < cfg.stall_min_turn_rad
                self._stall_streak = self._stall_streak + 1 if stalled else 0

            if cfg.stall_max_attempts > 0 and self._stall_streak >= cfg.stall_max_attempts:
                cmd_out = Command.BACKWARD
                reason = "stuck_backup"
                self._stall_streak = 0
                self.recoveries += 1
                self._last_motion_cmd = Command.BACKWARD
                self._last_motion_pose = None
            else:
                cmd_out = decision.command
                reason = decision.reason
                if decision.command in (Command.FORWARD, Command.LEFT, Command.RIGHT):
                    self._last_motion_cmd = decision.command
                    self._last_motion_pose = (estimate.x_m, estimate.y_m, estimate.theta_rad)
                else:
                    self._last_motion_cmd = None
                    self._last_motion_pose = None

            speed_r, dur_out = self._compute_pulse_duration(
                cmd_out, decision.distance_m, decision.heading_error_rad
            )
            self._seq += 1
            timed = TimedCommand(
                command=cmd_out,
                speed_ratio=speed_r,
                duration_s=dur_out,
                seq=self._seq,
            )
            _send_safe_command(self.transport, timed)
            self.commands_sent += 1
            if cmd_out != Command.STOP:
                self._next_actuate_s = now + dur_out + self.config.settle_time_s

        record = StepTelemetry(
            timestamp_s=now,
            state=self.state.value,
            x_m=estimate.x_m,
            y_m=estimate.y_m,
            theta_rad=estimate.theta_rad,
            current_cell=cell,
            target_cell=next_cell,
            command=cmd_out.value,
            reason=reason,
            duration_s=round(dur_out, 4),
            latency_ms=round(latency_ms, 2),
            markers_found=markers_found,
            recoveries=self.recoveries,
        )
        self.telemetry.append(record)
        return record

    def process_frame(
        self, image_bgr: np.ndarray, **kwargs: Any,
    ) -> tuple[StepTelemetry, dict[int, DetectedMarker]]:
        try:
            return self._process_frame(image_bgr, **kwargs)
        except Exception:
            self.state = NavigatorState.FAILED
            self.failure_reason = "frame_or_transport_error"
            self.transport.stop()
            raise

    def _process_frame(
        self,
        image_bgr: np.ndarray,
        *,
        now_s: float | None = None,
        frame_age_s: float = 0.0,
        auto_actuate: bool = True,
        frame_geometry: FrameGeometry | None = None,
    ) -> tuple[StepTelemetry, dict[int, DetectedMarker]]:
        """Detect ArUco markers, map robot pose to world meters, and execute one control tick."""
        t0 = time.perf_counter()
        if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim not in (2, 3):
            raise ValueError("Invalid input frame")
        geometry = frame_geometry or FrameGeometry(image_bgr.shape[1], image_bgr.shape[0])
        geometry.validate(image_bgr)
        w, h = geometry.full_width, geometry.full_height
        if w != self.calibration.image_width or h != self.calibration.image_height:
            raise ValueError(
                f"Frame size ({w}x{h}) does not match calibration "
                f"({self.calibration.image_width}x{self.calibration.image_height})"
            )
        markers = detect_packet_markers(
            image_bgr, geometry, aruco_dict_name=self.calibration.aruco_dict_name
        )
        robot_marker = markers.get(self.calibration.robot_marker_id)
        estimate = (
            marker_to_world_pose(
                robot_marker,
                self.calibration,
                age_seconds=frame_age_s,
                timestamp_s=now_s,
            )
            if robot_marker is not None
            else None
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        tel = self.process_pose(
            estimate,
            now_s=now_s,
            markers_found=tuple(sorted(markers.keys())),
            latency_ms=latency_ms,
            auto_actuate=auto_actuate,
        )
        return tel, markers


def draw_tracking_overlay(
    image_bgr: np.ndarray,
    *,
    calibration: CalibrationConfig | None = None,
    telemetry: StepTelemetry | None = None,
    markers: dict[int, DetectedMarker] | None = None,
    maze: MazeMap | None = None,
    path: list[Cell] | None = None,
) -> np.ndarray:
    """Draw ArUco boxes, projected world maze boundary/RL path, and live pose HUD."""
    out = image_bgr.copy()
    # Treat the observed robot (including its white quiet zone) as the top layer.
    # This is preview compositing only: never draw onto the detector input or
    # invent a robot location from stale telemetry when its marker is missing.
    robot_id = calibration.robot_marker_id if calibration else 7
    robot = markers.get(robot_id) if markers else None
    robot_mask = None
    if robot is not None:
        corners = np.asarray(robot.corners_uv, dtype=np.float64)
        center = corners.mean(axis=0)
        quiet_quad = np.round(center + 1.5 * (corners - center)).astype(np.int32)
        robot_mask = np.zeros(out.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(robot_mask, quiet_quad, 255)
    if calibration is not None:
        h_w2p = compute_homography_world_to_px(calibration)

        def _w2p(pts_xy: list[tuple[float, float]]) -> np.ndarray:
            arr = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 1, 2)
            proj = cv2.perspectiveTransform(arr, h_w2p).reshape(-1, 2)
            return np.round(proj).astype(np.int32)

        board_pts = _w2p(
            [
                (0.0, calibration.world_height_m),
                (calibration.world_width_m, calibration.world_height_m),
                (calibration.world_width_m, 0.0),
                (0.0, 0.0),
            ]
        )
        cv2.polylines(out, [board_pts], isClosed=True, color=(40, 210, 90), thickness=2)

        if maze is not None and path and len(path) >= 2:
            world_pts = [
                cell_center_world(maze, cell, calibration.cell_size_m) for cell in path
            ]
            px_pts = _w2p(world_pts)
            cv2.polylines(out, [px_pts], isClosed=False, color=(0, 190, 255), thickness=3)
            for pt in px_pts:
                cv2.circle(out, (int(pt[0]), int(pt[1])), 4, (0, 210, 255), -1)

        if (
            telemetry is not None
            and telemetry.x_m is not None
            and telemetry.y_m is not None
            and telemetry.theta_rad is not None
        ):
            arrow_len = calibration.cell_size_m * 0.45
            p_end = (
                telemetry.x_m + math.cos(telemetry.theta_rad) * arrow_len,
                telemetry.y_m + math.sin(telemetry.theta_rad) * arrow_len,
            )
            pts_arrow = _w2p([(telemetry.x_m, telemetry.y_m), p_end])
            cv2.arrowedLine(
                out,
                tuple(int(v) for v in pts_arrow[0]),
                tuple(int(v) for v in pts_arrow[1]),
                (0, 255, 80),
                3,
                tipLength=0.35,
            )

    if markers:
        for mid, m in markers.items():
            pts = np.round(np.asarray(m.corners_uv)).astype(np.int32)
            color = (0, 255, 100) if mid == robot_id else (255, 200, 0)
            cx, cy = round(m.center_uv[0]), round(m.center_uv[1])
            label_origin = (cx - 18, cy - 10)
            if mid == robot_id:
                # Keep even the debug outline and ID outside the protected patch.
                marker_corners = np.asarray(m.corners_uv, dtype=np.float64)
                marker_center = marker_corners.mean(axis=0)
                pts = np.round(marker_center + 1.7 * (marker_corners - marker_center)).astype(
                    np.int32
                )
                label_origin = (int(pts[:, 0].min()), int(pts[:, 1].min()) - 8)
            cv2.polylines(out, [pts], isClosed=True, color=color, thickness=2)
            cv2.putText(
                out,
                f"ID:{mid}",
                label_origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    if telemetry is not None:
        pose_txt = (
            f"({telemetry.x_m:.2f}m,{telemetry.y_m:.2f}m,{math.degrees(telemetry.theta_rad):+.0f}d)"
            if telemetry.x_m is not None
            and telemetry.y_m is not None
            and telemetry.theta_rad is not None
            else "Chưa có vị trí"
        )
        cv2.rectangle(out, (0, 0), (out.shape[1], 34), (20, 24, 30), -1)
        # OpenCV's Hershey fonts cannot render Vietnamese diacritics.
        banner = Image.fromarray(cv2.cvtColor(out[:34], cv2.COLOR_BGR2RGB))
        text = ImageDraw.Draw(banner)
        text.text((10, 0), f"{display_message(telemetry.state)} | "
                  f"{display_message(telemetry.reason)}", font=display_font(13),
                  fill=(235, 240, 245))
        text.text((10, 17), f"{display_message(telemetry.command)} | {pose_txt} | "
                  f"{telemetry.latency_ms:.0f} ms", font=display_font(13), fill=(235, 240, 245))
        out[:34] = cv2.cvtColor(np.asarray(banner), cv2.COLOR_RGB2BGR)
    if robot_mask is not None:
        visible_robot = robot_mask > 0
        out[visible_robot] = image_bgr[visible_robot]
    return out
