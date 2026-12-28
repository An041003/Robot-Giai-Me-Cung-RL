"""Non-actuating proportional-style navigation decision over calibrated world poses."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class Command(str, Enum):
    STOP = "STOP"
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    LEFT = "LEFT"
    RIGHT = "RIGHT"


@dataclass(frozen=True)
class Pose2D:
    x_m: float
    y_m: float
    theta_rad: float  # +x right, +y up, CCW
    age_seconds: float = 0.0


@dataclass(frozen=True)
class ControlDecision:
    command: Command
    distance_m: float
    heading_error_rad: float
    reason: str


def normalize_angle(radians: float) -> float:
    return (radians + math.pi) % (2 * math.pi) - math.pi


def decide_control(pose: Pose2D | None, target_xy: tuple[float, float], *,
                   position_tolerance_m: float = 0.15,
                   heading_tolerance_rad: float = 0.20,
                   max_pose_age_s: float = 0.5) -> ControlDecision:
    """Safely map pose error to symbolic commands, never hardware output."""
    if not all(math.isfinite(v) and v > 0 for v in
               (position_tolerance_m, heading_tolerance_rad, max_pose_age_s)):
        raise ValueError("Invalid controller configuration")
    if pose is None:
        return ControlDecision(Command.STOP, 0.0, 0.0, "pose_missing")
    if not all(math.isfinite(v) for v in (*target_xy, pose.x_m, pose.y_m,
                                          pose.theta_rad, pose.age_seconds)):
        return ControlDecision(Command.STOP, 0.0, 0.0, "invalid_pose_or_target")
    if pose.age_seconds < 0 or pose.age_seconds > max_pose_age_s:
        return ControlDecision(Command.STOP, 0.0, 0.0, "pose_stale")
    dx, dy = target_xy[0] - pose.x_m, target_xy[1] - pose.y_m
    distance = math.hypot(dx, dy)
    if distance <= position_tolerance_m:
        return ControlDecision(Command.STOP, distance, 0.0, "target_reached")
    angle_error = normalize_angle(math.atan2(dy, dx) - pose.theta_rad)
    if abs(angle_error) > heading_tolerance_rad:
        command = Command.LEFT if angle_error > 0 else Command.RIGHT
        return ControlDecision(command, distance, angle_error, "rotate_toward_target")
    return ControlDecision(Command.FORWARD, distance, angle_error, "advance_to_target")
