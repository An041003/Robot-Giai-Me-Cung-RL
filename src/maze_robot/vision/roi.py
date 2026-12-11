"""Native-resolution camera crops with explicit coordinates in the full image.

No cached/background pixels enter detection. Cropped corners are translated to
the calibrated full-image coordinate system before world-pose estimation.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace

import numpy as np

from maze_robot.vision.calibration import DetectedMarker, detect_all_aruco


class FullFrameRequired(ValueError):
    """A crop cannot be interpreted in the current calibration context."""


@dataclass(frozen=True)
class RoiTrackingConfig:
    window_px: int = 320
    full_refresh_ms: int = 2000  # zero: global only for initialization/reacquisition
    preview_period_s: float = .35

    def __post_init__(self) -> None:
        if type(self.window_px) is not int or not 64 <= self.window_px <= 2048:
            raise ValueError("ROI window must be between 64 and 2048 pixels")
        if type(self.full_refresh_ms) is not int or not 0 <= self.full_refresh_ms <= 60000:
            raise ValueError("Invalid full-frame refresh interval")
        if not math.isfinite(self.preview_period_s) or self.preview_period_s <= 0:
            raise ValueError("Invalid preview interval")


@dataclass(frozen=True)
class FrameGeometry:
    full_width: int
    full_height: int
    x: int = 0
    y: int = 0

    def validate(self, image: np.ndarray) -> bool:
        """Validate native-size crop bounds; return whether the image is a crop."""
        if any(type(v) is not int for v in (self.full_width, self.full_height, self.x, self.y)):
            raise ValueError("Frame geometry requires integer pixel coordinates")
        if not (0 < self.full_width <= 8192 and 0 < self.full_height <= 8192):
            raise ValueError("Invalid full-frame dimensions")
        if image is None or image.size == 0 or image.ndim not in (2, 3):
            raise ValueError("Invalid input frame")
        height, width = image.shape[:2]
        if self.x < 0 or self.y < 0 or self.x + width > self.full_width or self.y + height > self.full_height:
            raise ValueError("ROI is outside the full frame")
        return (width, height) != (self.full_width, self.full_height)


@dataclass(frozen=True)
class FrameMetadata:
    geometry: FrameGeometry
    context_id: str = ""
    frame_id: int | None = None
    acquisition_age_s: float = 0.0

    @classmethod
    def from_header(cls, header: str | None, image: np.ndarray) -> FrameMetadata:
        if not header:
            return cls(FrameGeometry(image.shape[1], image.shape[0]))
        if len(header) > 1024:
            raise ValueError("Frame metadata too large")
        data = json.loads(header)
        allowed = {"full_width", "full_height", "x", "y", "context_id", "frame_id", "acquisition_age_ms"}
        if not isinstance(data, dict) or set(data) - allowed:
            raise ValueError("Invalid frame metadata")
        geometry = FrameGeometry(data.get("full_width"), data.get("full_height"),
                                 data.get("x", 0), data.get("y", 0))
        geometry.validate(image)
        context = data.get("context_id", "")
        frame_id = data.get("frame_id")
        age = data.get("acquisition_age_ms", 0)
        if not isinstance(context, str) or len(context) > 128:
            raise ValueError("Invalid ROI context")
        if frame_id is not None and (type(frame_id) is not int or frame_id < 0):
            raise ValueError("Invalid frame sequence")
        if type(age) not in (int, float) or not math.isfinite(age) or age < 0:
            raise ValueError("Invalid frame acquisition age")
        return cls(geometry, context, frame_id, age / 1000.0)


def detect_packet_markers(image: np.ndarray, geometry: FrameGeometry,
                          *, aruco_dict_name: str = "DICT_4X4_50") -> dict[int, DetectedMarker]:
    geometry.validate(image)
    markers = detect_all_aruco(image, aruco_dict_name=aruco_dict_name)
    if geometry.x == 0 and geometry.y == 0:
        return markers
    result = {}
    for mid, marker in markers.items():
        result[mid] = replace(marker,
            corners_uv=tuple((u + geometry.x, v + geometry.y) for u, v in marker.corners_uv),
            center_uv=(marker.center_uv[0] + geometry.x, marker.center_uv[1] + geometry.y),
            pixel_pose=replace(marker.pixel_pose, u=marker.pixel_pose.u + geometry.x,
                               v=marker.pixel_pose.v + geometry.y))
    return result


def robot_roi(marker: DetectedMarker, full_size: tuple[int, int], *, size: int = 320) -> dict:
    """Include the marker, quiet zone and movement margin, clamped to real pixels."""
    points = np.asarray(marker.corners_uv)
    span = float(np.ptp(points, axis=0).max())
    side = max(size, math.ceil(span * 3))
    width, height = min(side, full_size[0]), min(side, full_size[1])
    cx, cy = marker.center_uv
    x = min(max(0, round(cx - width / 2)), full_size[0] - width)
    y = min(max(0, round(cy - height / 2)), full_size[1] - height)
    return {"x": x, "y": y, "width": width, "height": height,
            "full_width": full_size[0], "full_height": full_size[1]}
