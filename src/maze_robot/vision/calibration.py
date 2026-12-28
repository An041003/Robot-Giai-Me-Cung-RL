"""Camera-to-world homography calibration and ArUco world pose estimation (M04/M05).

Provides:
- CalibrationConfig with strict validation and JSON persistence.
- 4-corner ArUco auto-calibration (TL, TR, BR, BL) mapping camera pixels to world meters.
- Projectively accurate Pixel/Marker -> WorldPoseEstimate (x_m, y_m, theta_rad) conversion.
- Perspective-rectified maze wall reconstruction with optional adaptive lighting support.
- Calibrated synthetic scene renderer and printable ArUco marker sheet generator.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from maze_robot.core.maze import MazeMap
from maze_robot.vision.localization import PixelPose
from maze_robot.vision.maze_reconstruction import reconstruct_walls, rectify_perspective

CALIBRATION_VERSION = "1.0"
DEFAULT_CORNER_IDS: tuple[int, int, int, int] = (0, 1, 2, 3)
DEFAULT_ROBOT_MARKER_ID = 7
SUPPORTED_ARUCO_DICTS: dict[str, int] = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
}


def _normalize_angle(radians: float) -> float:
    return (radians + math.pi) % (2.0 * math.pi) - math.pi


def _quad_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _is_convex_quad(points: np.ndarray) -> bool:
    crosses: list[float] = []
    for i in range(4):
        a = points[i]
        b = points[(i + 1) % 4]
        c = points[(i + 2) % 4]
        ab = b - a
        bc = c - b
        cross = float(ab[0] * bc[1] - ab[1] * bc[0])
        if abs(cross) < 1e-6:
            return False
        crosses.append(cross)
    return all(v > 0 for v in crosses) or all(v < 0 for v in crosses)


def _get_aruco_dictionary(dict_name: str) -> Any:
    if dict_name not in SUPPORTED_ARUCO_DICTS:
        raise ValueError(f"Unsupported ArUco dictionary: {dict_name}")
    return cv2.aruco.getPredefinedDictionary(SUPPORTED_ARUCO_DICTS[dict_name])


@dataclass(frozen=True)
class DetectedMarker:
    """Raw detected ArUco marker with pixel corners (TL, TR, BR, BL) and center."""

    marker_id: int
    corners_uv: tuple[tuple[float, float], ...]
    center_uv: tuple[float, float]
    pixel_pose: PixelPose


@dataclass(frozen=True)
class WorldPoseEstimate:
    """Calibrated world pose in meters and radians (+x right, +y up, CCW)."""

    x_m: float
    y_m: float
    theta_rad: float
    age_seconds: float = 0.0
    marker_id: int = DEFAULT_ROBOT_MARKER_ID
    confidence: float = 1.0
    timestamp_s: float | None = None


@dataclass(frozen=True)
class CalibrationConfig:
    """Validated camera-to-maze-world calibration contract."""

    image_width: int
    image_height: int
    rows: int
    cols: int
    cell_size_m: float
    corners_uv: tuple[tuple[float, float], ...]
    corner_marker_ids: tuple[int, int, int, int] = DEFAULT_CORNER_IDS
    robot_marker_id: int = DEFAULT_ROBOT_MARKER_ID
    heading_offset_rad: float = 0.0
    board_margin_m: float = 0.0
    aruco_dict_name: str = "DICT_4X4_50"
    version: str = CALIBRATION_VERSION
    marker_height_m: float = 0.0
    camera_height_m: float | None = None

    def __post_init__(self) -> None:
        if self.version != CALIBRATION_VERSION:
            raise ValueError(f"Unsupported calibration version: {self.version}")
        if self.image_width < 16 or self.image_height < 16:
            raise ValueError("image_width and image_height must be >= 16")
        if self.rows < 1 or self.cols < 1:
            raise ValueError("rows and cols must be >= 1")
        if not math.isfinite(self.cell_size_m) or self.cell_size_m <= 0:
            raise ValueError("cell_size_m must be finite and positive")
        if not math.isfinite(self.heading_offset_rad):
            raise ValueError("heading_offset_rad must be finite")
        if not math.isfinite(self.board_margin_m) or self.board_margin_m < 0:
            raise ValueError("board_margin_m must be finite and >= 0")
        if not math.isfinite(self.marker_height_m) or self.marker_height_m < 0:
            raise ValueError("marker_height_m must be finite and >= 0")
        if self.camera_height_m is not None and (
            not math.isfinite(self.camera_height_m)
            or self.camera_height_m <= self.marker_height_m
        ):
            raise ValueError("camera_height_m must be finite and > marker_height_m")
        if self.aruco_dict_name not in SUPPORTED_ARUCO_DICTS:
            raise ValueError(f"Unsupported ArUco dictionary: {self.aruco_dict_name}")
        if len(self.corner_marker_ids) != 4 or len(set(self.corner_marker_ids)) != 4:
            raise ValueError("corner_marker_ids must contain 4 distinct integers")
        if any(not isinstance(mid, int) or mid < 0 for mid in self.corner_marker_ids):
            raise ValueError("corner_marker_ids must be non-negative integers")
        if not isinstance(self.robot_marker_id, int) or self.robot_marker_id < 0:
            raise ValueError("robot_marker_id must be a non-negative integer")
        if self.robot_marker_id in self.corner_marker_ids:
            raise ValueError("robot_marker_id must not overlap corner_marker_ids")
        if len(self.corners_uv) != 4 or any(len(pt) != 2 for pt in self.corners_uv):
            raise ValueError("corners_uv must contain 4 (u, v) points: TL, TR, BR, BL")
        pts = np.asarray(self.corners_uv, dtype=np.float64)
        if not np.all(np.isfinite(pts)):
            raise ValueError("corners_uv coordinates must be finite")
        if _quad_area(pts) < 100.0 or not _is_convex_quad(pts):
            raise ValueError("corners_uv must form a non-degenerate convex quadrilateral")

    @property
    def world_width_m(self) -> float:
        return self.cols * self.cell_size_m

    @property
    def world_height_m(self) -> float:
        return self.rows * self.cell_size_m

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "rows": self.rows,
            "cols": self.cols,
            "cell_size_m": self.cell_size_m,
            "corners_uv": [[float(u), float(v)] for u, v in self.corners_uv],
            "corner_marker_ids": list(self.corner_marker_ids),
            "robot_marker_id": self.robot_marker_id,
            "heading_offset_rad": self.heading_offset_rad,
            "board_margin_m": self.board_margin_m,
            "aruco_dict_name": self.aruco_dict_name,
            "marker_height_m": self.marker_height_m,
            "camera_height_m": self.camera_height_m,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationConfig:
        if not isinstance(data, dict):
            raise ValueError("Calibration payload must be a JSON object")  # noqa: TRY004
        try:
            corners_raw = data["corners_uv"]
            corners = tuple((float(p[0]), float(p[1])) for p in corners_raw)
            corner_ids_raw = data.get("corner_marker_ids", DEFAULT_CORNER_IDS)
            if len(corner_ids_raw) != 4:
                raise ValueError("corner_marker_ids must have length 4")
            corner_ids = (
                int(corner_ids_raw[0]),
                int(corner_ids_raw[1]),
                int(corner_ids_raw[2]),
                int(corner_ids_raw[3]),
            )
            return cls(
                version=str(data.get("version", "")),
                image_width=int(data["image_width"]),
                image_height=int(data["image_height"]),
                rows=int(data["rows"]),
                cols=int(data["cols"]),
                cell_size_m=float(data["cell_size_m"]),
                corners_uv=corners,
                corner_marker_ids=corner_ids,
                robot_marker_id=int(data.get("robot_marker_id", DEFAULT_ROBOT_MARKER_ID)),
                heading_offset_rad=float(data.get("heading_offset_rad", 0.0)),
                board_margin_m=float(data.get("board_margin_m", 0.0)),
                aruco_dict_name=str(data.get("aruco_dict_name", "DICT_4X4_50")),
                marker_height_m=float(data.get("marker_height_m", 0.0)),
                camera_height_m=(None if data.get("camera_height_m") is None
                                 else float(data["camera_height_m"])),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid calibration data: {exc}") from exc


def save_calibration(config: CalibrationConfig, path: str | Path) -> Path:
    """Persist validated CalibrationConfig to JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    return target


def load_calibration(path: str | Path) -> CalibrationConfig:
    """Load and validate CalibrationConfig from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return CalibrationConfig.from_dict(payload)


def detect_all_aruco(
    image_bgr: np.ndarray,
    *,
    aruco_dict_name: str = "DICT_4X4_50",
) -> dict[int, DetectedMarker]:
    """Detect all ArUco markers in an image, keyed by integer marker_id."""
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim not in (2, 3):
        raise ValueError("Invalid input frame")
    gray = (
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if image_bgr.ndim == 3
        else image_bgr
    )
    dictionary = _get_aruco_dictionary(aruco_dict_name)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.useAruco3Detection = True
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        corners_list, ids, _ = detector.detectMarkers(gray)
    else:
        corners_list, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    if ids is None:
        return {}
    found: dict[int, DetectedMarker] = {}
    for raw_corners, raw_id in zip(corners_list, ids.flatten()):
        mid = int(raw_id)
        pts = raw_corners.reshape(4, 2)
        # A perspective projection preserves diagonal intersections, not averages.
        homogeneous = np.column_stack([pts.astype(np.float64), np.ones(4)])
        center_h = np.cross(np.cross(homogeneous[0], homogeneous[2]),
                            np.cross(homogeneous[1], homogeneous[3]))
        if abs(center_h[2]) < 1e-9:
            continue
        center = center_h[:2] / center_h[2]
        direction = pts[1] - pts[0]
        angle = math.atan2(-float(direction[1]), float(direction[0]))
        pixel_pose = PixelPose(float(center[0]), float(center[1]), angle, mid)
        found[mid] = DetectedMarker(
            marker_id=mid,
            corners_uv=tuple((float(p[0]), float(p[1])) for p in pts),
            center_uv=(float(center[0]), float(center[1])),
            pixel_pose=pixel_pose,
        )
    return found


def calibrate_from_corner_markers(
    image_bgr: np.ndarray,
    *,
    rows: int,
    cols: int,
    cell_size_m: float,
    corner_marker_ids: tuple[int, int, int, int] = DEFAULT_CORNER_IDS,
    robot_marker_id: int = DEFAULT_ROBOT_MARKER_ID,
    heading_offset_rad: float = 0.0,
    board_margin_m: float = 0.0,
    aruco_dict_name: str = "DICT_4X4_50",
    marker_height_m: float = 0.0,
    camera_height_m: float | None = None,
) -> CalibrationConfig:
    """Auto-calibrate maze board homography using 4 fixed corner ArUco markers (TL, TR, BR, BL)."""
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim not in (2, 3):
        raise ValueError("Invalid input frame")
    height, width = image_bgr.shape[:2]
    detected = detect_all_aruco(image_bgr, aruco_dict_name=aruco_dict_name)
    missing = [mid for mid in corner_marker_ids if mid not in detected]
    if missing:
        raise ValueError(f"Missing corner ArUco markers: {missing}")
    corners_uv = tuple(detected[mid].center_uv for mid in corner_marker_ids)
    return CalibrationConfig(
        image_width=int(width),
        image_height=int(height),
        rows=rows,
        cols=cols,
        cell_size_m=cell_size_m,
        corners_uv=corners_uv,
        corner_marker_ids=corner_marker_ids,
        robot_marker_id=robot_marker_id,
        heading_offset_rad=heading_offset_rad,
        board_margin_m=board_margin_m,
        aruco_dict_name=aruco_dict_name,
        marker_height_m=marker_height_m,
        camera_height_m=camera_height_m,
    )


def compute_homography_px_to_world(config: CalibrationConfig) -> np.ndarray:
    """Compute 3x3 homography mapping raw camera pixel (u, v) to world (x_m, y_m).

    World origin (0, 0) is bottom-left of the maze; +x is right, +y is up, matching
    `cell_to_world()` where cell (0, 0) has center (0.5*s, (rows - 0.5)*s).
    When `board_margin_m > 0`, the 4 corner markers sit outside the maze border at
    outward offset `board_margin_m` along both axes.
    """
    src_px = np.asarray(config.corners_uv, dtype=np.float64)
    w_m = config.world_width_m
    h_m = config.world_height_m
    m = config.board_margin_m
    dst_world = np.array(
        [
            [-m, h_m + m],      # TL
            [w_m + m, h_m + m], # TR
            [w_m + m, -m],      # BR
            [-m, -m],           # BL
        ],
        dtype=np.float64,
    )
    matrix = cv2.getPerspectiveTransform(
        src_px.astype(np.float32), dst_world.astype(np.float32)
    )
    return np.asarray(matrix, dtype=np.float64)


def compute_homography_world_to_px(config: CalibrationConfig) -> np.ndarray:
    """Compute 3x3 homography mapping world (x_m, y_m) to raw camera pixel (u, v)."""
    h_px_to_world = compute_homography_px_to_world(config)
    return np.linalg.inv(h_px_to_world)


def _apply_homography(matrix: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(pts, matrix)
    return transformed.reshape(-1, 2)


def pixel_point_to_world(u: float, v: float, config: CalibrationConfig) -> tuple[float, float]:
    """Transform a single pixel coordinate (u, v) to world meters (x_m, y_m)."""
    if not (math.isfinite(u) and math.isfinite(v)):
        raise ValueError("Pixel coordinates must be finite")
    matrix = compute_homography_px_to_world(config)
    world_pt = _apply_homography(matrix, np.array([[u, v]], dtype=np.float64))[0]
    return float(world_pt[0]), float(world_pt[1])


def _compensate_marker_height(
    points: np.ndarray, config: CalibrationConfig, matrix: np.ndarray,
) -> np.ndarray:
    """Approximate floor projection by image center for an overhead camera.

    Tilt/principal-point offsets require extrinsic calibration. The floor
    homography and wall reconstruction remain unchanged.
    """
    if config.marker_height_m == 0.0 or config.camera_height_m is None:
        return points
    camera_xy = _apply_homography(matrix, np.array([
        [config.image_width / 2, config.image_height / 2],
    ]))[0]
    scale = 1.0 - config.marker_height_m / config.camera_height_m
    return camera_xy + scale * (points - camera_xy)


def marker_to_world_pose(
    marker: DetectedMarker,
    config: CalibrationConfig,
    *,
    age_seconds: float = 0.0,
    timestamp_s: float | None = None,
) -> WorldPoseEstimate:
    """Convert a detected robot ArUco marker to a projectively accurate world pose."""
    if not math.isfinite(age_seconds) or age_seconds < 0:
        raise ValueError("age_seconds must be finite and non-negative")
    matrix = compute_homography_px_to_world(config)
    pts_px = np.asarray(marker.corners_uv, dtype=np.float64)
    mapped = _apply_homography(matrix, pts_px)
    mapped = _compensate_marker_height(mapped, config, matrix)
    center_world = mapped.mean(axis=0)
    # Rectify the entire square before computing its center and forward edge.
    # A shifted copy of a perspective edge does not have the same world direction.
    direction = ((mapped[1] - mapped[0]) + (mapped[2] - mapped[3])) / 2
    dx, dy = float(direction[0]), float(direction[1])
    if math.hypot(dx, dy) < 1e-9:
        raise ValueError("Degenerate marker projection under homography")
    theta = _normalize_angle(math.atan2(dy, dx) + config.heading_offset_rad)

    area_px = _quad_area(pts_px)
    # Heuristic confidence in (0, 1] scaled by pixel area (30x30 px ~= 0.9, >=40x40 px -> 1.0).
    confidence = float(min(1.0, max(0.1, area_px / 1600.0)))
    return WorldPoseEstimate(
        x_m=float(center_world[0]),
        y_m=float(center_world[1]),
        theta_rad=theta,
        age_seconds=float(age_seconds),
        marker_id=marker.marker_id,
        confidence=confidence,
        timestamp_s=timestamp_s,
    )


def pixel_pose_to_world(
    pixel_pose: PixelPose,
    config: CalibrationConfig,
    *,
    age_seconds: float = 0.0,
    timestamp_s: float | None = None,
    heading_probe_px: float = 20.0,
) -> WorldPoseEstimate:
    """Convert a PixelPose (from M05 locate_aruco) to WorldPoseEstimate via homography.

    Projects both the center pixel and a small forward probe point through the homography
    so heading remains accurate even under perspective tilt.
    """
    if not math.isfinite(age_seconds) or age_seconds < 0:
        raise ValueError("age_seconds must be finite and non-negative")
    if not math.isfinite(heading_probe_px) or heading_probe_px <= 0:
        raise ValueError("heading_probe_px must be positive")
    matrix = compute_homography_px_to_world(config)
    # PixelPose.theta_rad uses world y-up CCW convention: u increases right, v increases down.
    du = math.cos(pixel_pose.theta_rad) * heading_probe_px
    dv = -math.sin(pixel_pose.theta_rad) * heading_probe_px
    pts = np.array(
        [[pixel_pose.u, pixel_pose.v], [pixel_pose.u + du, pixel_pose.v + dv]],
        dtype=np.float64,
    )
    mapped = _apply_homography(matrix, pts)
    mapped = _compensate_marker_height(mapped, config, matrix)
    center_w, front_w = mapped[0], mapped[1]
    theta = _normalize_angle(
        math.atan2(float(front_w[1] - center_w[1]), float(front_w[0] - center_w[0]))
        + config.heading_offset_rad
    )
    return WorldPoseEstimate(
        x_m=float(center_w[0]),
        y_m=float(center_w[1]),
        theta_rad=theta,
        age_seconds=float(age_seconds),
        marker_id=pixel_pose.marker_id,
        confidence=1.0,
        timestamp_s=timestamp_s,
    )


def locate_robot_world_pose(
    image_bgr: np.ndarray,
    config: CalibrationConfig,
    *,
    age_seconds: float = 0.0,
    timestamp_s: float | None = None,
) -> WorldPoseEstimate | None:
    """Detect the calibrated robot marker in a camera frame and return world pose or None.

    Raises ValueError if frame dimensions do not match the calibration config.
    """
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim not in (2, 3):
        raise ValueError("Invalid input frame")
    height, width = image_bgr.shape[:2]
    if width != config.image_width or height != config.image_height:
        raise ValueError(
            f"Frame size ({width}x{height}) does not match calibration "
            f"({config.image_width}x{config.image_height})"
        )
    markers = detect_all_aruco(image_bgr, aruco_dict_name=config.aruco_dict_name)
    marker = markers.get(config.robot_marker_id)
    if marker is None:
        return None
    return marker_to_world_pose(
        marker, config, age_seconds=age_seconds, timestamp_s=timestamp_s
    )


def reconstruct_walls_from_calibrated_frame(
    image_bgr: np.ndarray,
    config: CalibrationConfig,
    *,
    cell_pixels: int = 64,
    threshold: int = 110,
    center_fraction: float = 0.45,
    adaptive: bool = False,
) -> tuple[tuple[bool, ...], ...]:
    """Warp a calibrated camera frame to bird's-eye view and reconstruct the wall grid."""
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim not in (2, 3):
        raise ValueError("Invalid input frame")
    height, width = image_bgr.shape[:2]
    if width != config.image_width or height != config.image_height:
        raise ValueError(
            f"Frame size ({width}x{height}) does not match calibration "
            f"({config.image_width}x{config.image_height})"
        )
    if cell_pixels < 8:
        raise ValueError("cell_pixels must be >= 8")
    h_world_to_px = compute_homography_world_to_px(config)
    maze_world_corners = np.array(
        [
            [0.0, config.world_height_m],
            [config.world_width_m, config.world_height_m],
            [config.world_width_m, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    corners = _apply_homography(h_world_to_px, maze_world_corners).astype(np.float32)
    warped = rectify_perspective(
        image_bgr,
        corners,
        width=config.cols * cell_pixels,
        height=config.rows * cell_pixels,
    )
    if not adaptive:
        return reconstruct_walls(
            warped,
            rows=config.rows,
            cols=config.cols,
            threshold=threshold,
            center_fraction=center_fraction,
        )
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return reconstruct_walls(
        binary,
        rows=config.rows,
        cols=config.cols,
        threshold=128,
        center_fraction=center_fraction,
    )


def _paste_rotated_marker(
    canvas_bgr: np.ndarray,
    marker_id: int,
    center_uv: tuple[float, float],
    size_px: int,
    theta_world_rad: float,
    aruco_dict_name: str = "DICT_4X4_50",
) -> None:
    """Paste an ArUco marker rotated by world CCW angle theta_world_rad onto canvas."""
    dictionary = _get_aruco_dictionary(aruco_dict_name)
    marker_gray = cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)
    # Add a full white quiet border (>= 1.5 ArUco bit cells) so OpenCV detects
    # the marker reliably even adjacent to dark maze walls.
    quiet = max(12, size_px // 4)
    padded = np.full(
        (size_px + 2 * quiet, size_px + 2 * quiet, 3), 255, dtype=np.uint8
    )
    padded[quiet : quiet + size_px, quiet : quiet + size_px] = cv2.cvtColor(
        marker_gray, cv2.COLOR_GRAY2BGR
    )
    h, w = padded.shape[:2]
    half_diag = math.ceil(math.hypot(w, h))
    rot_center = (w / 2.0, h / 2.0)
    # OpenCV getRotationMatrix2D rotates CCW in y-down image coords, which matches
    # world CCW (x-right, y-up) directly for the top edge vector (corner0 -> corner1).
    angle_deg = math.degrees(theta_world_rad)
    rot_mat = cv2.getRotationMatrix2D(rot_center, angle_deg, 1.0)
    rot_mat[0, 2] += (half_diag - w) / 2.0
    rot_mat[1, 2] += (half_diag - h) / 2.0
    rotated = cv2.warpAffine(
        padded,
        rot_mat,
        (half_diag, half_diag),
        flags=cv2.INTER_NEAREST,
        borderValue=(255, 255, 255),
    )
    mask_src = np.full((h, w), 255, dtype=np.uint8)
    mask = cv2.warpAffine(
        mask_src,
        rot_mat,
        (half_diag, half_diag),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    cx, cy = round(center_uv[0]), round(center_uv[1])
    x0 = cx - half_diag // 2
    y0 = cy - half_diag // 2
    ch, cw = canvas_bgr.shape[:2]
    rx0, ry0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(cw, x0 + half_diag), min(ch, y0 + half_diag)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    roi_dst = canvas_bgr[dy0:dy1, dx0:dx1]
    roi_src = rotated[ry0 : ry0 + (dy1 - dy0), rx0 : rx0 + (dx1 - dx0)]
    roi_mask = mask[ry0 : ry0 + (dy1 - dy0), rx0 : rx0 + (dx1 - dx0)] > 0
    roi_dst[roi_mask] = roi_src[roi_mask]


def render_calibrated_scene(
    maze: MazeMap,
    *,
    cell_size_m: float = 0.25,
    cell_pixels: int = 96,
    border_pixels: int = 160,
    board_margin_m: float | None = None,
    corner_marker_ids: tuple[int, int, int, int] = DEFAULT_CORNER_IDS,
    robot_marker_id: int = DEFAULT_ROBOT_MARKER_ID,
    robot_world_pose: tuple[float, float, float] | None = None,
    robot_marker_px: int | None = None,
    corner_marker_px: int = 72,
    perspective_shift: tuple[tuple[float, float], ...] | None = None,
    aruco_dict_name: str = "DICT_4X4_50",
    show_start_goal_hints: bool = False,
) -> tuple[np.ndarray, CalibrationConfig]:
    """Render a synthetic overhead camera image containing the maze, 4 corner markers
    placed cleanly outside the maze frame, and an optional robot ArUco marker at
    continuous world pose (x_m, y_m, theta_rad).

    Returns `(image_bgr, ground_truth_calibration)`.
    """
    margin_m = (0.75 * cell_size_m) if board_margin_m is None else float(board_margin_m)
    margin_px = (margin_m / cell_size_m) * cell_pixels
    if cell_pixels < 32 or border_pixels < int(margin_px) + corner_marker_px:
        raise ValueError("border_pixels must leave room for corner markers outside the maze")
    board_w = maze.cols * cell_pixels
    board_h = maze.rows * cell_pixels
    canvas_w = board_w + 2 * border_pixels
    canvas_h = board_h + 2 * border_pixels
    canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)

    # Draw maze cells inside [border_pixels, border_pixels + board_w/h].
    for r in range(maze.rows):
        for c in range(maze.cols):
            x0 = border_pixels + c * cell_pixels
            y0 = border_pixels + r * cell_pixels
            color = (25, 25, 25) if maze.walls[r][c] else (255, 255, 255)
            canvas[y0 : y0 + cell_pixels, x0 : x0 + cell_pixels] = color

    if show_start_goal_hints:
        # Draw subtle Start/Goal floor frames BEFORE pasting the robot ArUco marker
        # so the robot marker always renders cleanly on top (just like a physical robot).
        for target_cell, color in (
            (maze.start, (200, 120, 40)),
            (maze.goal, (50, 165, 70)),
        ):
            r, c = target_cell
            x0 = border_pixels + c * cell_pixels + 6
            y0 = border_pixels + r * cell_pixels + 6
            x1 = border_pixels + (c + 1) * cell_pixels - 6
            y1 = border_pixels + (r + 1) * cell_pixels - 6
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)

    # Place 4 corner ArUco markers outside the maze corners at outward offset margin_px.
    board_corners_px = [
        (float(border_pixels - margin_px), float(border_pixels - margin_px)),
        (float(border_pixels + board_w + margin_px), float(border_pixels - margin_px)),
        (float(border_pixels + board_w + margin_px), float(border_pixels + board_h + margin_px)),
        (float(border_pixels - margin_px), float(border_pixels + board_h + margin_px)),
    ]
    for mid, corner_pt in zip(corner_marker_ids, board_corners_px):
        _paste_rotated_marker(
            canvas,
            marker_id=mid,
            center_uv=corner_pt,
            size_px=corner_marker_px,
            theta_world_rad=0.0,
            aruco_dict_name=aruco_dict_name,
        )

    # Optional robot marker at continuous world coordinates (x_m, y_m, theta_rad).
    if robot_world_pose is not None:
        rx_m, ry_m, rtheta = robot_world_pose
        u_px = border_pixels + (rx_m / cell_size_m) * cell_pixels
        v_px = border_pixels + (maze.rows - ry_m / cell_size_m) * cell_pixels
        m_px = robot_marker_px if robot_marker_px is not None else max(40, int(cell_pixels * 0.52))
        _paste_rotated_marker(
            canvas,
            marker_id=robot_marker_id,
            center_uv=(u_px, v_px),
            size_px=m_px,
            theta_world_rad=rtheta,
            aruco_dict_name=aruco_dict_name,
        )

    final_corners = board_corners_px
    if perspective_shift is not None:
        if len(perspective_shift) != 4:
            raise ValueError("perspective_shift must have 4 (du, dv) corner offsets")
        src_quad = np.array(
            [
                [0.0, 0.0],
                [canvas_w - 1.0, 0.0],
                [canvas_w - 1.0, canvas_h - 1.0],
                [0.0, canvas_h - 1.0],
            ],
            dtype=np.float32,
        )
        dst_quad = src_quad + np.asarray(perspective_shift, dtype=np.float32)
        warp_mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
        canvas = cv2.warpPerspective(
            canvas,
            warp_mat,
            (canvas_w, canvas_h),
            flags=cv2.INTER_LINEAR,
            borderValue=(220, 220, 220),
        )
        warped_corners = _apply_homography(
            warp_mat.astype(np.float64), np.asarray(board_corners_px, dtype=np.float64)
        )
        final_corners = [(float(p[0]), float(p[1])) for p in warped_corners]

    config = CalibrationConfig(
        image_width=canvas_w,
        image_height=canvas_h,
        rows=maze.rows,
        cols=maze.cols,
        cell_size_m=cell_size_m,
        corners_uv=tuple(final_corners),
        corner_marker_ids=corner_marker_ids,
        robot_marker_id=robot_marker_id,
        board_margin_m=margin_m,
        aruco_dict_name=aruco_dict_name,
    )
    return canvas, config


def generate_printable_marker_sheet(
    *,
    corner_marker_ids: tuple[int, int, int, int] = DEFAULT_CORNER_IDS,
    robot_marker_id: int = DEFAULT_ROBOT_MARKER_ID,
    marker_px: int = 260,
    aruco_dict_name: str = "DICT_4X4_50",
) -> np.ndarray:
    """Generate a high-contrast printable PNG image containing all 5 ArUco markers."""
    if marker_px < 80:
        raise ValueError("marker_px must be >= 80")
    dictionary = _get_aruco_dictionary(aruco_dict_name)
    specs = [
        (corner_marker_ids[0], f"CORNER TL (ID={corner_marker_ids[0]})"),
        (corner_marker_ids[1], f"CORNER TR (ID={corner_marker_ids[1]})"),
        (corner_marker_ids[2], f"CORNER BR (ID={corner_marker_ids[2]})"),
        (corner_marker_ids[3], f"CORNER BL (ID={corner_marker_ids[3]})"),
        (robot_marker_id, f"ROBOT TOP (ID={robot_marker_id}) -> +X"),
    ]
    pad = 60
    label_h = 48
    cell_w = marker_px + 2 * pad
    cell_h = marker_px + 2 * pad + label_h
    sheet = np.full((cell_h * 2 + 80, cell_w * 3, 3), 255, dtype=np.uint8)
    cv2.putText(
        sheet,
        f"Maze Robot ArUco Sheet ({aruco_dict_name}) - Keep white border intact",
        (pad, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    for idx, (mid, label) in enumerate(specs):
        row_i, col_i = divmod(idx, 3)
        x0 = col_i * cell_w + pad
        y0 = 80 + row_i * cell_h + pad
        marker_img = cv2.aruco.generateImageMarker(dictionary, mid, marker_px)
        sheet[y0 : y0 + marker_px, x0 : x0 + marker_px] = cv2.cvtColor(
            marker_img, cv2.COLOR_GRAY2BGR
        )
        # Draw cut guide rectangle outside quiet border.
        cv2.rectangle(
            sheet,
            (x0 - 24, y0 - 24),
            (x0 + marker_px + 24, y0 + marker_px + 24),
            (180, 180, 180),
            1,
        )
        cv2.putText(
            sheet,
            label,
            (x0 - 10, y0 + marker_px + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    return sheet
