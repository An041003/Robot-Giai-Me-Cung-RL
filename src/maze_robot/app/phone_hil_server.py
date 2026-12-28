"""PA3 Phone Camera HIL Web Server (Phone Browser Camera / IP Webcam <-> Python Core).

Serves a mobile-first control & live tracking page that streams rear-camera JPEG
frames from a phone into the Python M04/M05/M03/M06/M07 core and actuates either
the PC-screen Virtual Robot Arena or a real ESP32/Serial robot via `HardwareConfig`.
"""
from __future__ import annotations

import base64
import json
import logging
import math
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, replace
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from uuid import uuid4

import cv2
import numpy as np

from maze_robot.app.phone_monitor import PHONE_MONITOR_HTML
from maze_robot.control.proportional import Command
from maze_robot.core.maze import MazeMap
from maze_robot.hardware.transports import (
    HardwareConfig,
    TimedCommand,
    build_transport,
)
from maze_robot.integration.closed_loop import (
    ClosedLoopConfig,
    ClosedLoopNavigator,
    StepTelemetry,
    draw_tracking_overlay,
)
from maze_robot.integration.hil_display import DISPLAY_MESSAGES, display_message
from maze_robot.integration.http_safety import discard_stop_body
from maze_robot.rl.checkpoint import maze_data, maze_id
from maze_robot.rl.qlearning import train_q_learning
from maze_robot.vision.calibration import (
    DEFAULT_CORNER_IDS,
    DEFAULT_ROBOT_MARKER_ID,
    CalibrationConfig,
    calibrate_from_corner_markers,
    detect_all_aruco,
    reconstruct_walls_from_calibrated_frame,
)
from maze_robot.vision.roi import (
    FrameGeometry,
    FrameMetadata,
    FullFrameRequired,
    RoiTrackingConfig,
    robot_roi,
)

logger = logging.getLogger(__name__)


def detect_lan_ip() -> str:
    """Best-effort LAN IPv4 address for opening the web page from a phone on the same Wi-Fi."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def ensure_self_signed_cert(cert_dir: Path, *, lan_ip: str) -> tuple[Path, Path] | None:
    """Generate a local self-signed TLS cert/key via OpenSSL (supports Git-for-Windows)."""
    openssl_bin = shutil.which("openssl")
    if openssl_bin is None:
        for candidate in (
            Path("C:/Program Files/Git/usr/bin/openssl.exe"),
            Path("C:/Program Files (x86)/Git/usr/bin/openssl.exe"),
        ):
            if candidate.exists():
                openssl_bin = str(candidate)
                break
    if openssl_bin is None:
        return None
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "hil_cert.pem"
    key_path = cert_dir / "hil_key.pem"
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path
    cmd = [
        openssl_bin,
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-days",
        "30",
        "-subj",
        f"/CN={lan_ip}",
        "-addext",
        f"subjectAltName=IP:{lan_ip},IP:127.0.0.1,DNS:localhost",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        logger.warning("OpenSSL cert generation failed: %s", res.stderr.strip())
        return None
    return cert_path, key_path


def _recommended_qlearning_budget(maze: MazeMap) -> tuple[int, int]:
    cells = maze.rows * maze.cols
    if cells <= 36:
        return 1500, 150
    return min(6000, max(4000, cells * 60)), max(250, cells * 4)


class HilSession:
    """Thread-safe controller bridging phone/IP camera frames with M04-M09 Python core."""

    def __init__(
        self,
        maze: MazeMap,
        hardware_config: HardwareConfig,
        *,
        cell_size_m: float = 0.25,
        board_margin_m: float | None = None,
        marker_height_m: float = 0.0,
        camera_height_m: float | None = None,
        planner: str = "qlearning",
        q_values: dict[tuple[tuple[int, int], int], float] | None = None,
        closed_loop_config: ClosedLoopConfig | None = None,
        roi_config: RoiTrackingConfig | None = None,
        recordings_dir: str | Path = "artifacts/recordings",
    ) -> None:
        if not math.isfinite(marker_height_m) or marker_height_m < 0:
            raise ValueError("marker_height_m must be finite and >= 0")
        if camera_height_m is not None and (
            not math.isfinite(camera_height_m) or camera_height_m <= marker_height_m
        ):
            raise ValueError("camera_height_m must be finite and > marker_height_m")
        self.marker_height_m = marker_height_m
        self.camera_height_m = camera_height_m
        self.maze = maze
        self.roi_config = roi_config or RoiTrackingConfig()
        self.hardware_config = hardware_config
        self.transport = build_transport(hardware_config)
        self.cell_size_m = cell_size_m
        self.board_margin_m = (
            0.75 * cell_size_m if board_margin_m is None else float(board_margin_m)
        )
        self.planner = planner.lower()
        self.q_values = q_values
        if self.planner == "qlearning" and self.q_values is None:
            episodes, max_steps = _recommended_qlearning_budget(self.maze)
            trained = train_q_learning(
                self.maze, episodes=episodes, seed=42, max_steps=max_steps,
            )
            self.q_values = trained.q_values
        self.closed_loop_config = closed_loop_config or ClosedLoopConfig(
            position_tolerance_m=max(.02, cell_size_m*.18),
            max_pulse_s=min(.35, hardware_config.max_pulse_s),
            min_pulse_s=min(.08, hardware_config.max_pulse_s),
            forward_speed_ratio=min(.45, hardware_config.max_speed_ratio),
            turn_speed_ratio=min(.4, hardware_config.max_speed_ratio),
            settle_time_s=hardware_config.settle_time_s,
        )
        if (self.closed_loop_config.max_pulse_s > hardware_config.max_pulse_s
                or max(self.closed_loop_config.forward_speed_ratio,
                       self.closed_loop_config.turn_speed_ratio) > hardware_config.max_speed_ratio):
            raise ValueError("Controller exceeds configured transport safety limits")
        self.calibration: CalibrationConfig | None = None
        self.navigator: ClosedLoopNavigator | None = None
        self.auto_mode = False
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_overlay_jpeg: bytes | None = None
        self._latest_telemetry: StepTelemetry | None = None
        self._latest_markers: list[int] = []
        self._frame_count = 0
        self._last_frame_t = 0.0
        self._fps = 0.0
        self._seq = 0
        self._cam_stop = threading.Event()
        self._cam_thread: threading.Thread | None = None
        self._cam_source: str | None = None
        self.safety_error: str | None = None
        self.capture_source = "unverified"
        self.run_metadata: dict[str, Any] = {}
        self._archived_runs: list[dict[str, Any]] = []
        self.run_id = uuid4().hex
        self._run_started_t: float | None = None
        self._run_ended_t: float | None = None
        self._run_started_at: str | None = None
        self._run_frame_start = 0
        self.outcome = "not_started"
        self._run_telemetry: list[StepTelemetry] = []
        self._run_frame_transport: list[dict[str, Any]] = []
        self._roi_context = uuid4().hex
        self._roi_hint: dict[str, Any] | None = None
        self._last_frame_kind = "full"
        self._display_frame: np.ndarray | None = None
        self._last_full_frame_t = 0.0
        self._last_overlay_t = 0.0
        self._preview_frame_count = 0
        self._last_transport: dict[str, Any] = {}
        self.recordings_dir = Path(recordings_dir)
        self._recording = False
        self._rec_writer: cv2.VideoWriter | None = None
        self._rec_fps = 10.0
        self._rec_size: tuple[int, int] | None = None
        self._rec_path: Path | None = None
        self._rec_started_t: float | None = None
        self._rec_frames_written = 0
        self._rec_last_frame: np.ndarray | None = None
        self._last_recording_path: Path | None = None
        self._latest_overlay_bgr: np.ndarray | None = None

    def _invalidate_roi_unlocked(self) -> None:
        self._roi_context = uuid4().hex
        self._roi_hint = None

    def request_full_frame(self) -> None:
        """Recoverable crop-context mismatch: STOP first; watchdog remains active."""
        with self._lock:
            self._roi_hint = None
            if self.auto_mode:
                self.transport.stop()

    def check_camera_watchdog(self, *, now_s: float | None = None) -> None:
        """Called independently of frame upload by PhoneHilServer's watchdog thread."""
        now = time.monotonic() if now_s is None else now_s
        with self._lock:
            limit = (self.closed_loop_config or ClosedLoopConfig()).max_pose_age_s
            if self.auto_mode and now - self._last_frame_t > limit:
                self._fail_safe_unlocked("camera_timeout")

    def _fail_safe_unlocked(self, reason: str) -> None:
        self.auto_mode = False
        self.safety_error = reason
        self.transport.stop()
        self._set_display_command_unlocked("FAILED",Command.STOP,reason)
        if self.navigator is not None:
            self.navigator.state = type(self.navigator.state).FAILED
            self.navigator.failure_reason = reason
        if self._run_started_t is not None and self._run_ended_t is None:
            self.outcome = "failed"
            self._run_ended_t = time.monotonic()

    def _set_display_command_unlocked(self, state: str, command: Command, reason: str,
                                      duration_s: float = 0.0) -> None:
        # Display state reflects a real command/state change. The immutable AUTO
        # telemetry records remain unchanged in the experiment log.
        if self._latest_telemetry is not None:
            self._latest_telemetry = replace(self._latest_telemetry, timestamp_s=time.monotonic(),
                state=state, command=command.value, reason=reason, duration_s=duration_s)

    def set_run_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """Record the actual trial protocol, never infer physical conditions from frames."""
        allowed = {"condition", "noise_seed", "protocol_id", "trial_label"}
        if not isinstance(metadata, dict) or set(metadata) - allowed:
            raise ValueError("Unsupported run metadata fields")
        with self._lock:
            if self._run_started_t is not None:
                raise ValueError("Reset before changing the trial protocol")
            self.run_metadata = dict(metadata)
            return self._status_unlocked()

    def _rebuild_navigator_unlocked(self) -> None:
        if self.calibration is None:
            self.navigator = None
            return
        self.navigator = ClosedLoopNavigator(
            self.maze,
            self.calibration,
            self.transport,
            config=self.closed_loop_config,
            planner=self.planner,
            q_values=self.q_values,
        )

    def calibrate_latest(
        self,
        *,
        rows: int | None = None,
        cols: int | None = None,
        cell_size_m: float | None = None,
        board_margin_m: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._run_started_t is not None:
                raise ValueError("Export/reset the current run before recalibrating")
            if self._latest_frame is None:
                raise ValueError("No camera frame received yet")
            if self._last_frame_kind != "full":
                raise FullFrameRequired("Full frame required for calibration")
            r = self.maze.rows if rows is None else int(rows)
            c = self.maze.cols if cols is None else int(cols)
            if (r, c) != (self.maze.rows, self.maze.cols):
                raise ValueError("Calibration dimensions must match the selected maze")
            s = self.cell_size_m if cell_size_m is None else float(cell_size_m)
            m = self.board_margin_m if board_margin_m is None else float(board_margin_m)
            cal = calibrate_from_corner_markers(
                self._latest_frame,
                rows=r,
                cols=c,
                cell_size_m=s,
                board_margin_m=m,
                corner_marker_ids=DEFAULT_CORNER_IDS,
                robot_marker_id=DEFAULT_ROBOT_MARKER_ID,
                marker_height_m=self.marker_height_m,
                camera_height_m=self.camera_height_m,
            )
            self.cell_size_m = s
            self.board_margin_m = m
            self.calibration = cal
            self._rebuild_navigator_unlocked()
            self._invalidate_roi_unlocked()
            return {"calibrated": True, "calibration": cal.to_dict()}

    def reconstruct_maze_from_latest(self, *, adaptive: bool = True) -> dict[str, Any]:
        with self._lock:
            if self._run_started_t is not None:
                raise ValueError("Export/reset the current run before reconstructing the maze")
            if self._latest_frame is None or self.calibration is None:
                raise ValueError("Calibrate 4 corner markers before reconstructing maze")
            if self._last_frame_kind != "full":
                raise FullFrameRequired("Full frame required for reconstruction")
            walls = reconstruct_walls_from_calibrated_frame(
                self._latest_frame, self.calibration, adaptive=adaptive
            )
            start = self.maze.start
            goal = self.maze.goal
            if walls[start[0]][start[1]] or walls[goal[0]][goal[1]]:
                raise ValueError("Reconstructed walls blocked start or goal cell")
            candidate = MazeMap(walls=walls, start=start, goal=goal)
            from maze_robot.planning.bfs import shortest_path
            if shortest_path(candidate) is None:
                raise ValueError("Reconstructed maze has no start-to-goal path")
            self.maze = candidate
            self.q_values = None  # A reconstructed map invalidates any previous policy.
            if self.planner == "qlearning":
                episodes, max_steps = _recommended_qlearning_budget(self.maze)
                trained = train_q_learning(
                    self.maze, episodes=episodes, seed=42, max_steps=max_steps,
                )
                self.q_values = trained.q_values
            self._rebuild_navigator_unlocked()
            return {"reconstructed": True, "rows": self.maze.rows, "cols": self.maze.cols}

    def set_mode(self, *, auto: bool | None = None, planner: str | None = None) -> dict[str, Any]:
        if auto is not None and type(auto) is not bool:
            raise ValueError("auto must be a JSON boolean")
        with self._lock:
            if planner is not None:
                p = str(planner).lower()
                if p not in ("qlearning", "bfs", "astar"):
                    raise ValueError(f"Unsupported planner: {planner}")
                if self._run_started_t is not None and p != self.planner:
                    raise ValueError("Reset before changing planner")
                self.planner = p
                if p == "qlearning" and self.q_values is None:
                    episodes, max_steps = _recommended_qlearning_budget(self.maze)
                    trained = train_q_learning(
                        self.maze, episodes=episodes, seed=42, max_steps=max_steps,
                    )
                    self.q_values = trained.q_values
                if self._run_started_t is None:
                    self._rebuild_navigator_unlocked()
            if auto is not None:
                if auto and self.navigator is None:
                    raise ValueError("Calibrate 4 corner ArUco markers before enabling AUTO")
                if auto and self.outcome in ("failed", "stopped", "goal_reached"):
                    raise ValueError("Reset before starting a new run")
                if auto and self._run_started_t is None:
                    self.navigator.reset_session()
                    self._run_started_t = time.monotonic()
                    self._run_started_at = datetime.now(UTC).isoformat()
                    self._run_frame_start = self._frame_count
                    self.outcome = "running"
                if bool(auto) != self.auto_mode:
                    self._invalidate_roi_unlocked()
                self.auto_mode = bool(auto)
                if not self.auto_mode:
                    self.transport.stop()
                    self._set_display_command_unlocked("IDLE",Command.STOP,"paused")
            return self._status_unlocked()

    def send_manual(
        self,
        command_name: str,
        *,
        speed_ratio: float = 0.45,
        duration_ms: float = 220.0,
    ) -> dict[str, Any]:
        cmd = Command(str(command_name).upper())
        with self._lock:
            self.auto_mode = False
            if self._run_started_t is not None and self._run_ended_t is None:
                self.outcome = "stopped"
                self._run_ended_t = time.monotonic()
            self._seq += 1
            timed = TimedCommand(
                command=cmd,
                speed_ratio=0.0 if cmd == Command.STOP else float(speed_ratio),
                duration_s=0.0 if cmd == Command.STOP else float(duration_ms) / 1000.0,
                seq=self._seq,
            )
            if cmd == Command.STOP:
                self.transport.stop()
            elif hasattr(self.transport, "send_timed"):
                self.transport.send_timed(timed)
            else:
                self.transport.send(cmd)
            self._set_display_command_unlocked("IDLE",cmd,"manual_timed_pulse",timed.duration_s)
            return {"sent": timed.to_payload(), **self._status_unlocked()}

    def emergency_stop(self) -> dict[str, Any]:
        with self._lock:
            self.auto_mode = False
            if self._run_started_t is not None and self._run_ended_t is None:
                self.outcome = "stopped"
                self._run_ended_t = time.monotonic()
            if self.navigator is not None:
                self.navigator.emergency_stop()
            else:
                self.transport.stop()
            self._set_display_command_unlocked("EMERGENCY_STOPPED",Command.STOP,"emergency_stop")
            return self._status_unlocked()

    def reset_run(self, *, reset_arena: bool = True) -> dict[str, Any]:
        with self._lock:
            self.auto_mode = False
            if self._run_started_t is not None:
                if self._run_ended_t is None:
                    self.outcome = "stopped"
                    self._run_ended_t = time.monotonic()
                self._archived_runs.append(self._export_unlocked())
            self.run_id = uuid4().hex
            self._run_started_t = self._run_ended_t = None
            self._run_started_at = None
            self.outcome = "not_started"
            self._run_telemetry.clear()
            self._run_frame_transport.clear()
            self._invalidate_roi_unlocked()
            self.safety_error = None
            self._latest_telemetry = None
            if self.navigator is not None:
                self.navigator.reset_session()
            self.transport.stop()
            endpoint = (
                self.hardware_config.endpoint_url.rstrip("/")
                if self.hardware_config.mode == "virtual_arena"
                else None
            )
        if reset_arena and endpoint:
            self._post_arena_helper(f"{endpoint}/reset", {})
        return self.status()

    def trigger_disturb(self, *, dtheta_rad: float = 0.55) -> dict[str, Any]:
        if self.hardware_config.mode != "virtual_arena":
            raise ValueError("Disturbance button is only available in virtual_arena mode")
        endpoint = self.hardware_config.endpoint_url.rstrip("/")
        return self._post_arena_helper(f"{endpoint}/disturb", {"dtheta_rad": dtheta_rad})

    @staticmethod
    def _post_arena_helper(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {"ok": True}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {"ok": False, "error": str(exc)}

    def process_frame_bgr(
        self, frame_bgr: np.ndarray, **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            return self._process_frame_bgr(frame_bgr, **kwargs)
        except FullFrameRequired:
            self.request_full_frame()
            raise
        except Exception:
            with self._lock:
                self._fail_safe_unlocked("frame_or_transport_error")
            raise

    def _process_frame_bgr(
        self,
        frame_bgr: np.ndarray,
        *,
        include_overlay_b64: bool = False,
        frame_age_s: float = 0.0,
        capture_source: str = "unverified",
        frame_metadata: FrameMetadata | None = None,
        payload_bytes: int | None = None,
        decode_ms: float | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic()
        if (frame_bgr is None or frame_bgr.size == 0
                or not math.isfinite(frame_age_s) or frame_age_s < 0):
            raise ValueError("Invalid camera frame or acquisition age")
        packet = frame_metadata or FrameMetadata(
            FrameGeometry(frame_bgr.shape[1], frame_bgr.shape[0]))
        geometry = packet.geometry
        is_roi = geometry.validate(frame_bgr)
        frame_age_s += packet.acquisition_age_s
        if not math.isfinite(frame_age_s) or frame_age_s < 0:
            raise ValueError("Invalid frame acquisition age")
        process_started = time.perf_counter()
        with self._lock:
            if is_roi and (not self.auto_mode or self.calibration is None
                           or packet.context_id != self._roi_context
                           or self._roi_hint is None or self._display_frame is None):
                raise FullFrameRequired("Full frame required for ROI context")
            if is_roi and (geometry.full_width != self.calibration.image_width
                           or geometry.full_height != self.calibration.image_height):
                raise ValueError("ROI dimensions do not match calibration")
            if is_roi and [geometry.x, geometry.y, frame_bgr.shape[1], frame_bgr.shape[0]] != [
                    self._roi_hint[k] for k in ("x", "y", "width", "height")]:
                raise FullFrameRequired("Full frame required for ROI context")
            self.capture_source = capture_source
            self._frame_count += 1
            if self._last_frame_t > 0:
                dt = max(1e-3, now - self._last_frame_t)
                self._fps = 0.7 * self._fps + 0.3 * (1.0 / dt) if self._fps > 0 else 1.0 / dt
            self._last_frame_t = now
            self._last_frame_kind = "roi" if is_roi else "full"
            if is_roi:
                h, w = frame_bgr.shape[:2]
                self._display_frame[geometry.y:geometry.y+h, geometry.x:geometry.x+w] = frame_bgr
            else:
                self._latest_frame = frame_bgr
                self._display_frame = frame_bgr.copy()
                self._last_full_frame_t = now
            display = self._display_frame
            was_auto = self.auto_mode

            if self.navigator is not None and self.calibration is not None:
                # Re-calibrate automatically if phone rotated/changed resolution? Reject mismatch
                # clearly rather than silently distorting homography.
                w, h = geometry.full_width, geometry.full_height
                if w == self.calibration.image_width and h == self.calibration.image_height:
                    tracker = self.navigator
                    if not was_auto and self._run_started_t is not None and self._run_ended_t is None:
                        # Preview a paused trial without mutating its targets/counters/state.
                        tracker = ClosedLoopNavigator(self.maze, self.calibration, self.transport,
                            config=self.closed_loop_config, planner=self.planner, q_values=self.q_values)
                    tel, markers = tracker.process_frame(
                        frame_bgr, now_s=now, frame_age_s=frame_age_s,
                        auto_actuate=self.auto_mode, frame_geometry=geometry,
                    )
                    self._latest_telemetry = tel
                    self._latest_markers = list(tel.markers_found)
                    if was_auto:
                        self._run_telemetry.append(tel)
                    if self.auto_mode and tel.state in ("FAILED", "GOAL_REACHED"):
                        self.auto_mode = False
                        self.outcome = "goal_reached" if tel.state == "GOAL_REACHED" else "failed"
                        self._run_ended_t = now
                    overlay = draw_tracking_overlay(
                        display,
                        calibration=self.calibration,
                        telemetry=tel,
                        markers=markers,
                        maze=self.maze,
                        path=self.navigator.last_path,
                    )
                else:
                    markers = detect_all_aruco(frame_bgr)
                    self._latest_markers = sorted(markers.keys())
                    self._fail_safe_unlocked("calibration_frame_mismatch")
                    overlay = draw_tracking_overlay(frame_bgr, markers=markers)
            else:
                markers = detect_all_aruco(frame_bgr)
                self._latest_markers = sorted(markers.keys())
                overlay = draw_tracking_overlay(frame_bgr, markers=markers)

            marker = markers.get(self.calibration.robot_marker_id if self.calibration
                                 else DEFAULT_ROBOT_MARKER_ID)
            unsuitable_pose = (self._latest_telemetry is not None and
                self._latest_telemetry.reason in ('pose_stale', 'invalid_pose', 'pose_outside_free_cell'))
            self._roi_hint = (robot_roi(marker, (geometry.full_width, geometry.full_height),
                                       size=self.roi_config.window_px)
                              if marker is not None and self.calibration is not None
                              and not unsuitable_pose else None)
            if self._roi_hint is not None:
                self._roi_hint["context_id"] = self._roi_context
            if is_roi:
                cv2.rectangle(overlay, (geometry.x, geometry.y),
                    (geometry.x + frame_bgr.shape[1], geometry.y + frame_bgr.shape[0]),
                    (255, 180, 40), 2)
            self._latest_overlay_bgr = overlay
            if self._recording:
                self._write_recording_frame_unlocked(overlay, now)
            # Preview has a separate cadence; control still runs on every fresh ROI.
            if (not is_roi or include_overlay_b64 or
                    now - self._last_overlay_t >= self.roi_config.preview_period_s):
                preview_img = overlay
                if overlay.shape[1] > 960:
                    scale = 960.0 / overlay.shape[1]
                    preview_img = cv2.resize(
                        overlay,
                        (960, max(1, round(overlay.shape[0] * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                ok, encoded = cv2.imencode(".jpg", preview_img, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
                self._latest_overlay_jpeg = encoded.tobytes() if ok else None
                self._last_overlay_t = now
                self._preview_frame_count = self._frame_count
            self._last_transport = {
                "timestamp_s": now,
                "kind": self._last_frame_kind, "frame_id": packet.frame_id,
                "crop_xywh": [geometry.x, geometry.y, frame_bgr.shape[1], frame_bgr.shape[0]],
                "full_size": [geometry.full_width, geometry.full_height],
                "payload_bytes": payload_bytes, "decode_ms": decode_ms,
                "acquisition_age_s": frame_age_s,
                "process_ms": (time.perf_counter() - process_started) * 1000.0,
            }
            if was_auto:
                self._run_frame_transport.append(dict(self._last_transport))
            out = self._status_unlocked()
            if include_overlay_b64 and self._latest_overlay_jpeg is not None:
                out["overlay_b64"] = base64.b64encode(self._latest_overlay_jpeg).decode("ascii")
            return out

    def start_ip_camera(self, source: str) -> dict[str, Any]:
        """Fallback: pull frames from IP Webcam URL or local USB webcam index."""
        self.stop_ip_camera()
        cam_arg: int | str = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(cam_arg)
        if not cap.isOpened():
            raise ValueError(f"Unable to open camera source: {source}")
        self._cam_stop.clear()
        self._cam_source = source

        def _worker() -> None:
            try:
                while not self._cam_stop.is_set():
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        self.process_frame_bgr(frame, include_overlay_b64=False,
                            capture_source="usb_camera" if source.isdigit() else "ip_camera")
                    else:
                        time.sleep(0.05)
            finally:
                cap.release()

        self._cam_thread = threading.Thread(target=_worker, daemon=True, name="hil-ip-camera")
        self._cam_thread.start()
        return {"connected": True, "source": source}

    def stop_ip_camera(self) -> None:
        self._cam_stop.set()
        if self._cam_thread is not None:
            self._cam_thread.join(timeout=2.0)
            self._cam_thread = None
        self._cam_source = None

    def latest_overlay_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_overlay_jpeg

    def _open_recording_writer_unlocked(self, frame_bgr: np.ndarray) -> bool:
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        h, w = frame_bgr.shape[:2]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidates = (
            (self.recordings_dir / f"hil_{stamp}.mp4", "mp4v"),
            (self.recordings_dir / f"hil_{stamp}.avi", "MJPG"),
        )
        for idx, (base_path, fourcc_name) in enumerate(candidates):
            candidate = base_path
            if candidate.exists():
                candidate = base_path.with_name(f"{base_path.stem}_{uuid4().hex[:6]}{base_path.suffix}")
            writer = cv2.VideoWriter(
                str(candidate),
                cv2.VideoWriter_fourcc(*fourcc_name),
                self._rec_fps,
                (w, h),
            )
            if writer.isOpened():
                self._rec_writer = writer
                self._rec_path = candidate
                self._rec_size = (w, h)
                return True
            writer.release()
            if idx == 0:
                logger.warning("mp4v codec unavailable; falling back to MJPG AVI")
        return False

    def _write_recording_frame_unlocked(self, frame_bgr: np.ndarray, now: float) -> None:
        if not self._recording:
            return
        if self._rec_writer is None:
            if not self._open_recording_writer_unlocked(frame_bgr):
                self._recording = False
                self._rec_started_t = None
                raise OSError("Unable to open video writer")
        assert self._rec_size is not None and self._rec_writer is not None
        target_w, target_h = self._rec_size
        if frame_bgr.shape[1] != target_w or frame_bgr.shape[0] != target_h:
            frame_out = cv2.resize(frame_bgr, (target_w, target_h))
        else:
            frame_out = frame_bgr
        if self._rec_started_t is None:
            self._rec_started_t = now
        elapsed = max(0.0, now - self._rec_started_t)
        target_count = int(elapsed * self._rec_fps) + 1
        repeat = max(1, min(20, target_count - self._rec_frames_written))
        for _ in range(repeat):
            self._rec_writer.write(frame_out)
            self._rec_frames_written += 1
        self._rec_last_frame = frame_out

    def _stop_recording_unlocked(self) -> None:
        writer = self._rec_writer
        path = self._rec_path
        self._recording = False
        self._rec_writer = None
        self._rec_size = None
        self._rec_started_t = None
        self._rec_last_frame = None
        if writer is not None:
            writer.release()
        if path is not None and path.exists() and path.stat().st_size > 0:
            self._last_recording_path = path
        self._rec_path = None
        self._rec_frames_written = 0

    def start_recording(self) -> dict[str, Any]:
        with self._lock:
            if not self._recording:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self._recording = True
                self._rec_started_t = time.monotonic()
                self._rec_frames_written = 0
                self._rec_path = self.recordings_dir / f"hil_{stamp}.mp4"
                if self._latest_overlay_bgr is not None:
                    self._write_recording_frame_unlocked(self._latest_overlay_bgr, self._rec_started_t)
            return self._status_unlocked()

    def stop_recording(self) -> dict[str, Any]:
        with self._lock:
            self._stop_recording_unlocked()
            return self._status_unlocked()

    def toggle_recording(self) -> dict[str, Any]:
        with self._lock:
            if self._recording:
                self._stop_recording_unlocked()
            else:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self._recording = True
                self._rec_started_t = time.monotonic()
                self._rec_frames_written = 0
                self._rec_path = self.recordings_dir / f"hil_{stamp}.mp4"
                if self._latest_overlay_bgr is not None:
                    self._write_recording_frame_unlocked(self._latest_overlay_bgr, self._rec_started_t)
            return self._status_unlocked()

    def latest_recording_path(self) -> Path | None:
        with self._lock:
            if self._last_recording_path is not None and self._last_recording_path.exists():
                return self._last_recording_path
            return None

    def export_telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {**self._export_unlocked(), "archived_runs": list(self._archived_runs)}

    def _export_unlocked(self) -> dict[str, Any]:
            items = (
                [t.to_dict() for t in self._run_telemetry]
                if self.navigator is not None
                else []
            )
            return {
                "schema_version": 2,
                "run_id": self.run_id,
                "started_at": self._run_started_at,
                "outcome": self.outcome,
                "maze_id": maze_id(self.maze),
                "maze": maze_data(self.maze),
                "run_metadata": dict(self.run_metadata),
                "capture_source": self.capture_source,
                "control_config": asdict(self.navigator.config) if self.navigator else None,
                "elapsed_s": ((self._run_ended_t or time.monotonic()) - self._run_started_t
                              if self._run_started_t is not None else None),
                "frame_count": len(self._run_telemetry),
                "planner": self.planner,
                "hardware_mode": self.hardware_config.mode,
                "calibration": self.calibration.to_dict() if self.calibration else None,
                "visited_cells": (
                    [list(c) for c in self.navigator.visited_cells] if self.navigator else []
                ),
                "recoveries": self.navigator.recoveries if self.navigator else 0,
                "commands_sent": self.navigator.commands_sent if self.navigator else 0,
                "telemetry": items,
                "frame_transport": list(self._run_frame_transport),
                "roi_protocol": {**asdict(self.roi_config), "native_pixel_crop": True},
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_unlocked()

    def _status_unlocked(self) -> dict[str, Any]:
        return {
            "calibrated": self.calibration is not None,
            "auto_mode": self.auto_mode,
            "planner": self.planner,
            "hardware_mode": self.hardware_config.mode,
            "endpoint_url": self.hardware_config.endpoint_url,
            "frame_count": self._frame_count,
            "fps": round(self._fps, 1),
            "markers_found": list(self._latest_markers),
            "ip_camera": self._cam_source,
            "telemetry": self._latest_telemetry.to_dict() if self._latest_telemetry else None,
            "safety_error": self.safety_error,
            "run_id": self.run_id,
            "outcome": self.outcome,
            "tracking": {
                "context_id": self._roi_context,
                "roi": self._roi_hint if self.auto_mode else None,
                "request_full_frame": not self.auto_mode or self._roi_hint is None,
                "last_frame_kind": self._last_frame_kind,
                "full_refresh_ms": self.roi_config.full_refresh_ms,
                "full_background_age_s": (round(time.monotonic()-self._last_full_frame_t, 2)
                                           if self._last_full_frame_t else None),
                "preview_frame_count": self._preview_frame_count,
                "last_transport": dict(self._last_transport),
            },
            "recording": {
                "active": self._recording,
                "frames": self._rec_frames_written,
                "duration_s": round(time.monotonic() - self._rec_started_t, 1) if (self._recording and self._rec_started_t is not None) else 0.0,
                "filename": self._rec_path.name if (self._recording and self._rec_path is not None) else None,
                "last_filename": self._last_recording_path.name if self._last_recording_path is not None else None,
                "last_path": str(self._last_recording_path) if self._last_recording_path is not None else None,
            },
        }

    def close(self) -> None:
        self.stop_ip_camera()
        with self._lock:
            self._stop_recording_unlocked()
        self.emergency_stop()


PHONE_HIL_HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Điều khiển Robot</title>
<style>
  :root {
    color-scheme: dark;
    --bg:#0f1419; --panel:#171f27; --border:#2a3542; --text:#e8eef5; --muted:#93a4b8;
    --accent:#22c55e; --warn:#f59e0b; --danger:#ef4444; --blue:#38bdf8;
  }
  * { box-sizing:border-box; font-family:system-ui,-apple-system,sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); min-height:100vh; display:flex; flex-direction:column; }
  header {
    display:flex; align-items:center; justify-content:space-between; gap:12px;
    padding:10px 14px; background:var(--panel); border-bottom:1px solid var(--border);
  }
  .brand { display:flex; flex-direction:column; gap:2px; min-width:0; }
  h1 { margin:0; font-size:16px; font-weight:600; line-height:1.2; }
  .meta { font-size:12px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  main {
    flex:1; display:grid; grid-template-columns:1fr 290px; gap:12px;
    padding:12px; min-height:0;
  }
  .screen-col { display:flex; flex-direction:column; gap:8px; min-width:0; min-height:0; }
  .viewport {
    flex:1; min-height:240px; background:#090d11; border:1px solid var(--border);
    border-radius:8px; display:flex; align-items:center; justify-content:center; overflow:hidden;
  }
  .preview { width:100%; height:100%; max-height:calc(100vh - 118px); object-fit:contain; display:block; }
  .bar {
    display:flex; align-items:center; justify-content:space-between; gap:12px;
    font-size:13px; min-height:22px; color:var(--muted);
  }
  #msg { color:var(--blue); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  #recDownload { color:var(--accent); text-decoration:none; font-weight:600; white-space:nowrap; display:none; }
  #recDownload:hover { text-decoration:underline; }
  .controls-col { display:flex; flex-direction:column; gap:10px; }
  .panel {
    background:var(--panel); border:1px solid var(--border); border-radius:8px;
    padding:10px; display:flex; flex-direction:column; gap:8px;
  }
  .row { display:flex; gap:8px; align-items:center; }
  .row > * { flex:1; min-width:0; }
  .row-auto { display:flex; gap:8px; align-items:center; justify-content:space-between; font-size:13px; color:var(--muted); }
  .check { display:flex; align-items:center; gap:6px; color:var(--text); cursor:pointer; user-select:none; }
  .check input { width:auto; margin:0; }
  button, select, input {
    background:#222d38; color:var(--text); border:1px solid var(--border);
    border-radius:6px; padding:8px 10px; font-size:13px; transition:background-color 150ms ease, border-color 150ms ease;
  }
  button { cursor:pointer; font-weight:600; }
  button:hover { background:#2b3846; }
  button:focus-visible, select:focus-visible, input:focus-visible { outline:2px solid var(--blue); outline-offset:1px; }
  button.primary { background:var(--accent); color:#07140b; border-color:var(--accent); }
  button.primary:hover { background:#1eb054; }
  button.danger { background:var(--danger); color:#fff; border-color:var(--danger); }
  button.danger:hover { background:#dc2626; }
  button.estop { padding:9px 14px; font-size:13px; font-weight:700; white-space:nowrap; flex-shrink:0; }
  button.rec-active { background:var(--danger); color:#fff; border-color:var(--danger); }
  button.rec-active:hover { background:#dc2626; }
  .dpad { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; }
  .dpad button { padding:11px 6px; touch-action:none; user-select:none; }
  .speed-row { display:flex; align-items:center; justify-content:space-between; gap:8px; font-size:12px; color:var(--muted); }
  .speed-row input { width:72px; padding:5px 8px; }
  video { display:none; }
  @media (max-width:860px) {
    main { grid-template-columns:1fr; padding:10px; }
    .preview { max-height:46vh; }
    .viewport { min-height:200px; }
  }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Điều khiển Robot</h1>
      <div id="statusLine" class="meta">Đang chờ · 0 FPS · Markers: --</div>
    </div>
    <button class="danger estop" onclick="emergencyStop()">DỪNG KHẨN CẤP</button>
  </header>

  <main>
    <section class="screen-col">
      <div class="viewport">
        <img id="overlay" class="preview" alt="Màn hình camera robot" />
      </div>
      <div class="bar">
        <span id="msg">Sẵn sàng</span>
        <a id="recDownload" href="/api/recording/latest" download>Tải video</a>
      </div>
      <video id="video" playsinline autoplay muted></video>
      <canvas id="canvas" style="display:none"></canvas>
    </section>

    <aside class="controls-col">
      <div class="panel">
        <div class="row">
          <button class="primary" onclick="startPhoneCam()">Bật Cam</button>
          <button onclick="stopPhoneCam()">Tắt Cam</button>
        </div>
        <div class="row">
          <select id="cameraQuality" aria-label="Chất lượng camera" onchange="stopPhoneCam()">
            <option value="720" selected>720p</option>
            <option value="1080">1080p</option>
            <option value="hd">HD 4:3</option>
            <option value="low">Tiết kiệm</option>
          </select>
          <label class="check" style="flex:0 0 auto;"><input id="roiEnabled" type="checkbox" checked />ROI</label>
        </div>
        <button id="btnRecord" onclick="toggleRecord()">● Ghi hình</button>
      </div>

      <div class="panel">
        <select id="planner" aria-label="Thuật toán" onchange="apiPost('/api/mode',{planner:this.value})">
          <option value="qlearning">Q-Learning (RL)</option>
          <option value="bfs">BFS (Baseline)</option>
          <option value="astar">A* (Baseline)</option>
        </select>
        <div class="row">
          <button onclick="apiPost('/api/calibrate',{})">Hiệu chuẩn</button>
          <button onclick="apiPost('/api/reconstruct',{})">Dựng Map</button>
        </div>
        <div class="row">
          <button class="primary" onclick="stopContinuousDrive(false); apiPost('/api/mode',{auto:true})">Tự động</button>
          <button onclick="stopContinuousDrive(false); apiPost('/api/mode',{auto:false})">Tạm dừng</button>
        </div>
        <button onclick="stopContinuousDrive(false); apiPost('/api/reset',{reset_arena:true})">Reset</button>
      </div>

      <div class="panel">
        <div class="dpad">
          <div></div>
          <button id="btnForward"
            onpointerdown="startHoldDrive('FORWARD', event)" onpointerup="stopHoldDrive(true)"
            onpointerleave="stopHoldDrive(true)" onpointercancel="stopHoldDrive(true)"
            oncontextmenu="return false">TIẾN</button>
          <div></div>
          <button id="btnLeft"
            onpointerdown="startHoldDrive('LEFT', event)" onpointerup="stopHoldDrive(true)"
            onpointerleave="stopHoldDrive(true)" onpointercancel="stopHoldDrive(true)"
            oncontextmenu="return false">TRÁI</button>
          <button class="danger" onclick="manual('STOP')">DỪNG</button>
          <button id="btnRight"
            onpointerdown="startHoldDrive('RIGHT', event)" onpointerup="stopHoldDrive(true)"
            onpointerleave="stopHoldDrive(true)" onpointercancel="stopHoldDrive(true)"
            oncontextmenu="return false">PHẢI</button>
          <div></div>
          <button id="btnBackward"
            onpointerdown="startHoldDrive('BACKWARD', event)" onpointerup="stopHoldDrive(true)"
            onpointerleave="stopHoldDrive(true)" onpointercancel="stopHoldDrive(true)"
            oncontextmenu="return false">LÙI</button>
          <div></div>
        </div>
        <div class="speed-row">
          <label for="turnSpeed">Tốc độ xoay (W/A/S/D · Space)</label>
          <input id="turnSpeed" type="number" min="0.15" max="0.65" step="0.05" value="0.40" />
        </div>
      </div>
    </aside>
  </main>

<script>
let stream = null, timer = null, busy = false, camRunning = false;
let roiHint = null, roiContext = '', captureAuto = false, captureCalibrated = false;
let forceFullCapture = true, lastFullCapture = 0, fullRefreshMs = 2000, frameSequence = 0;
let lastPhoneOverlayAt = 0;
let recordingActive = false;
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const overlay = document.getElementById('overlay');
const msg = document.getElementById('msg');
const btnRecord = document.getElementById('btnRecord');
const recDownload = document.getElementById('recDownload');
const labels = __HIL_VI_MESSAGES__;

function vi(code) {
  if ((code || '').startsWith('preview:')) return 'Xem trước: ' + vi(code.slice(8));
  return labels[code] || 'Chưa có mô tả';
}
function cameraError(e) {
  const messages = {
    NotAllowedError:'Chưa được cấp quyền camera. Hãy cho phép camera trong Chrome.',
    NotFoundError:'Không tìm thấy camera trên thiết bị.',
    NotReadableError:'Không mở được camera. Hãy đóng ứng dụng khác đang dùng camera.',
    OverconstrainedError:'Camera không hỗ trợ cấu hình yêu cầu.',
    SecurityError:'Trình duyệt đang chặn camera. Hãy mở bằng HTTPS.',
    TypeError:'Camera cần HTTPS. Hãy mở đúng địa chỉ HTTPS.'
  };
  return messages[e.name] || 'Không mở được camera. Hãy kiểm tra quyền camera và HTTPS.';
}
function formatDuration(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
}
function updateRecordUI(rec) {
  if (!rec) return;
  recordingActive = Boolean(rec.active);
  btnRecord.classList.toggle('rec-active', recordingActive);
  btnRecord.textContent = recordingActive ? `■ Dừng ghi ${formatDuration(rec.duration_s)}` : '● Ghi hình';
  if (rec.last_filename) {
    recDownload.style.display = 'inline';
    recDownload.textContent = 'Tải ' + rec.last_filename;
    recDownload.download = rec.last_filename;
  } else {
    recDownload.style.display = 'none';
  }
}

function showStatus(s) {
  if (!s) return;
  if ('auto_mode' in s) captureAuto = s.auto_mode;
  if ('calibrated' in s) captureCalibrated = s.calibrated;
  document.getElementById('roiEnabled').disabled = captureAuto;
  if (s.tracking) {
    roiHint = s.tracking.roi;
    roiContext = s.tracking.context_id;
    forceFullCapture = s.tracking.request_full_frame;
    fullRefreshMs = s.tracking.full_refresh_ms;
  }
  if (s.planner) document.getElementById('planner').value = s.planner;
  const markers = (s.markers_found || []).join(', ') || '--';
  const modeText = s.auto_mode ? 'TỰ ĐỘNG' : 'LÁI TAY';
  const stateText = s.telemetry ? vi(s.telemetry.state) : (s.calibrated ? 'Đã hiệu chuẩn' : 'Chờ');
  document.getElementById('statusLine').textContent =
    `${s.fps || 0} FPS · Markers: ${markers} · ${modeText} · ${stateText}`;
  updateRecordUI(s.recording);
  if (s.safety_error) msg.textContent = 'Đã dừng an toàn: ' + vi(s.safety_error);
  if (s.overlay_b64) overlay.src = 'data:image/jpeg;base64,' + s.overlay_b64;
}

async function apiPost(path, body) {
  try {
    const r = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const data = await r.json();
    if (!r.ok || data.ok === false) {
      msg.textContent = 'Lỗi: ' + (data.error_message || 'Không thực hiện được thao tác.');
      return;
    }
    const success = {
      '/api/calibrate':'Đã hiệu chuẩn bốn góc.', '/api/reconstruct':'Đã dựng bản đồ.',
      '/api/mode':'Đã cập nhật chế độ.', '/api/manual':'Đã gửi lệnh.',
      '/api/emergency_stop':'Đã dừng khẩn cấp.', '/api/reset':'Đã đặt lại.',
      '/api/record': (data.recording && data.recording.active) ? 'Đang ghi video...' : 'Đã lưu video.'
    };
    msg.textContent = success[path] || 'Đã thực hiện.';
    showStatus(data);
  } catch { msg.textContent = 'Không kết nối được máy tính.'; }
}

function toggleRecord() { apiPost('/api/record', {action: recordingActive ? 'stop' : 'start'}); }
function emergencyStop() { stopContinuousDrive(false); apiPost('/api/emergency_stop', {}); }

let driveTimer = null, driveBusy = false, activeDriveCmd = null;
function setManualButtons(cmd) {
  const f = document.getElementById('btnForward');
  const b = document.getElementById('btnBackward');
  const l = document.getElementById('btnLeft');
  const r = document.getElementById('btnRight');
  if (f) f.classList.toggle('primary', cmd === 'FORWARD');
  if (b) b.classList.toggle('primary', cmd === 'BACKWARD');
  if (l) l.classList.toggle('primary', cmd === 'LEFT');
  if (r) r.classList.toggle('primary', cmd === 'RIGHT');
}
function stopContinuousDrive(sendStop = true) {
  const wasRunning = driveTimer !== null || activeDriveCmd !== null;
  if (driveTimer !== null) { clearInterval(driveTimer); driveTimer = null; }
  driveBusy = false;
  activeDriveCmd = null;
  setManualButtons(null);
  if (sendStop && wasRunning) apiPost('/api/manual', {cmd:'STOP', speed:0, duration_ms:0});
}
async function sendDriveKeepAlive() {
  if (driveBusy || !activeDriveCmd) return;
  const cmd = activeDriveCmd;
  driveBusy = true;
  const isTurn = (cmd === 'LEFT' || cmd === 'RIGHT');
  const turnInput = document.getElementById('turnSpeed');
  const speed = isTurn ? Math.min(0.65, Math.max(0.15, Number(turnInput ? turnInput.value : 0.40) || 0.40)) : 0.45;
  const duration_ms = isTurn ? 300 : 350;
  try {
    const r = await fetch('/api/manual', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({cmd, speed, duration_ms})});
    const data = await r.json();
    if (!r.ok || data.ok === false) {
      stopContinuousDrive(false);
      msg.textContent = 'Lỗi: ' + (data.error_message || 'Không gửi được lệnh.');
      return;
    }
    showStatus(data);
  } catch {
    stopContinuousDrive(false);
    msg.textContent = 'Mất kết nối; robot tự dừng theo watchdog.';
  } finally { driveBusy = false; }
}
function startHoldDrive(cmd, ev) {
  if (ev && ev.preventDefault) ev.preventDefault();
  if (activeDriveCmd === cmd) return;
  stopContinuousDrive(false);
  activeDriveCmd = cmd;
  setManualButtons(cmd);
  driveTimer = setInterval(sendDriveKeepAlive, (cmd === 'FORWARD' || cmd === 'BACKWARD') ? 160 : 140);
  sendDriveKeepAlive();
}
function stopHoldDrive(sendStop = true) {
  if (activeDriveCmd !== null) stopContinuousDrive(sendStop);
}
function manual(cmd) {
  stopContinuousDrive(false);
  if (cmd === 'STOP') { apiPost('/api/manual', {cmd:'STOP', speed:0, duration_ms:0}); return; }
  startHoldDrive(cmd);
}
document.addEventListener('visibilitychange', () => { if (document.hidden) stopContinuousDrive(true); });
window.addEventListener('blur', () => { stopContinuousDrive(true); });
window.addEventListener('beforeunload', () => { stopContinuousDrive(true); });
document.addEventListener('keydown', (e) => {
  if (['INPUT','SELECT','TEXTAREA'].includes((e.target && e.target.tagName) || '')) return;
  if (e.repeat) return;
  const k = e.key.toLowerCase();
  if (k === 'w' || e.key === 'ArrowUp') { e.preventDefault(); startHoldDrive('FORWARD'); }
  else if (k === 's' || e.key === 'ArrowDown') { e.preventDefault(); startHoldDrive('BACKWARD'); }
  else if (k === 'a' || e.key === 'ArrowLeft') { e.preventDefault(); startHoldDrive('LEFT'); }
  else if (k === 'd' || e.key === 'ArrowRight') { e.preventDefault(); startHoldDrive('RIGHT'); }
  else if (e.key === ' ') { e.preventDefault(); manual('STOP'); }
});
document.addEventListener('keyup', (e) => {
  const k = e.key.toLowerCase();
  if ((k === 'w' || e.key === 'ArrowUp') && activeDriveCmd === 'FORWARD') { e.preventDefault(); stopHoldDrive(true); }
  else if ((k === 's' || e.key === 'ArrowDown') && activeDriveCmd === 'BACKWARD') { e.preventDefault(); stopHoldDrive(true); }
  else if ((k === 'a' || e.key === 'ArrowLeft') && activeDriveCmd === 'LEFT') { e.preventDefault(); stopHoldDrive(true); }
  else if ((k === 'd' || e.key === 'ArrowRight') && activeDriveCmd === 'RIGHT') { e.preventDefault(); stopHoldDrive(true); }
});

function cameraProfile() {
  const profiles = {low:{width:640,height:480,jpeg:0.70},hd:{width:1280,height:960,jpeg:0.80},
    '720':{width:1280,height:720,jpeg:0.78},'1080':{width:1920,height:1080,jpeg:0.82}};
  return profiles[document.getElementById('cameraQuality').value] || profiles['720'];
}
async function startPhoneCam() {
  try {
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    forceFullCapture = true; roiHint = null; lastFullCapture = 0; lastPhoneOverlayAt = 0;
    const profile = cameraProfile();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: profile.width },
        height: { ideal: profile.height } },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    msg.textContent = `Camera ${video.videoWidth}×${video.videoHeight} đã bật.`;
    if (timer) { clearTimeout(timer); timer = null; }
    camRunning = true;
    sendFrame();
  } catch (e) {
    camRunning = false;
    msg.textContent = cameraError(e);
  }
}
function stopPhoneCam() {
  camRunning = false;
  emergencyStop();
  if (timer) { clearTimeout(timer); timer = null; }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  msg.textContent = 'Đã tắt camera.';
}
async function sendFrame() {
  if (!camRunning || busy || !video.videoWidth) {
    if (camRunning && !busy) timer = setTimeout(sendFrame, 50);
    return;
  }
  busy = true;
  try {
    const captureStarted = performance.now();
    const fw = video.videoWidth, fh = video.videoHeight;
    const useROI = document.getElementById('roiEnabled').checked && captureAuto && captureCalibrated
      && !forceFullCapture && roiHint && (fullRefreshMs === 0 || captureStarted-lastFullCapture < fullRefreshMs)
      && roiHint.full_width === fw && roiHint.full_height === fh;
    const area = useROI ? roiHint : {x:0,y:0,width:fw,height:fh};
    canvas.width = area.width;
    canvas.height = area.height;
    canvas.getContext('2d').drawImage(video,area.x,area.y,area.width,area.height,0,0,area.width,area.height);
    const blob = await new Promise(res => canvas.toBlob(res, 'image/jpeg', cameraProfile().jpeg));
    const metadata = {full_width:fw,full_height:fh,x:area.x,y:area.y,context_id:roiContext,
      frame_id:frameSequence++,acquisition_age_ms:performance.now()-captureStarted};
    if (!useROI) lastFullCapture = captureStarted;
    const wantOverlay = !useROI && (captureStarted - lastPhoneOverlayAt >= 400);
    if (wantOverlay) lastPhoneOverlayAt = captureStarted;
    const r = await fetch('/api/frame'+(wantOverlay ? '?overlay=1' : ''), {method:'POST',
      headers:{'Content-Type':'image/jpeg','X-Frame-Metadata':JSON.stringify(metadata)},
      body:blob,signal:AbortSignal.timeout(4000)});
    const data = await r.json();
    if (r.ok) showStatus(data);
    else {forceFullCapture=true;roiHint=null;msg.textContent = 'Lỗi ảnh: ' + (data.error_message || 'Hãy bật lại camera.');}
  } catch {forceFullCapture=true;roiHint=null;msg.textContent = 'Mất kết nối camera.';}
  finally {
    busy = false;
    if (camRunning) timer = setTimeout(sendFrame, 15);
  }
}
fetch('/api/state', {cache:'no-store'}).then(r => r.ok ? r.json() : null).then(showStatus).catch(() => {});
window.addEventListener('pagehide', () => navigator.sendBeacon('/api/emergency_stop', '{}'));
</script>
</body>
</html>
""".replace("__HIL_VI_MESSAGES__", json.dumps(DISPLAY_MESSAGES, ensure_ascii=False))


class PhoneHilServer:
    """Threaded HTTP/HTTPS server exposing the Phone Camera HIL interface and JSON API."""

    def __init__(
        self,
        session: HilSession,
        *,
        host: str = "0.0.0.0",
        port: int = 8443,
        cert_pair: tuple[Path, Path] | None = None,
    ) -> None:
        self.session = session
        self.use_https = cert_pair is not None
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self._server.daemon_threads = True
        if cert_pair is not None:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(cert_pair[0]), keyfile=str(cert_pair[1]))
            self._server.socket = ctx.wrap_socket(self._server.socket, server_side=True)
        self.host, self.port = self._server.server_address[:2]
        self._thread: threading.Thread | None = None
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None

    def url(self, *, host_override: str | None = None) -> str:
        scheme = "https" if self.use_https else "http"
        display_host = host_override or ("127.0.0.1" if self.host == "0.0.0.0" else self.host)
        return f"{scheme}://{display_host}:{self.port}"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        session = self.session

        class HilHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 10.0

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("PhoneHIL HTTP: " + format, *args)

            def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                if payload.get("error"):
                    payload = {**payload, "error_message": display_message(str(payload["error"]))}
                self._send_bytes(code, json.dumps(payload).encode("utf-8"), "application/json")

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length > 0 else b""

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/":
                    self._send_bytes(200, PHONE_HIL_HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif path == "/monitor":
                    self._send_bytes(200, PHONE_MONITOR_HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._send_json(200, session.status())
                elif path == "/api/export_log":
                    self._send_json(200, session.export_telemetry())
                elif path == "/api/calibration":
                    cal = session.calibration
                    self._send_json(200 if cal else 404, cal.to_dict() if cal else {"error": "not_calibrated"})
                elif path == "/api/overlay.jpg":
                    jpg = session.latest_overlay_jpeg()
                    if jpg is None:
                        self._send_json(404, {"error": "no_frame"})
                    else:
                        self._send_bytes(200, jpg, "image/jpeg")
                elif path == "/api/recording/latest":
                    rec_path = session.latest_recording_path()
                    if rec_path is None:
                        self._send_json(404, {"error": "no_recording"})
                    else:
                        content_type = "video/mp4" if rec_path.suffix.lower() == ".mp4" else "video/x-msvideo"
                        data = rec_path.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Content-Disposition", f'attachment; filename="{rec_path.name}"')
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(data)
                else:
                    self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                path, _, query = self.path.partition("?")
                received_t = time.monotonic()
                try:
                    if path == "/api/emergency_stop":
                        stopped = session.emergency_stop()
                        discard_stop_body(self)
                        self.close_connection = True
                        self._send_json(200, stopped)
                        return
                    raw = self._read_body()
                    if path == "/api/frame":
                        arr = np.frombuffer(raw, dtype=np.uint8)
                        decode_started = time.perf_counter()
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        decode_elapsed_ms = (time.perf_counter()-decode_started)*1000.0
                        if frame is None:
                            session.emergency_stop()
                            raise ValueError("Invalid JPEG frame")
                        packet = FrameMetadata.from_header(self.headers.get("X-Frame-Metadata"), frame)
                        res = session.process_frame_bgr(
                            frame, include_overlay_b64=("overlay=1" in query),
                            frame_age_s=time.monotonic() - received_t,
                            capture_source=self.headers.get("X-Capture-Source", "phone_browser"),
                            frame_metadata=packet, payload_bytes=len(raw),
                            decode_ms=decode_elapsed_ms,
                        )
                        self._send_json(200, res)
                        return

                    body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                    if not isinstance(body, dict):
                        raise TypeError("Request body must be a JSON object")
                    if path == "/api/calibrate":
                        self._send_json(200, session.calibrate_latest(**body))
                    elif path == "/api/reconstruct":
                        self._send_json(
                            200,
                            session.reconstruct_maze_from_latest(
                                adaptive=bool(body.get("adaptive", True))
                            ),
                        )
                    elif path == "/api/mode":
                        self._send_json(
                            200,
                            session.set_mode(auto=body.get("auto"), planner=body.get("planner")),
                        )
                    elif path == "/api/run_metadata":
                        self._send_json(200, session.set_run_metadata(body))
                    elif path == "/api/manual":
                        self._send_json(
                            200,
                            session.send_manual(
                                str(body.get("cmd", "STOP")),
                                speed_ratio=float(body.get("speed", 0.45)),
                                duration_ms=float(body.get("duration_ms", 220.0)),
                            ),
                        )
                    elif path == "/api/emergency_stop":
                        self._send_json(200, session.emergency_stop())
                    elif path == "/api/reset":
                        self._send_json(
                            200,
                            session.reset_run(reset_arena=bool(body.get("reset_arena", True))),
                        )
                    elif path == "/api/disturb":
                        self._send_json(
                            200,
                            session.trigger_disturb(dtheta_rad=float(body.get("dtheta_rad", 0.55))),
                        )
                    elif path == "/api/ip_camera":
                        self._send_json(
                            200, session.start_ip_camera(str(body.get("source", "")).strip())
                        )
                    elif path == "/api/record":
                        if "recording" in body:
                            val = body["recording"]
                            if type(val) is not bool:
                                raise ValueError("recording must be a JSON boolean")
                            res = session.start_recording() if val else session.stop_recording()
                        else:
                            action = str(body.get("action", "toggle")).lower()
                            if action == "start":
                                res = session.start_recording()
                            elif action == "stop":
                                res = session.stop_recording()
                            elif action == "toggle":
                                res = session.toggle_recording()
                            else:
                                raise ValueError(f"Unsupported record action: {action}")
                        self._send_json(200, res)
                    else:
                        self._send_json(404, {"error": "not_found"})
                except FullFrameRequired as exc:
                    session.request_full_frame()
                    self._send_json(409, {"error": str(exc), "request_full_frame": True})
                except (ValueError, TypeError, cv2.error) as exc:
                    if path == "/api/frame":
                        session.emergency_stop()
                    self._send_json(400, {"error": str(exc), "request_full_frame": path == "/api/frame"})
                except OSError as exc:
                    session.emergency_stop()
                    self._send_json(503, {"error": str(exc)})

        return HilHandler

    def start(self) -> Self:
        if self._thread is not None:
            return self
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name="phone-hil-server",
        )
        self._thread.start()
        self._watchdog_stop.clear()

        def watchdog() -> None:
            while not self._watchdog_stop.wait(0.1):
                self.session.check_camera_watchdog()

        self._watchdog_thread = threading.Thread(target=watchdog, daemon=True,
                                                  name="hil-camera-watchdog")
        self._watchdog_thread.start()
        return self

    def close(self) -> None:
        self._watchdog_stop.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=2)
        self.session.emergency_stop()
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.session.close()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *_args: object) -> None:
        self.close()
