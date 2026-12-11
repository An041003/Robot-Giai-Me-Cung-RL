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


class HilSession:
    """Thread-safe controller bridging phone/IP camera frames with M04-M09 Python core."""

    def __init__(
        self,
        maze: MazeMap,
        hardware_config: HardwareConfig,
        *,
        cell_size_m: float = 0.25,
        board_margin_m: float | None = None,
        planner: str = "qlearning",
        q_values: dict[tuple[tuple[int, int], int], float] | None = None,
        closed_loop_config: ClosedLoopConfig | None = None,
        roi_config: RoiTrackingConfig | None = None,
    ) -> None:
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
            trained = train_q_learning(self.maze, episodes=1500, seed=42, max_steps=150)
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
            if self.planner == "qlearning":
                trained = train_q_learning(self.maze, episodes=1500, seed=42, max_steps=150)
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
                    trained = train_q_learning(self.maze, episodes=1500, seed=42, max_steps=150)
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
            # Preview has a separate cadence; control still runs on every fresh ROI.
            if (not is_roi or include_overlay_b64 or
                    now - self._last_overlay_t >= self.roi_config.preview_period_s):
                ok, encoded = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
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
        }

    def close(self) -> None:
        self.stop_ip_camera()
        self.emergency_stop()


PHONE_HIL_HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Maze Robot HIL — Phone Controller</title>
<style>
  :root { --bg:#0f1419; --panel:#171f27; --border:#2a3542; --text:#e8eef5; --muted:#93a4b8;
          --accent:#22c55e; --warn:#f59e0b; --danger:#ef4444; --blue:#38bdf8; }
  * { box-sizing:border-box; font-family:system-ui,-apple-system,sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); padding:10px; max-width:560px; margin-inline:auto; }
  .estop { width:100%; padding:14px; font-size:18px; font-weight:700; border:none; border-radius:8px;
           background:var(--danger); color:#fff; margin-bottom:10px; cursor:pointer; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px; margin-bottom:10px; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  button, select, input { background:#222d38; color:var(--text); border:1px solid var(--border);
                          border-radius:6px; padding:9px 12px; font-size:14px; }
  button { cursor:pointer; font-weight:600; }
  button.primary { background:var(--accent); color:#07140b; border-color:var(--accent); }
  button.warn { background:var(--warn); color:#1a1000; border-color:var(--warn); }
  .preview { width:100%; border-radius:6px; background:#000; display:block; max-height:320px; object-fit:contain; }
  .grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-top:8px; }
  .stats { display:grid; grid-template-columns:repeat(2,1fr); gap:6px; font-size:13px; color:var(--muted); }
  .stats b { color:var(--text); }
  .msg { font-size:13px; color:var(--blue); min-height:18px; margin-top:6px; }
  video { display:none; }
</style>
</head>
<body>
  <button class="estop" onclick="emergencyStop()">DỪNG KHẨN CẤP</button>

  <div class="card">
    <div class="row">
      <label>Điều kiện <select id="condition">
        <option>clean</option><option>slip_drift</option><option>slip_drift_push</option><option>occlusion_push</option>
      </select></label>
      <label>Seed lượt <input id="noiseSeed" type="number" value="7" style="width:90px" /></label>
      <label>Protocol ID <input id="protocolId" aria-label="Protocol ID từ manifest" /></label>
      <button onclick="saveProtocol()">Lưu protocol trước lượt chạy</button>
      <a href="/api/export_log" download="hil-run.json" style="color:var(--blue)">Tải log JSON</a>
      <a href="/api/calibration" download="calibration.json" style="color:var(--blue)">Tải calibration</a>
    </div>
  </div>
  <div class="card">
    <img id="overlay" class="preview" alt="Camera overlay" />
    <p class="msg">Khi dùng ROI, ảnh tại đây làm mới ở frame toàn khung. Mở /monitor trên PC để xem vùng tracking cập nhật.</p>
    <video id="video" playsinline autoplay muted></video>
    <canvas id="canvas" style="display:none"></canvas>
    <div class="row" style="margin-top:8px">
      <button class="primary" onclick="startPhoneCam()">Bật Camera Điện Thoại</button>
      <button onclick="stopPhoneCam()">Tắt Cam</button>
      <select id="cameraQuality" aria-label="Chất lượng camera" onchange="stopPhoneCam()">
        <option value="1080">Full HD (1920×1080)</option>
        <option value="720">HD (1280×720)</option>
        <option value="hd">Rõ marker (HD)</option>
        <option value="low">Tiết kiệm Wi-Fi</option>
      </select>
      <label><input id="roiEnabled" type="checkbox" checked> ROI tự động khi AUTO</label>
      <button onclick="apiPost('/api/calibrate',{})">Hiệu chuẩn 4 góc</button>
      <button onclick="apiPost('/api/reconstruct',{})">Dựng bản đồ</button>
    </div>
    <div id="msg" class="msg">Sẵn sàng — soi camera vào màn hình Virtual Robot Arena.</div>
  </div>

  <div class="card">
    <div class="row">
      <select id="planner" onchange="apiPost('/api/mode',{planner:this.value})">
        <option value="qlearning">Q-Learning (RL)</option>
        <option value="bfs">BFS (Baseline)</option>
        <option value="astar">A* (Baseline)</option>
      </select>
      <button class="primary" onclick="apiPost('/api/mode',{auto:true})">Chạy Tự Động</button>
      <button onclick="apiPost('/api/mode',{auto:false})">Tạm Dừng</button>
      <button class="warn" onclick="apiPost('/api/disturb',{dtheta_rad:0.55})">Đẩy Lệch</button>
      <button onclick="apiPost('/api/reset',{reset_arena:true})">Reset</button>
    </div>
    <div class="grid3">
      <div></div>
      <button onclick="manual('FORWARD')">TIẾN</button>
      <div></div>
      <button onclick="manual('LEFT')">TRÁI</button>
      <button onclick="manual('STOP')">DỪNG</button>
      <button onclick="manual('RIGHT')">PHẢI</button>
    </div>
  </div>

  <div class="card">
    <div class="stats">
      <div>Trạng thái: <b id="st_state">Đang chờ</b></div>
      <div>Lệnh: <b id="st_cmd">Dừng</b></div>
      <div>Pose: <b id="st_pose">--</b></div>
      <div>Ô / Đích: <b id="st_cell">--</b></div>
      <div>Markers: <b id="st_markers">--</b></div>
      <div>FPS / Trễ: <b id="st_fps">--</b></div>
      <div>Phục hồi: <b id="st_rec">0</b></div>
      <div>Chế độ: <b id="st_mode">--</b></div>
      <div>Ảnh gửi: <b id="st_capture">Toàn khung</b></div>
    </div>
  </div>

  <div class="card">
    <div class="row">
      <input id="ipcam" style="flex:1" placeholder="Dự phòng: http://IP:8080/video hoặc 0 (Webcam)" />
      <button onclick="connectIpCam()">Kết nối Cam</button>
    </div>
  </div>

<script>
let stream = null, timer = null, busy = false, pollTimer = null;
let roiHint = null, roiContext = '', captureAuto = false, captureCalibrated = false;
let forceFullCapture = true, lastFullCapture = 0, fullRefreshMs = 2000, frameSequence = 0;
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const overlay = document.getElementById('overlay');
const msg = document.getElementById('msg');
const labels = __HIL_VI_MESSAGES__;
function vi(code) {
  if ((code || '').startsWith('preview:')) return 'Xem trước: ' + vi(code.slice(8));
  return labels[code] || 'Chưa có mô tả';
}
function cameraError(e) {
  const messages = {
    NotAllowedError:'Chưa được cấp quyền camera. Hãy cho phép camera của trang này trong Chrome.',
    NotFoundError:'Không tìm thấy camera trên thiết bị.',
    NotReadableError:'Không mở được camera. Hãy đóng ứng dụng khác đang dùng camera rồi thử lại.',
    OverconstrainedError:'Camera không hỗ trợ cấu hình yêu cầu. Hãy thử bật lại camera.',
    SecurityError:'Trình duyệt đang chặn camera. Hãy mở đúng địa chỉ HTTPS của máy tính.',
    TypeError:'Camera cần HTTPS. Hãy mở đúng địa chỉ HTTPS của máy tính.'
  };
  return messages[e.name] || 'Không mở được camera. Hãy kiểm tra quyền camera và kết nối HTTPS.';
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
    const p = s.tracking.last_transport || {};
    const area = p.crop_xywh;
    document.getElementById('st_capture').textContent = (p.kind === 'roi'
      ? `ROI ${area[2]}×${area[3]}; nền toàn khung ${s.tracking.full_background_age_s}s`
      : 'Toàn khung') + (p.payload_bytes != null ? ` · ${(p.payload_bytes/1024).toFixed(1)} KB` : '');
  }
  if (s.planner) document.getElementById('planner').value = s.planner;
  document.getElementById('st_markers').textContent = (s.markers_found || []).join(', ') || 'Không thấy';
  document.getElementById('st_mode').textContent = (s.auto_mode ? 'TỰ ĐỘNG ' : 'LÁI TAY ') + '(' + vi(s.hardware_mode) + ')';
  const t = s.telemetry;
  if (t) {
    document.getElementById('st_state').textContent = vi(t.state);
    document.getElementById('st_cmd').textContent = vi(t.command) + ' (' + vi(t.reason) + ')';
    document.getElementById('st_pose').textContent = t.x_m !== null ? `${t.x_m.toFixed(2)}m, ${t.y_m.toFixed(2)}m, ${(t.theta_rad*180/Math.PI).toFixed(0)}°` : 'Mất marker';
    document.getElementById('st_cell').textContent = `${t.current_cell || '-'} → ${t.target_cell || '-'}`;
    document.getElementById('st_fps').textContent = `${s.fps} fps / ${t.latency_ms} ms`;
    document.getElementById('st_rec').textContent = t.recoveries;
  } else {
    document.getElementById('st_state').textContent = 'Đang chờ';
    document.getElementById('st_cmd').textContent = 'Dừng';
    document.getElementById('st_fps').textContent = `${s.fps} fps`;
  }
  if (s.safety_error) msg.textContent = 'Đã dừng an toàn: ' + vi(s.safety_error);
  if (s.overlay_b64) overlay.src = 'data:image/jpeg;base64,' + s.overlay_b64;
}

async function apiPost(path, body) {
  try {
    const r = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const data = await r.json();
    if (!r.ok || data.ok === false) {
      msg.textContent = 'Lỗi: ' + (data.error_message || 'Không thực hiện được thao tác; hãy kiểm tra camera và kết nối.');
      return;
    }
    const success = {
      '/api/calibrate':'Đã hiệu chuẩn bốn góc.', '/api/reconstruct':'Đã dựng bản đồ.',
      '/api/mode':'Đã cập nhật chế độ điều khiển.', '/api/manual':'Đã gửi lệnh lái tay.',
      '/api/emergency_stop':'Đã dừng khẩn cấp.', '/api/reset':'Đã đặt lại lượt chạy.',
      '/api/run_metadata':'Đã lưu điều kiện thực nghiệm.', '/api/disturb':'Đã đẩy lệch robot ảo.',
      '/api/ip_camera':'Đã kết nối nguồn camera.'
    };
    msg.textContent = success[path] || 'Đã thực hiện thao tác.';
    showStatus(data);
  } catch { msg.textContent = 'Không kết nối được máy tính. Hãy kiểm tra Wi-Fi và tải lại trang.'; }
}

function emergencyStop() { apiPost('/api/emergency_stop', {}); }
function saveProtocol() {
  apiPost('/api/run_metadata', {condition:document.getElementById('condition').value,
    noise_seed:Number(document.getElementById('noiseSeed').value),
    protocol_id:document.getElementById('protocolId').value.trim()});
}
function manual(cmd) { apiPost('/api/manual', {cmd, speed:0.45, duration_ms:220}); }
function connectIpCam() {
  const src = document.getElementById('ipcam').value.trim();
  if (!src) { msg.textContent = 'Hãy nhập địa chỉ nguồn camera trước.'; return; }
  apiPost('/api/ip_camera', {source: src});
  if (!pollTimer) pollTimer = setInterval(pollOverlay, 200);
}
async function pollOverlay() {
  try {
    const r = await fetch('/api/state');
    if (r.ok) showStatus(await r.json());
    overlay.src = '/api/overlay.jpg?t=' + Date.now();
  } catch {}
}

function cameraProfile() {
  const profiles = {low:{width:640,height:480,jpeg:0.72},hd:{width:1280,height:960,jpeg:0.88},
    '720':{width:1280,height:720,jpeg:0.88},'1080':{width:1920,height:1080,jpeg:0.88}};
  return profiles[document.getElementById('cameraQuality').value] || profiles['1080'];
}
async function startPhoneCam() {
  try {
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    forceFullCapture = true; roiHint = null; lastFullCapture = 0;
    const profile = cameraProfile();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: profile.width },
        height: { ideal: profile.height } },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    msg.textContent = `Camera ${video.videoWidth}×${video.videoHeight} đã bật. Giữ máy cố định; Reset và hiệu chuẩn lại nếu vừa đổi chất lượng.`;
    if (timer) clearInterval(timer);
    timer = setInterval(sendFrame, 160);
  } catch (e) {
    msg.textContent = cameraError(e);
  }
}

function stopPhoneCam() {
  emergencyStop();
  if (timer) { clearInterval(timer); timer = null; }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  msg.textContent = 'Đã tắt camera điện thoại.';
}

async function sendFrame() {
  if (busy || !video.videoWidth) return;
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
    // Native pixels: this crops but never stretches/resizes the robot marker.
    canvas.getContext('2d').drawImage(video,area.x,area.y,area.width,area.height,
      0,0,area.width,area.height);
    const blob = await new Promise(res => canvas.toBlob(res, 'image/jpeg', cameraProfile().jpeg));
    const metadata = {full_width:fw,full_height:fh,x:area.x,y:area.y,context_id:roiContext,
      frame_id:frameSequence++,acquisition_age_ms:performance.now()-captureStarted};
    if (!useROI) lastFullCapture = captureStarted;
    // Avoid downloading a full preview for every ROI. The PC monitor is separate.
    const r = await fetch('/api/frame'+(useROI ? '' : '?overlay=1'), {method:'POST',
      headers:{'Content-Type':'image/jpeg','X-Frame-Metadata':JSON.stringify(metadata)},
      body:blob,signal:AbortSignal.timeout(4000)});
    const data = await r.json();
    if (r.ok) showStatus(data);
    else {forceFullCapture=true;roiHint=null;msg.textContent = 'Lỗi ảnh camera: ' + (data.error_message || 'Hãy bật lại camera và kiểm tra kết nối.');}
  } catch {forceFullCapture=true;roiHint=null;msg.textContent = 'Mất kết nối camera. Hãy kiểm tra Wi-Fi và tải lại trang.';}
  finally { busy = false; }
}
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
                else:
                    self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                path, _, query = self.path.partition("?")
                received_t = time.monotonic()
                try:
                    if path == "/api/emergency_stop":
                        stopped = session.emergency_stop()
                        discard_stop_body(self)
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
