"""Virtual Robot Arena (PA3 Camera/Screen-in-the-Loop HIL).

Displays a camera-friendly maze + 4 corner ArUco markers (IDs 0-3) + continuous
kinematic robot with ArUco marker (ID 7) on the PC screen while exposing an
ESP32-compatible HTTP JSON command server (`/cmd`, `/stop`, `/disturb`, `/reset`,
`/state`, `/health`).
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

import cv2
import numpy as np

from maze_robot.core.maze import MazeMap
from maze_robot.integration.http_safety import discard_stop_body
from maze_robot.sim.kinematics import KinematicConfig, KinematicRobotSim, RobotState2D
from maze_robot.vision.calibration import (
    DEFAULT_CORNER_IDS,
    DEFAULT_ROBOT_MARKER_ID,
    CalibrationConfig,
    render_calibrated_scene,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArenaDisplayConfig:
    """Visual parameters tuned for filming the PC screen with a phone camera."""

    cell_pixels: int = 96
    border_pixels: int = 160
    corner_marker_px: int = 72
    robot_marker_px: int = 52
    board_margin_m: float | None = None
    corner_marker_ids: tuple[int, int, int, int] = DEFAULT_CORNER_IDS
    robot_marker_id: int = DEFAULT_ROBOT_MARKER_ID
    anti_glare_scale: float = 0.90  # softens bright white to reduce phone glare/moiré
    hud_height_px: int = 44


class VirtualArenaEngine:
    """Thread-safe kinematic arena state + anti-glare ArUco frame renderer."""

    def __init__(
        self,
        maze: MazeMap,
        *,
        kinematic_config: KinematicConfig | None = None,
        display_config: ArenaDisplayConfig | None = None,
    ) -> None:
        self.maze = maze
        self.kinematic_config = kinematic_config or KinematicConfig()
        self.display_config = display_config or ArenaDisplayConfig()
        self._sim = KinematicRobotSim(maze, self.kinematic_config)
        self._lock = threading.Lock()
        self._last_seq = 0
        self._board_margin_m = (
            0.75 * self.kinematic_config.cell_size_m
            if self.display_config.board_margin_m is None
            else float(self.display_config.board_margin_m)
        )

    @property
    def board_margin_m(self) -> float:
        return self._board_margin_m

    def apply_command_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Command payload must be a JSON object")  # noqa: TRY004
        cmd = str(payload.get("cmd", "STOP")).upper()
        speed = float(payload.get("speed", 0.45))
        duration_ms = float(payload.get("duration_ms", 250.0))
        if not math.isfinite(duration_ms) or not 0 <= duration_ms <= 5000:
            raise ValueError("duration_ms must be in [0, 5000]")
        seq = int(payload.get("seq", 0))
        with self._lock:
            self._last_seq = seq
            self._sim.set_command(cmd, speed_ratio=speed, duration_s=duration_ms / 1000.0)
            return self._state_dict_unlocked()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._sim.stop()
            return self._state_dict_unlocked()

    def reset(self, *, heading_rad: float = 0.0) -> dict[str, Any]:
        with self._lock:
            self._sim.reset(heading_rad=heading_rad)
            return self._state_dict_unlocked()

    def disturb(
        self,
        *,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dtheta_rad: float = 0.45,
    ) -> dict[str, Any]:
        with self._lock:
            self._sim.nudge(dx_m=dx_m, dy_m=dy_m, dtheta_rad=dtheta_rad)
            return self._state_dict_unlocked()

    def step(self, dt_s: float) -> RobotState2D:
        with self._lock:
            return self._sim.step(dt_s)

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return self._state_dict_unlocked()

    def _state_dict_unlocked(self) -> dict[str, Any]:
        st = self._sim.state()
        cell = self._sim.current_cell()
        return {
            "x_m": round(st.x_m, 5),
            "y_m": round(st.y_m, 5),
            "theta_rad": round(st.theta_rad, 5),
            "theta_deg": round(math.degrees(st.theta_rad), 2),
            "current_cell": list(cell) if cell is not None else None,
            "at_goal": cell == self.maze.goal,
            "active_command": st.active_command,
            "remaining_pulse_s": round(st.remaining_pulse_s, 4),
            "wall_collisions": st.wall_collisions,
            "total_commands": st.total_commands,
            "last_seq": self._last_seq,
            "elapsed_s": round(st.elapsed_s, 3),
            "rows": self.maze.rows,
            "cols": self.maze.cols,
            "cell_size_m": self.kinematic_config.cell_size_m,
            "board_margin_m": self._board_margin_m,
            "robot_marker_px": self.display_config.robot_marker_px,
            "cell_pixels": self.display_config.cell_pixels,
            "start": list(self.maze.start),
            "goal": list(self.maze.goal),
        }

    def render_frame(
        self,
        *,
        show_hud: bool = False,
        show_goal_marker: bool = True,
    ) -> tuple[np.ndarray, CalibrationConfig]:
        """Render the current arena BGR frame and its ground-truth calibration."""
        with self._lock:
            st = self._sim.state()
            cell = self._sim.current_cell()
        cfg = self.display_config
        frame, cal = render_calibrated_scene(
            self.maze,
            cell_size_m=self.kinematic_config.cell_size_m,
            cell_pixels=cfg.cell_pixels,
            border_pixels=cfg.border_pixels,
            board_margin_m=self._board_margin_m,
            corner_marker_ids=cfg.corner_marker_ids,
            robot_marker_id=cfg.robot_marker_id,
            robot_world_pose=(st.x_m, st.y_m, st.theta_rad),
            robot_marker_px=cfg.robot_marker_px,
            corner_marker_px=cfg.corner_marker_px,
            show_start_goal_hints=show_goal_marker,
        )

        if 0.5 <= cfg.anti_glare_scale < 1.0:
            frame = np.clip(frame.astype(np.float32) * cfg.anti_glare_scale, 0, 255).astype(
                np.uint8
            )

        if show_hud and cfg.hud_height_px > 0:
            hud = np.full((cfg.hud_height_px, frame.shape[1], 3), 36, dtype=np.uint8)
            status = (
                f"CMD:{st.active_command:<7} "
                f"POSE:({st.x_m:.2f}m,{st.y_m:.2f}m,{math.degrees(st.theta_rad):+5.1f}deg) "
                f"CELL:{cell} COLL:{st.wall_collisions} | [SPACE]Stop [D]Disturb [R]Reset [Q]Quit"
            )
            cv2.putText(
                hud,
                status,
                (14, cfg.hud_height_px - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            frame = np.vstack([frame, hud])
        return frame, cal


class VirtualArenaHttpServer:
    """ESP32-compatible HTTP JSON command server backed by VirtualArenaEngine."""

    def __init__(
        self,
        engine: VirtualArenaEngine,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        self.engine = engine
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self.host, self.port = self._server.server_address[:2]
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        connect_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{connect_host}:{self.port}"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        engine = self.engine

        class ArenaRequestHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("VirtualArena HTTP: " + format, *args)

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                raw = self.rfile.read(length).decode("utf-8")
                return json.loads(raw) if raw.strip() else {}

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"ok": True, "mode": "virtual_arena"})
                elif self.path == "/state":
                    self._send_json(200, engine.state_dict())
                else:
                    self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                try:
                    if self.path == "/stop":
                        stopped = engine.stop()
                        discard_stop_body(self)
                        self._send_json(200, stopped)
                        return
                    body = self._read_json()
                    if self.path == "/cmd":
                        self._send_json(200, engine.apply_command_payload(body))
                    elif self.path == "/stop":
                        self._send_json(200, engine.stop())
                    elif self.path == "/reset":
                        heading = float(body.get("heading_rad", 0.0))
                        self._send_json(200, engine.reset(heading_rad=heading))
                    elif self.path == "/disturb":
                        self._send_json(
                            200,
                            engine.disturb(
                                dx_m=float(body.get("dx_m", 0.0)),
                                dy_m=float(body.get("dy_m", 0.0)),
                                dtheta_rad=float(body.get("dtheta_rad", 0.45)),
                            ),
                        )
                    else:
                        self._send_json(404, {"error": "not_found"})
                except (ValueError, TypeError, AttributeError) as exc:
                    engine.stop()
                    self._send_json(400, {"error": str(exc)})

        return ArenaRequestHandler

    def start(self) -> VirtualArenaHttpServer:
        if self._thread is not None:
            return self
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name="virtual-arena-http",
        )
        self._thread.start()
        return self

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *_args: object) -> None:
        self.close()


def _fit_arena_window_size(frame_size: tuple[int, int],
                           desktop_size: tuple[int, int]) -> tuple[int, int]:
    """Fit the initial window, leaving space for its title bar and desktop taskbar."""
    width, height = frame_size
    available_width = max(1, desktop_size[0] - 40)
    available_height = max(1, desktop_size[1] - 100)
    scale = min(1.0, available_width / width, available_height / height)
    return max(1, int(width * scale)), max(1, int(height * scale))


def run_virtual_arena_window(
    maze: MazeMap,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    kinematic_config: KinematicConfig | None = None,
    display_config: ArenaDisplayConfig | None = None,
    fps: int = 30,
) -> None:
    """Launch the interactive PC-screen Virtual Robot Arena using Pygame + background HTTP."""
    import pygame

    engine = VirtualArenaEngine(
        maze,
        kinematic_config=kinematic_config,
        display_config=display_config,
    )
    with VirtualArenaHttpServer(engine, host=host, port=port) as server:
        logger.info("Virtual Robot Arena listening on %s", server.base_url)
        pygame.init()
        try:
            show_hud = True
            sample, _ = engine.render_frame(show_hud=show_hud)
            h, w = sample.shape[:2]
            desktop_size = pygame.display.get_desktop_sizes()[0]
            window_size = _fit_arena_window_size((w, h), desktop_size)
            screen = pygame.display.set_mode(window_size, pygame.RESIZABLE)
            pygame.display.set_caption(f"Virtual Robot Arena (ArUco HIL) — {server.base_url}")
            clock = pygame.time.Clock()
            last_t = time.monotonic()
            running = True
            while running:
                now = time.monotonic()
                dt = min(0.1, max(0.0, now - last_t))
                last_t = now
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_q, pygame.K_ESCAPE):
                            running = False
                        elif event.key == pygame.K_SPACE:
                            engine.stop()
                        elif event.key == pygame.K_r:
                            engine.reset()
                        elif event.key == pygame.K_d:
                            engine.disturb(dx_m=0.0, dy_m=0.0, dtheta_rad=0.55)
                        elif event.key == pygame.K_h:
                            show_hud = not show_hud
                engine.step(dt)
                frame_bgr, _ = engine.render_frame(show_hud=show_hud)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                surf = pygame.surfarray.make_surface(np.transpose(frame_rgb, (1, 0, 2)))
                win_size = screen.get_size()
                if surf.get_size() != win_size:
                    surf = pygame.transform.smoothscale(surf, win_size)
                screen.blit(surf, (0, 0))
                pygame.display.flip()
                clock.tick(fps)
        finally:
            pygame.quit()
