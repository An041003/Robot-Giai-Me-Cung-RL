import json
import math
import tempfile
import unittest
import urllib.request
from pathlib import Path

try:
    import cv2

    from maze_robot.integration.virtual_arena import VirtualArenaEngine, VirtualArenaHttpServer
    from maze_robot.vision.calibration import (
        calibrate_from_corner_markers,
        locate_robot_world_pose,
    )
except ImportError:
    cv2 = None

from maze_robot.control.proportional import Command
from maze_robot.core.maze import MazeMap
from maze_robot.hardware.transports import (
    HardwareConfig,
    HttpWifiTransport,
    SerialTransport,
    ShadowTransport,
    TimedCommand,
    build_transport,
    load_hardware_config,
)
from maze_robot.sim.kinematics import KinematicConfig, KinematicRobotSim


class _FakeSerialPort:
    def __init__(self, **_kwargs) -> None:
        self.written: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> int:
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _FakeSerialModule:
    def __init__(self) -> None:
        self.last_port: _FakeSerialPort | None = None

    def Serial(self, **kwargs) -> _FakeSerialPort:
        self.last_port = _FakeSerialPort(**kwargs)
        return self.last_port


class KinematicsAndTransportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.maze = MazeMap.from_ascii(
            "#####\n"
            "#S..#\n"
            "#.#.#\n"
            "#..G#\n"
            "#####"
        )

    def test_kinematics_forward_turn_collision_and_watchdog(self) -> None:
        cfg = KinematicConfig(
            cell_size_m=0.25,
            robot_radius_m=0.05,
            max_linear_speed_mps=0.5,
            max_angular_speed_rps=2.0,
        )
        sim = KinematicRobotSim(self.maze, cfg)
        start_state = sim.state()

        # Drive forward 0.25 m along +x (free corridor (1,1) -> (1,2)).
        sim.run_pulse("FORWARD", speed_ratio=1.0, duration_s=0.5)
        after_fwd = sim.state()
        self.assertAlmostEqual(after_fwd.x_m - start_state.x_m, 0.25, delta=0.01)
        self.assertEqual(after_fwd.active_command, "STOP")  # watchdog stopped pulse
        self.assertEqual(after_fwd.wall_collisions, 0)

        # Turn left by ~90 deg (+pi/2) -> facing north wall of (1,2) -> collide & stop safely.
        sim.run_pulse("LEFT", speed_ratio=1.0, duration_s=math.pi / 4.0)
        self.assertAlmostEqual(sim.state().theta_rad, math.pi / 2.0, delta=0.05)
        sim.run_pulse("FORWARD", speed_ratio=1.0, duration_s=1.0)
        self.assertGreaterEqual(sim.state().wall_collisions, 1)
        self.assertEqual(sim.state().active_command, "STOP")

    def test_kinematics_disturbance_and_seeded_noise(self) -> None:
        cfg = KinematicConfig(
            cell_size_m=0.25, linear_noise_std=0.1, heading_drift_rad_per_m=0.4, seed=99
        )
        sim_a = KinematicRobotSim(self.maze, cfg)
        sim_b = KinematicRobotSim(self.maze, cfg)
        sim_a.run_pulse("FORWARD", speed_ratio=0.6, duration_s=0.4)
        sim_b.run_pulse("FORWARD", speed_ratio=0.6, duration_s=0.4)
        self.assertEqual(sim_a.state(), sim_b.state())
        self.assertNotAlmostEqual(sim_a.state().theta_rad, 0.0, places=3)

        before = sim_a.state().theta_rad
        sim_a.nudge(dtheta_rad=0.5)
        self.assertNotAlmostEqual(sim_a.state().theta_rad, before, places=2)

    def test_hardware_config_safety_interlocks_and_shadow_transport(self) -> None:
        # Real Wi-Fi and Serial must be refused unless hardware_enabled=True.
        with self.assertRaises(ValueError):
            HardwareConfig(mode="wifi", endpoint_url="http://192.168.1.50", hardware_enabled=False)
        with self.assertRaises(ValueError):
            HardwareConfig(mode="serial", serial_port="COM3", hardware_enabled=False)
        with self.assertRaises(ValueError):
            HardwareConfig(mode="virtual_arena", endpoint_url="http://192.168.1.50")

        shadow = build_transport(HardwareConfig(mode="shadow", max_speed_ratio=0.5, max_pulse_s=0.3))
        self.assertIsInstance(shadow, ShadowTransport)
        shadow.send_timed(TimedCommand(Command.FORWARD, speed_ratio=0.4, duration_s=0.2))
        with self.assertRaises(ValueError):
            shadow.send_timed(TimedCommand(Command.FORWARD, speed_ratio=0.9, duration_s=0.2))
        with self.assertRaises(ValueError):
            shadow.send_timed(TimedCommand(Command.FORWARD, speed_ratio=0.4, duration_s=0.9))
        shadow.stop()
        self.assertEqual(shadow.history[-1], Command.STOP)

        # Default repository configs/hardware.json must load cleanly & keep hardware disabled.
        repo_cfg = load_hardware_config(
            Path(__file__).resolve().parents[1] / "configs" / "hardware.json"
        )
        self.assertFalse(repo_cfg.hardware_enabled)
        self.assertEqual(repo_cfg.mode, "virtual_arena")

    def test_serial_transport_formatting_with_stub_and_config_roundtrip(self) -> None:
        fake = _FakeSerialModule()
        cfg = HardwareConfig(
            mode="serial",
            serial_port="COM9",
            baud_rate=115200,
            hardware_enabled=True,
            max_speed_ratio=0.6,
            max_pulse_s=0.5,
        )
        transport = SerialTransport(cfg, serial_module=fake)
        transport.send_timed(TimedCommand(Command.LEFT, speed_ratio=0.5, duration_s=0.2))
        transport.close()
        assert fake.last_port is not None
        self.assertEqual(fake.last_port.written[0], b"L,0.50,200,1\n")
        self.assertEqual(fake.last_port.written[-1], b"S,0.00,0,2\n")
        self.assertTrue(fake.last_port.closed)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hw.json"
            p.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            self.assertEqual(load_hardware_config(p), cfg)


@unittest.skipUnless(cv2 is not None and hasattr(cv2, "aruco"), "OpenCV contrib is required")
class VirtualArenaEndToEndTest(unittest.TestCase):
    def test_http_transport_to_virtual_arena_and_aruco_tracking_roundtrip(self) -> None:
        maze = MazeMap.from_ascii(
            "#####\n"
            "#S..#\n"
            "#.#.#\n"
            "#..G#\n"
            "#####"
        )
        engine = VirtualArenaEngine(
            maze,
            kinematic_config=KinematicConfig(
                cell_size_m=0.25,
                max_linear_speed_mps=0.5,
                max_angular_speed_rps=2.0,
            ),
        )
        with VirtualArenaHttpServer(engine, host="127.0.0.1", port=0) as server:
            hw_cfg = HardwareConfig(
                mode="virtual_arena",
                endpoint_url=server.base_url,
                max_speed_ratio=0.8,
                max_pulse_s=0.6,
            )
            transport = HttpWifiTransport(hw_cfg)
            transport.send_timed(TimedCommand(Command.FORWARD, speed_ratio=0.8, duration_s=0.5))
            # Advance physics to complete pulse.
            for _ in range(30):
                engine.step(0.02)
            transport.send_timed(TimedCommand(Command.LEFT, speed_ratio=0.5, duration_s=0.4))
            for _ in range(25):
                engine.step(0.02)
            transport.stop()

            # Read ground truth via GET /state over real HTTP.
            with urllib.request.urlopen(f"{server.base_url}/state", timeout=2.0) as resp:
                gt = json.loads(resp.read().decode("utf-8"))

            # Render anti-glare arena frame and verify ArUco auto-calibration + tracking.
            frame, _ = engine.render_frame(show_hud=False)
            cal = calibrate_from_corner_markers(
                frame,
                rows=gt["rows"],
                cols=gt["cols"],
                cell_size_m=gt["cell_size_m"],
                board_margin_m=gt["board_margin_m"],
            )
            est = locate_robot_world_pose(frame, cal)
            self.assertIsNotNone(est)
            assert est is not None
            pos_err_m = math.hypot(est.x_m - gt["x_m"], est.y_m - gt["y_m"])
            ang_err_deg = math.degrees(
                abs((est.theta_rad - gt["theta_rad"] + math.pi) % (2 * math.pi) - math.pi)
            )
            self.assertLess(pos_err_m, 0.015)
            self.assertLess(ang_err_deg, 3.0)
            self.assertGreater(gt["x_m"], 0.25)


if __name__ == "__main__":
    unittest.main()
