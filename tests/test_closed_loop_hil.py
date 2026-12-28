import json
import unittest
import urllib.request

try:
    import cv2
    import numpy as np

    from maze_robot.app.phone_hil_server import HilSession, PhoneHilServer
    from maze_robot.integration.closed_loop import (
        ClosedLoopConfig,
        ClosedLoopNavigator,
        NavigatorState,
    )
    from maze_robot.integration.virtual_arena import VirtualArenaEngine, VirtualArenaHttpServer
    from maze_robot.vision.calibration import WorldPoseEstimate, calibrate_from_corner_markers
except ImportError:
    cv2 = None

from maze_robot.control.proportional import Command
from maze_robot.core.maze import MazeMap
from maze_robot.hardware.transports import HardwareConfig, HttpWifiTransport, ShadowTransport
from maze_robot.rl.qlearning import train_q_learning
from maze_robot.sim.kinematics import KinematicConfig


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


@unittest.skipUnless(cv2 is not None and hasattr(cv2, "aruco"), "OpenCV contrib is required")
class ClosedLoopAndPhoneHilTest(unittest.TestCase):
    def setUp(self) -> None:
        self.maze = MazeMap.from_ascii(
            "#####\n"
            "#S..#\n"
            "#.#.#\n"
            "#..G#\n"
            "#####"
        )

    def test_closed_loop_qlearning_solves_maze_with_disturbance_and_occlusion(self) -> None:
        trained = train_q_learning(self.maze, episodes=1500, seed=42, max_steps=120)
        engine = VirtualArenaEngine(
            self.maze,
            kinematic_config=KinematicConfig(
                cell_size_m=0.25,
                max_linear_speed_mps=0.32,
                max_angular_speed_rps=2.4,
                linear_noise_std=0.05,
                angular_noise_std=0.05,
                heading_drift_rad_per_m=0.15,
                seed=7,
            ),
        )
        with VirtualArenaHttpServer(engine, host="127.0.0.1", port=0) as arena_srv:
            hw = HardwareConfig(
                mode="virtual_arena",
                endpoint_url=arena_srv.base_url,
                max_speed_ratio=0.7,
                max_pulse_s=0.5,
            )
            transport = HttpWifiTransport(hw)
            init_frame, _ = engine.render_frame(show_hud=False)
            cal = calibrate_from_corner_markers(
                init_frame,
                rows=self.maze.rows,
                cols=self.maze.cols,
                cell_size_m=0.25,
                board_margin_m=engine.board_margin_m,
            )
            nav = ClosedLoopNavigator(
                self.maze,
                cal,
                transport,
                config=ClosedLoopConfig(
                    position_tolerance_m=0.055,
                    heading_tolerance_rad=0.24,
                    confirm_frames=2,
                    settle_time_s=0.05,
                    max_commands=120,
                    forward_speed_ratio=0.55,
                    turn_speed_ratio=0.50,
                    linear_speed_estimate_mps=0.32,
                    angular_speed_estimate_rps=2.4,
                ),
                planner="qlearning",
                q_values=trained.q_values,
            )

            sim_t = 0.0
            disturbed = False
            occluded = False
            for tick in range(180):
                if tick == 10 and not occluded:
                    # Simulate 2 frames of temporary camera occlusion -> must STOP then recover.
                    occluded = True
                    blank = np.full_like(init_frame, 240)
                    t_miss, _ = nav.process_frame(blank, now_s=sim_t, auto_actuate=True)
                    self.assertEqual(t_miss.command, Command.STOP.value)
                    self.assertEqual(t_miss.state, NavigatorState.RECOVERING.value)
                    sim_t += 0.1
                    continue
                if tick == 18 and not disturbed:
                    # Inject physical heading disturbance mid-run -> closed-loop must recover.
                    disturbed = True
                    engine.disturb(dtheta_rad=0.9)

                frame, _ = engine.render_frame(show_hud=False)
                tel, _ = nav.process_frame(frame, now_s=sim_t, auto_actuate=True)
                if nav.state == NavigatorState.GOAL_REACHED:
                    break
                # Advance continuous physics to let timed pulse + settle complete.
                advance_s = max(0.08, tel.duration_s + 0.06)
                steps = max(1, round(advance_s / 0.02))
                for _ in range(steps):
                    engine.step(advance_s / steps)
                sim_t += advance_s

            self.assertEqual(nav.state, NavigatorState.GOAL_REACHED)
            self.assertTrue(engine.state_dict()["at_goal"])
            self.assertGreaterEqual(nav.recoveries, 1)
            self.assertIn(self.maze.goal, nav.visited_cells)

    def test_missing_timeout_stale_pose_and_no_silent_bfs_fallback_for_rl(self) -> None:
        engine = VirtualArenaEngine(self.maze)
        frame, cal = engine.render_frame(show_hud=False)
        shadow = ShadowTransport()
        nav = ClosedLoopNavigator(
            self.maze,
            cal,
            shadow,
            config=ClosedLoopConfig(max_missing_frames=3, max_pose_age_s=0.4),
            planner="qlearning",
            q_values={},  # empty Q-table with 0s chooses UP -> wall -> must NOT fallback to BFS
        )
        # Stale pose must STOP and enter RECOVERING.
        stale = WorldPoseEstimate(x_m=0.375, y_m=0.875, theta_rad=0.0, age_seconds=1.2)
        tel_stale = nav.process_pose(stale, now_s=1.0, auto_actuate=True)
        self.assertEqual(tel_stale.command, Command.STOP.value)
        self.assertEqual(tel_stale.reason, "pose_stale")

        # Empty Q-table facing wall must fail honestly instead of silently using BFS.
        fresh = WorldPoseEstimate(x_m=0.375, y_m=0.875, theta_rad=0.0, age_seconds=0.0)
        tel_fail = nav.process_pose(fresh, now_s=2.0, auto_actuate=True)
        self.assertEqual(tel_fail.state, NavigatorState.FAILED.value)
        self.assertEqual(tel_fail.reason, "no_valid_policy_action")

        # Missing marker timeout must stop and fail.
        nav.reset_session()
        blank = np.full_like(frame, 255)
        for idx in range(3):
            tel = nav.process_frame(blank, now_s=10.0 + idx, auto_actuate=True)[0]
        self.assertEqual(tel.state, NavigatorState.FAILED.value)
        self.assertEqual(tel.reason, "marker_missing_timeout")
        self.assertEqual(shadow.history[-1], Command.STOP)

    def test_phone_hil_server_end_to_end_http_api(self) -> None:
        engine = VirtualArenaEngine(self.maze)
        with VirtualArenaHttpServer(engine, host="127.0.0.1", port=0) as arena_srv:
            hw = HardwareConfig(mode="virtual_arena", endpoint_url=arena_srv.base_url)
            session = HilSession(self.maze, hw, planner="qlearning")
            with PhoneHilServer(session, host="127.0.0.1", port=0) as hil_srv:
                base = hil_srv.url(host_override="127.0.0.1")

                # 1. Phone HTML UI loads cleanly.
                with urllib.request.urlopen(f"{base}/", timeout=3.0) as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn("DỪNG KHẨN CẤP", html)

                # 2. Phone streams a JPEG frame -> backend detects all 5 ArUco markers.
                frame, _ = engine.render_frame(show_hud=False)
                ok, jpg = cv2.imencode(".jpg", frame)
                self.assertTrue(ok)
                req = urllib.request.Request(
                    f"{base}/api/frame?overlay=1",
                    data=jpg.tobytes(),
                    headers={"Content-Type": "image/jpeg"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    frame_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(frame_res["markers_found"], [0, 1, 2, 3, 7])
                self.assertIn("overlay_b64", frame_res)

                # 3. Calibrate 4 corners, enable AUTO, stream one frame, then manual + E-STOP.
                cal_res = _post_json(f"{base}/api/calibrate", {})
                self.assertTrue(cal_res["calibrated"])
                mode_res = _post_json(f"{base}/api/mode", {"auto": True, "planner": "qlearning"})
                self.assertTrue(mode_res["auto_mode"])

                req2 = urllib.request.Request(
                    f"{base}/api/frame",
                    data=jpg.tobytes(),
                    headers={"Content-Type": "image/jpeg"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=3.0) as resp:
                    auto_res = json.loads(resp.read().decode("utf-8"))
                self.assertIsNotNone(auto_res["telemetry"])
                self.assertIn(auto_res["telemetry"]["state"], ("NAVIGATING", "GOAL_REACHED"))

                man_res = _post_json(
                    f"{base}/api/manual", {"cmd": "FORWARD", "speed": 0.4, "duration_ms": 150}
                )
                self.assertEqual(man_res["sent"]["cmd"], "FORWARD")
                estop_res = _post_json(f"{base}/api/emergency_stop", {})
                self.assertFalse(estop_res["auto_mode"])

                with urllib.request.urlopen(f"{base}/api/export_log", timeout=3.0) as resp:
                    exported = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(len(exported["telemetry"]), 1)

    def test_backward_command_and_stall_auto_backup(self) -> None:
        from maze_robot.hardware.transports import ShadowTransport
        from maze_robot.sim.kinematics import KinematicRobotSim
        from maze_robot.vision.calibration import WorldPoseEstimate

        # 1. KinematicRobotSim supports BACKWARD opposite to FORWARD.
        sim = KinematicRobotSim(self.maze)
        start_state = sim.reset(heading_rad=0.0)
        fwd = sim.run_pulse("FORWARD", speed_ratio=0.4, duration_s=0.2)
        bwd = sim.run_pulse("BACKWARD", speed_ratio=0.4, duration_s=0.2)
        self.assertGreater(fwd.x_m, start_state.x_m)
        self.assertAlmostEqual(bwd.x_m, start_state.x_m, places=3)

        # 2. ClosedLoopNavigator automatically issues BACKWARD after stall_max_attempts stuck FORWARD pulses.
        from maze_robot.planning.bfs import shortest_path
        from maze_robot.sim.kinematics import cell_center_world
        import math

        _, cal = VirtualArenaEngine(self.maze).render_frame()
        shadow = ShadowTransport()
        cfg = ClosedLoopConfig(
            stall_max_attempts=2,
            stall_min_progress_m=0.015,
            stall_min_turn_rad=0.08,
            backup_pulse_s=0.25,
            settle_time_s=0.0,
            max_pulse_s=0.3,
        )
        nav = ClosedLoopNavigator(self.maze, cal, shadow, config=cfg, planner="bfs")
        sx, sy = cell_center_world(self.maze, self.maze.start, cal.cell_size_m)
        nxt_cell = shortest_path(self.maze)[1]
        tx, ty = cell_center_world(self.maze, nxt_cell, cal.cell_size_m)
        heading = math.atan2(ty - sy, tx - sx)
        stuck_pose = WorldPoseEstimate(x_m=sx, y_m=sy, theta_rad=heading, age_seconds=0.0)
        t1 = nav.process_pose(stuck_pose, now_s=0.0, auto_actuate=True)
        t2 = nav.process_pose(stuck_pose, now_s=1.0, auto_actuate=True)
        t3 = nav.process_pose(stuck_pose, now_s=2.0, auto_actuate=True)
        self.assertEqual(t1.command, Command.FORWARD.value)
        self.assertEqual(t2.command, Command.FORWARD.value)
        self.assertEqual(t3.command, Command.BACKWARD.value)
        self.assertEqual(t3.reason, "stuck_backup")
        self.assertGreaterEqual(t3.recoveries, 1)

        # 3. Manual HTTP API accepts BACKWARD command.
        session = HilSession(self.maze, HardwareConfig(mode="mock"), planner="bfs")
        with PhoneHilServer(session, host="127.0.0.1", port=0) as hil_srv:
            base = hil_srv.url(host_override="127.0.0.1")
            res = _post_json(
                f"{base}/api/manual", {"cmd": "BACKWARD", "speed": 0.4, "duration_ms": 150}
            )
            self.assertEqual(res["sent"]["cmd"], "BACKWARD")


if __name__ == "__main__":
    unittest.main()
