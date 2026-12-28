import json
import math
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np

    from maze_robot.vision.calibration import (
        CalibrationConfig,
        calibrate_from_corner_markers,
        detect_all_aruco,
        generate_printable_marker_sheet,
        load_calibration,
        locate_robot_world_pose,
        pixel_point_to_world,
        pixel_pose_to_world,
        reconstruct_walls_from_calibrated_frame,
        render_calibrated_scene,
        save_calibration,
    )
    from maze_robot.vision.localization import locate_aruco
except ImportError:
    cv2 = None

from maze_robot.core.maze import MazeMap
from maze_robot.integration.mock_loop import cell_to_world


def _angle_diff_rad(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


@unittest.skipUnless(cv2 is not None and hasattr(cv2, "aruco"), "OpenCV contrib is required")
class CalibrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.maze = MazeMap.from_ascii(
            "#####\n"
            "#S..#\n"
            "#.#.#\n"
            "#..G#\n"
            "#####"
        )
        self.cell_size_m = 0.25

    def test_auto_calibrate_and_world_pose_straight_view(self) -> None:
        target_xy = cell_to_world(self.maze, (1, 2), self.cell_size_m)
        for theta in (0.0, math.pi / 2, -math.pi / 2, math.pi, 0.73):
            with self.subTest(theta=theta):
                frame, gt_cfg = render_calibrated_scene(
                    self.maze,
                    cell_size_m=self.cell_size_m,
                    robot_world_pose=(target_xy[0], target_xy[1], theta),
                )
                cfg = calibrate_from_corner_markers(
                    frame,
                    rows=self.maze.rows,
                    cols=self.maze.cols,
                    cell_size_m=self.cell_size_m,
                    board_margin_m=gt_cfg.board_margin_m,
                )
                self.assertEqual(cfg.image_width, gt_cfg.image_width)
                self.assertEqual(cfg.image_height, gt_cfg.image_height)

                est = locate_robot_world_pose(frame, cfg, age_seconds=0.05, timestamp_s=12.5)
                self.assertIsNotNone(est)
                assert est is not None
                pos_err_m = math.hypot(est.x_m - target_xy[0], est.y_m - target_xy[1])
                ang_err_deg = math.degrees(_angle_diff_rad(est.theta_rad, theta))
                self.assertLess(pos_err_m, 0.015)  # < 1.5 cm
                self.assertLess(ang_err_deg, 3.0)  # < 3 deg
                self.assertEqual(est.marker_id, cfg.robot_marker_id)
                self.assertAlmostEqual(est.age_seconds, 0.05)
                self.assertAlmostEqual(est.timestamp_s, 12.5)

    def test_auto_calibrate_and_world_pose_under_perspective_tilt(self) -> None:
        # Simulate an off-axis overhead camera with noticeable trapezoid distortion.
        tilt = ((45.0, 30.0), (-35.0, 20.0), (-20.0, -35.0), (25.0, -25.0))
        target_xy = cell_to_world(self.maze, (3, 2), self.cell_size_m)
        theta = -0.85
        frame, gt_cfg = render_calibrated_scene(
            self.maze,
            cell_size_m=self.cell_size_m,
            robot_world_pose=(target_xy[0], target_xy[1], theta),
            perspective_shift=tilt,
        )
        cfg = calibrate_from_corner_markers(
            frame,
            rows=self.maze.rows,
            cols=self.maze.cols,
            cell_size_m=self.cell_size_m,
            board_margin_m=gt_cfg.board_margin_m,
        )
        est = locate_robot_world_pose(frame, cfg)
        self.assertIsNotNone(est)
        assert est is not None
        pos_err_m = math.hypot(est.x_m - target_xy[0], est.y_m - target_xy[1])
        ang_err_deg = math.degrees(_angle_diff_rad(est.theta_rad, theta))
        self.assertLess(pos_err_m, 0.015)
        self.assertLess(ang_err_deg, 3.5)

        # Also verify tilted wall reconstruction (both fixed & adaptive threshold).
        empty_frame, _ = render_calibrated_scene(
            self.maze,
            cell_size_m=self.cell_size_m,
            robot_world_pose=None,
            perspective_shift=tilt,
        )
        walls_fixed = reconstruct_walls_from_calibrated_frame(
            empty_frame, cfg, adaptive=False
        )
        walls_adaptive = reconstruct_walls_from_calibrated_frame(
            empty_frame, cfg, adaptive=True
        )
        self.assertEqual(walls_fixed, self.maze.walls)
        self.assertEqual(walls_adaptive, self.maze.walls)

    def test_heading_offset_and_pixel_pose_adapter(self) -> None:
        target_xy = cell_to_world(self.maze, (1, 1), self.cell_size_m)
        frame, gt_cfg = render_calibrated_scene(
            self.maze,
            cell_size_m=self.cell_size_m,
            robot_world_pose=(target_xy[0], target_xy[1], 0.0),
        )
        cfg = calibrate_from_corner_markers(
            frame,
            rows=self.maze.rows,
            cols=self.maze.cols,
            cell_size_m=self.cell_size_m,
            heading_offset_rad=math.pi / 2,
            board_margin_m=gt_cfg.board_margin_m,
        )
        est = locate_robot_world_pose(frame, cfg)
        self.assertIsNotNone(est)
        assert est is not None
        self.assertLess(math.degrees(_angle_diff_rad(est.theta_rad, math.pi / 2)), 3.0)

        px_pose = locate_aruco(frame, marker_id=cfg.robot_marker_id)
        self.assertIsNotNone(px_pose)
        assert px_pose is not None
        adapted = pixel_pose_to_world(px_pose, cfg)
        self.assertLess(math.hypot(adapted.x_m - target_xy[0], adapted.y_m - target_xy[1]), 0.015)
        self.assertLess(math.degrees(_angle_diff_rad(adapted.theta_rad, math.pi / 2)), 3.0)

    def test_corner_world_coordinates_match_cell_to_world_origin(self) -> None:
        frame, cfg = render_calibrated_scene(self.maze, cell_size_m=self.cell_size_m)
        m = cfg.board_margin_m
        tl = pixel_point_to_world(*cfg.corners_uv[0], cfg)
        br = pixel_point_to_world(*cfg.corners_uv[2], cfg)
        bl = pixel_point_to_world(*cfg.corners_uv[3], cfg)
        self.assertAlmostEqual(tl[0], -m, places=3)
        self.assertAlmostEqual(tl[1], cfg.world_height_m + m, places=3)
        self.assertAlmostEqual(br[0], cfg.world_width_m + m, places=3)
        self.assertAlmostEqual(br[1], -m, places=3)
        self.assertAlmostEqual(bl[0], -m, places=3)
        self.assertAlmostEqual(bl[1], -m, places=3)
        self.assertEqual(frame.shape[1], cfg.image_width)

    def test_missing_marker_and_invalid_inputs_never_return_fake_pose(self) -> None:
        frame_no_robot, cfg = render_calibrated_scene(
            self.maze, cell_size_m=self.cell_size_m, robot_world_pose=None
        )
        self.assertIsNone(locate_robot_world_pose(frame_no_robot, cfg))

        # Blank image cannot calibrate.
        blank = np.full((300, 300, 3), 255, dtype=np.uint8)
        with self.assertRaises(ValueError):
            calibrate_from_corner_markers(blank, rows=5, cols=5, cell_size_m=0.25)

        # Wrong frame dimensions must be rejected.
        resized = cv2.resize(frame_no_robot, (200, 200))
        with self.assertRaises(ValueError):
            locate_robot_world_pose(resized, cfg)
        with self.assertRaises(ValueError):
            reconstruct_walls_from_calibrated_frame(resized, cfg)

        # Degenerate or invalid calibration configs must be rejected.
        with self.assertRaises(ValueError):
            CalibrationConfig(
                image_width=640,
                image_height=480,
                rows=5,
                cols=5,
                cell_size_m=float("nan"),
                corners_uv=((0, 0), (100, 0), (100, 100), (0, 100)),
            )
        with self.assertRaises(ValueError):
            CalibrationConfig(
                image_width=640,
                image_height=480,
                rows=5,
                cols=5,
                cell_size_m=0.25,
                corners_uv=((0, 0), (100, 100), (100, 0), (0, 100)),  # self-intersecting bowtie
            )

    def test_calibration_json_roundtrip_and_printable_sheet(self) -> None:
        frame, _ = render_calibrated_scene(self.maze, cell_size_m=self.cell_size_m)
        cfg = calibrate_from_corner_markers(
            frame, rows=self.maze.rows, cols=self.maze.cols, cell_size_m=self.cell_size_m
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            save_calibration(cfg, path)
            loaded = load_calibration(path)
            self.assertEqual(loaded, cfg)

            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"version": "9.9"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_calibration(bad)

        sheet = generate_printable_marker_sheet()
        detected = detect_all_aruco(sheet)
        for expected_id in (0, 1, 2, 3, 7):
            self.assertIn(expected_id, detected)


if __name__ == "__main__":
    unittest.main()

# Height compensation tests use an analytic overhead pinhole fixture, not camera measurements.
def test_marker_height_parallax_geometry_and_legacy_defaults():
    from dataclasses import replace

    import numpy as np
    import pytest

    from maze_robot.vision.calibration import (
        DetectedMarker,
        compute_homography_world_to_px,
        marker_to_world_pose,
    )
    from maze_robot.vision.localization import PixelPose

    config = CalibrationConfig(1000, 1000, 9, 9, .25,
                               ((50., 50.), (950., 50.), (950., 950.), (50., 950.)))
    corrected = replace(config, marker_height_m=.08, camera_height_m=2.40)
    old = config.to_dict()
    old.pop('marker_height_m')
    old.pop('camera_height_m')
    assert CalibrationConfig.from_dict(old) == config
    assert CalibrationConfig.from_dict(corrected.to_dict()) == corrected
    camera_xy = np.array([1.125, 1.125])
    for true_xy in ([.125, .125], [.125, 2.125], [2.125, .125], [2.125, 2.125], camera_xy):
        true_square = np.array([[-.04, .04], [.04, .04], [.04, -.04], [-.04, -.04]]) + true_xy
        observed = camera_xy + (true_square - camera_xy) / (1 - .08 / 2.4)
        uv = cv2.perspectiveTransform(observed.reshape(-1, 1, 2),
                                      compute_homography_world_to_px(config)).reshape(-1, 2)
        center = uv.mean(axis=0)
        marker = DetectedMarker(7, tuple(map(tuple, uv)), tuple(center),
                                PixelPose(*center, 0., 7))
        raw = marker_to_world_pose(marker, config)
        assert marker_to_world_pose(marker, replace(config, marker_height_m=.08)) == raw
        assert marker_to_world_pose(marker, replace(config, camera_height_m=2.4)) == raw
        fixed = marker_to_world_pose(marker, corrected)
        assert (fixed.x_m, fixed.y_m) == pytest.approx(true_xy, abs=1e-6)
        assert fixed.theta_rad == pytest.approx(raw.theta_rad, abs=1e-12)
        pixel_fixed = pixel_pose_to_world(marker.pixel_pose, corrected)
        assert (pixel_fixed.x_m, pixel_fixed.y_m) == pytest.approx(true_xy, abs=1e-6)


def test_marker_height_rejects_invalid_and_nonfinite_values():
    from dataclasses import replace

    import pytest

    config = CalibrationConfig(100, 100, 5, 5, .25,
                               ((0., 0.), (99., 0.), (99., 99.), (0., 99.)))
    for kwargs in ({'marker_height_m': -.01}, {'marker_height_m': math.nan},
                   {'marker_height_m': math.inf}, {'camera_height_m': 0.},
                   {'camera_height_m': math.nan}, {'camera_height_m': math.inf},
                   {'marker_height_m': .08, 'camera_height_m': .08},
                   {'marker_height_m': .08, 'camera_height_m': .07}):
        with pytest.raises(ValueError):
            replace(config, **kwargs)
