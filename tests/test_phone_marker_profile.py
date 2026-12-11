"""Phone display profile tests on rendered frames, never live experiment data."""
import math

import cv2
import numpy as np
import pytest

from maze_robot.core.maze import MazeMap
from maze_robot.integration.virtual_arena import (
    ArenaDisplayConfig,
    VirtualArenaEngine,
    _fit_arena_window_size,
)
from maze_robot.vision.calibration import detect_all_aruco, locate_robot_world_pose


@pytest.mark.parametrize("heading", range(0, 360, 15))
def test_large_robot_marker_tracks_through_full_rotation(heading):
    maze = MazeMap.from_ascii("#####\n#S..#\n###.#\n#..G#\n#####")
    engine = VirtualArenaEngine(maze, display_config=ArenaDisplayConfig(robot_marker_px=72))
    engine.disturb(dtheta_rad=math.radians(heading))
    frame, calibration = engine.render_frame()
    # Simulate reduced camera resolution and JPEG loss; this is a unit fixture.
    small = cv2.resize(frame, (480, 480), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    assert ok
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    assert 7 in detect_all_aruco(decoded)
    pose = locate_robot_world_pose(frame, calibration)
    assert pose is not None
    assert abs((pose.theta_rad - math.radians(heading) + math.pi) % (2 * math.pi)
               - math.pi) < math.radians(4)
    assert np.isfinite([pose.x_m, pose.y_m]).all()
    assert engine.state_dict()['robot_marker_px'] == 72


def test_default_benchmark_display_profile_is_preserved():
    assert ArenaDisplayConfig().robot_marker_px == 52


@pytest.mark.parametrize("frame,desktop,expected", [
    ((1040, 1084), (1920, 1080), (940, 980)),
    ((800, 844), (1920, 1080), (800, 844)),
    ((2000, 500), (1920, 1080), (1880, 470)),
    ((1040, 1084), (1, 1), (1, 1)),
])
def test_arena_window_fits_desktop_without_upscaling(frame, desktop, expected):
    assert _fit_arena_window_size(frame, desktop) == expected
