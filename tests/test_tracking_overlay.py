"""Synthetic overlay regressions, isolated from live camera experiment logs."""
import math

import cv2
import numpy as np
import pytest

from maze_robot.core.maze import MazeMap
from maze_robot.integration.closed_loop import StepTelemetry, draw_tracking_overlay
from maze_robot.vision.calibration import detect_all_aruco, render_calibrated_scene


@pytest.mark.parametrize("heading", [0, 45, 90, 135, 180, -90])
@pytest.mark.parametrize("cell", [(1, 2), (3, 3)])
def test_robot_and_quiet_border_occlude_path_annotations(heading, cell):
    maze = MazeMap.from_ascii("#####\n#S..#\n###.#\n#..G#\n#####")
    pose = ((cell[1] + .5) * .25, (maze.rows - cell[0] - .5) * .25,
            math.radians(heading))
    frame, calibration = render_calibrated_scene(maze, robot_world_pose=pose)
    original = frame.copy()
    markers = detect_all_aruco(frame)
    assert 7 in markers
    telemetry = StepTelemetry(0, "NAVIGATING", *pose, cell, (3, 3), "FORWARD",
                              "test_fixture", .2, 1, tuple(markers), 0)
    path = [(1, 1), (1, 2), (1, 3), (2, 3), (3, 3)]
    overlay = draw_tracking_overlay(frame, calibration=calibration, telemetry=telemetry,
                                    markers=markers, maze=maze, path=path)
    # Preserve marker bits AND a surrounding quiet zone, even at a path vertex.
    corners = np.asarray(markers[7].corners_uv)
    center = corners.mean(axis=0)
    protected = np.round(center + 1.4 * (corners - center)).astype(np.int32)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, protected, 255)
    assert np.array_equal(overlay[mask > 0], original[mask > 0])
    assert np.array_equal(frame, original), "Preview must not mutate the detector input"
    assert 7 in detect_all_aruco(overlay), "Preview must retain a readable robot marker"
    yellow = (overlay[:, :, 0] == 0) & (overlay[:, :, 1] == 190) & (overlay[:, :, 2] == 255)
    assert yellow.any(), "Planned route should remain visible outside the robot"
