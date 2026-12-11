import unittest

try:
    import cv2
    import numpy as np

    from maze_robot.vision.localization import locate_aruco, make_test_aruco_frame
    from maze_robot.vision.maze_reconstruction import (
        reconstruct_walls,
        rectify_perspective,
        synthetic_maze_image,
    )
except ImportError:
    cv2 = None

from maze_robot.core.maze import MazeMap


@unittest.skipUnless(cv2 is not None and hasattr(cv2, "aruco"), "OpenCV contrib is required")
class VisionTest(unittest.TestCase):
    def test_synthetic_reconstruction(self):
        maze = MazeMap.from_ascii("#####\n#S.G#\n#####")
        walls = reconstruct_walls(synthetic_maze_image(maze), rows=maze.rows, cols=maze.cols)
        self.assertEqual(walls, maze.walls)

    def test_identity_homography(self):
        image = np.full((100, 100, 3), 128, dtype=np.uint8)
        corners = np.float32([[0, 0], [99, 0], [99, 99], [0, 99]])
        out = rectify_perspective(image, corners, width=100, height=100)
        self.assertEqual(out.shape, image.shape)

    def test_aruco_marker(self):
        pose = locate_aruco(make_test_aruco_frame(marker_id=7), marker_id=7)
        self.assertIsNotNone(pose)
        self.assertEqual(pose.marker_id, 7)
        self.assertAlmostEqual(pose.u, 160, delta=2)
        self.assertAlmostEqual(pose.v, 160, delta=2)

    def test_no_marker(self):
        blank = np.full((120, 120, 3), 255, dtype=np.uint8)
        self.assertIsNone(locate_aruco(blank))
