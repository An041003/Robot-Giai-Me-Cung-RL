"""Synthetic/fixed-geometry classical CV MVP. Does not infer maze size/start/goal."""
from __future__ import annotations

import cv2
import numpy as np

from maze_robot.core.maze import MazeMap


def synthetic_maze_image(maze: MazeMap, *, cell_pixels: int = 64) -> np.ndarray:
    """Return BGR mock camera image, each wall is black; no start/goal markers."""
    if cell_pixels < 8:
        raise ValueError("cell_pixels must be >=8")
    result = np.full((maze.rows * cell_pixels, maze.cols * cell_pixels, 3), 255,
                     dtype=np.uint8)
    for r in range(maze.rows):
        for c in range(maze.cols):
            if maze.walls[r][c]:
                result[r*cell_pixels:(r+1)*cell_pixels,
                       c*cell_pixels:(c+1)*cell_pixels] = 0
    return result


def rectify_perspective(image: np.ndarray, corners_uv: np.ndarray,
                        *, width: int, height: int) -> np.ndarray:
    """Rectify from 4 ordered corners TL,TR,BR,BL to bird's-eye image."""
    corners = np.asarray(corners_uv, dtype=np.float32)
    if image is None or image.size == 0 or corners.shape != (4, 2):
        raise ValueError("Invalid image/corners")
    if width < 1 or height < 1:
        raise ValueError("Invalid output size")
    destination = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    transform = cv2.getPerspectiveTransform(corners, destination)
    return cv2.warpPerspective(image, transform, (width, height))


def reconstruct_walls(birds_eye_bgr: np.ndarray, *, rows: int, cols: int,
                      threshold: int = 110, center_fraction: float = 0.5) -> tuple[tuple[bool, ...], ...]:
    """Classify dark cell centers as walls; assumes known aligned grid dimensions.

    A simple synthetic MVP, not robust wall-segment/unknown-size maze detection.
    """
    if birds_eye_bgr is None or birds_eye_bgr.size == 0 or birds_eye_bgr.ndim not in (2, 3):
        raise ValueError("Invalid bird's-eye image")
    if rows < 1 or cols < 1 or not (0 < center_fraction <= 1) or not (0 <= threshold <= 255):
        raise ValueError("Invalid grid parameters")
    image = (cv2.cvtColor(birds_eye_bgr, cv2.COLOR_BGR2GRAY)
             if birds_eye_bgr.ndim == 3 else birds_eye_bgr)
    height, width = image.shape
    if height < rows * 3 or width < cols * 3:
        raise ValueError("Image too small for selected grid")
    grid = []
    for r in range(rows):
        cells = []
        for c in range(cols):
            y0, y1 = round(r*height/rows), round((r+1)*height/rows)
            x0, x1 = round(c*width/cols), round((c+1)*width/cols)
            cy, cx = (y0+y1)//2, (x0+x1)//2
            dy = max(1, int((y1-y0)*center_fraction/2))
            dx = max(1, int((x1-x0)*center_fraction/2))
            center_patch = image[cy-dy:cy+dy, cx-dx:cx+dx]
            cells.append(bool(float(center_patch.mean()) < threshold))
        grid.append(tuple(cells))
    return tuple(grid)
