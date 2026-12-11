"""ArUco image localization for testing with synthetic or user-provided frames."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PixelPose:
    u: float
    v: float
    theta_rad: float  # world convention: x-right, y-up, CCW
    marker_id: int


def make_test_aruco_frame(*, marker_id: int = 7, size: int = 120,
                          canvas: int = 320) -> np.ndarray:
    if size < 30 or canvas < size + 20 or not (0 <= marker_id < 50):
        raise ValueError("Invalid marker dimensions/id")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    image = np.full((canvas, canvas), 255, dtype=np.uint8)
    start = (canvas-size) // 2
    image[start:start+size, start:start+size] = marker
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def locate_aruco(image_bgr: np.ndarray, *, marker_id: int | None = None) -> PixelPose | None:
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim not in (2, 3):
        raise ValueError("Invalid input frame")
    gray = (cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            if image_bgr.ndim == 3 else image_bgr)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary)
        corners, ids, _ = detector.detectMarkers(gray)
    else:  # Compatibility with older OpenCV contrib versions.
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
    if ids is None:
        return None
    for item, value in zip(corners, ids.flatten()):
        if marker_id is not None and int(value) != marker_id:
            continue
        points = item.reshape(4, 2)
        center = points.mean(axis=0)
        direction = points[1] - points[0]
        angle = math.atan2(-float(direction[1]), float(direction[0]))
        return PixelPose(float(center[0]), float(center[1]), angle, int(value))
    return None
