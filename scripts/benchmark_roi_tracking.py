"""Reproducible synthetic codec/detector comparison, not phone/Wi-Fi measurements.

The same native marker pixels are embedded into a 1920x1080 canvas and cropped
without resizing. Outputs keep both successful and failed detections. No server
is contacted, no robot is actuated and no existing thesis benchmark is changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from maze_robot.core.maze import MazeMap
from maze_robot.vision.calibration import detect_all_aruco, render_calibrated_scene
from maze_robot.vision.roi import FrameGeometry, detect_packet_markers, robot_roi


def benchmark(output: Path, repeats: int = 5) -> dict:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new empty output folder")
    output.mkdir(parents=True, exist_ok=True)
    maze = MazeMap.from_ascii(Path('configs/mazes/complex_15x15.txt').read_text(encoding='utf-8'))
    rows = []
    # Warm up both paths, excluded from measurements.
    warm = np.full((320, 320, 3), 255, np.uint8)
    for _ in range(3):
        detect_packet_markers(warm, FrameGeometry(320, 320))
        cv2.imencode('.jpg', warm)
    for angle in range(0, 360, 15):
        board, _ = render_calibrated_scene(maze, cell_pixels=48,
            robot_world_pose=(.375, 3.375, math.radians(angle)), robot_marker_px=52)
        full = np.full((1080, 1920, 3), 245, np.uint8)
        full[20:1060, 440:1480] = board
        marker = detect_all_aruco(full).get(7)
        if marker is None:
            raise RuntimeError(f"Native fixture marker not detected at {angle} degrees")
        roi = robot_roi(marker, (1920, 1080))
        x, y, w, h = [roi[k] for k in ('x', 'y', 'width', 'height')]
        crop = full[y:y+h, x:x+w]
        modes = [('full', full, FrameGeometry(1920, 1080)),
                 ('roi', crop, FrameGeometry(1920, 1080, x, y))]
        for repeat in range(repeats):
            # Alternate ordering to reduce systematic first/second bias.
            for mode, pixels, geometry in modes[::1 if repeat % 2 == 0 else -1]:
                started = time.perf_counter()
                ok, encoded = cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, 88])
                encode_ms = (time.perf_counter()-started)*1000
                if not ok:
                    raise RuntimeError("JPEG encode failed")
                started = time.perf_counter()
                decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                decode_ms = (time.perf_counter()-started)*1000
                started = time.perf_counter()
                detected = detect_packet_markers(decoded, geometry)
                detection_ms = (time.perf_counter()-started)*1000
                rows.append({'mode':mode, 'heading_deg':angle, 'repeat':repeat,
                    'width_px':pixels.shape[1], 'height_px':pixels.shape[0],
                    'payload_bytes':len(encoded), 'encode_ms':encode_ms,
                    'decode_ms':decode_ms, 'detector_ms':detection_ms,
                    'codec_detector_ms':encode_ms+decode_ms+detection_ms,
                    'robot_detected':7 in detected})
    with (output/'samples.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    groups = {}
    for mode in ('full', 'roi'):
        sample = [r for r in rows if r['mode'] == mode]
        groups[mode] = {'samples':len(sample), 'detected':sum(r['robot_detected'] for r in sample)}
        for metric in ('payload_bytes', 'encode_ms', 'decode_ms', 'detector_ms', 'codec_detector_ms'):
            groups[mode][metric+'_median'] = statistics.median(r[metric] for r in sample)
    result = {'timestamp':datetime.now(UTC).isoformat(),
        'scope':'Synthetic static native-pixel JPEG codec/detector only; excludes Wi-Fi, browser, control and preview',
        'config':{'full_size':[1920,1080], 'roi_size':320, 'jpeg_quality':88,
                  'headings_deg':list(range(0,360,15)), 'repeats':repeats},
        'python':platform.python_version(), 'opencv':cv2.__version__, 'numpy':np.__version__,
        'opencv_threads':cv2.getNumThreads(), 'groups':groups,
        'detector_speedup':groups['full']['detector_ms_median']/groups['roi']['detector_ms_median'],
        'codec_detector_speedup':groups['full']['codec_detector_ms_median']/groups['roi']['codec_detector_ms_median'],
        'payload_reduction_fraction':1-groups['roi']['payload_bytes_median']/groups['full']['payload_bytes_median'],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), Path('src/maze_robot/vision/roi.py'), Path('src/maze_robot/vision/calibration.py')]}}
    (output/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.output, args.repeats), indent=2))
