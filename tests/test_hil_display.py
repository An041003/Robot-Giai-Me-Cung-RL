"""Verify real API error responses without touching the live phone session."""
import json
import urllib.error
import urllib.request

import pytest

from maze_robot.app.phone_hil_server import HilSession, PhoneHilServer
from maze_robot.core.maze import MazeMap
from maze_robot.hardware.transports import HardwareConfig
from maze_robot.integration.hil_display import display_message


@pytest.mark.parametrize("path,body,raw_error,description", [
    ("/api/mode", {"auto": True}, "Calibrate 4 corner ArUco markers before enabling AUTO",
     "Hãy hiệu chuẩn bốn góc"),
    ("/api/calibrate", {}, "No camera frame received yet", "Chưa nhận được ảnh camera"),
    ("/api/calibration", None, "not_calibrated", "Chưa hiệu chuẩn bốn góc"),
])
def test_api_preserves_raw_error_and_adds_vietnamese(path, body, raw_error, description):
    maze = MazeMap.from_ascii("#####\n#S..#\n###.#\n#..G#\n#####")
    session = HilSession(maze, HardwareConfig(mode="mock"), planner="bfs")
    with PhoneHilServer(session, host="127.0.0.1", port=0) as server:
        request = urllib.request.Request(server.url() + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=3)
        payload = json.loads(error.value.read())
        assert payload["error"] == raw_error
        assert description in payload["error_message"]
        assert not session.auto_mode


def test_missing_corner_ids_and_unknown_errors_have_readable_fallback():
    assert display_message("Missing corner ArUco markers: [0, 3]").endswith("[0, 3]")
    assert display_message("preview:pose_missing").startswith("Xem trước: Không thấy marker")
    message = display_message("unknown_transport_error_with_private_details")
    assert "Không thể thực hiện thao tác" in message
    assert "private_details" not in message


def test_pc_monitor_get_does_not_open_camera_or_mutate_session():
    maze = MazeMap.from_ascii("#####\n#S..#\n###.#\n#..G#\n#####")
    session = HilSession(maze, HardwareConfig(mode="mock"), planner="bfs")
    with PhoneHilServer(session, host="127.0.0.1", port=0) as server:
        before = session.status()
        with urllib.request.urlopen(server.url() + '/monitor', timeout=3) as response:
            html = response.read().decode('utf-8')
        assert 'Camera điện thoại' in html
        assert 'getUserMedia' not in html
        assert '/api/frame' not in html
        assert 'sendBeacon' not in html
        assert '__HIL_VI_MESSAGES__' not in html
        assert session.status() == before


def test_record_api_writes_video_and_serves_latest(tmp_path):
    import cv2
    import numpy as np

    maze = MazeMap.from_ascii("#####\n#S..#\n###.#\n#..G#\n#####")
    session = HilSession(maze, HardwareConfig(mode="mock"), planner="bfs", recordings_dir=tmp_path)
    with PhoneHilServer(session, host="127.0.0.1", port=0) as server:
        start_req = urllib.request.Request(
            server.url() + "/api/record",
            data=json.dumps({"action": "start"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(start_req, timeout=3) as resp:
            started = json.loads(resp.read().decode("utf-8"))
        assert started["recording"]["active"] is True

        frame = np.zeros((180, 240, 3), dtype=np.uint8)
        frame[:, :, 1] = 180
        ok, jpg = cv2.imencode(".jpg", frame)
        assert ok
        for _ in range(2):
            f_req = urllib.request.Request(
                server.url() + "/api/frame",
                data=jpg.tobytes(),
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with urllib.request.urlopen(f_req, timeout=3) as resp:
                assert resp.status == 200

        stop_req = urllib.request.Request(
            server.url() + "/api/record",
            data=json.dumps({"action": "stop"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(stop_req, timeout=3) as resp:
            stopped = json.loads(resp.read().decode("utf-8"))
        assert stopped["recording"]["active"] is False
        last_name = stopped["recording"]["last_filename"]
        assert last_name is not None
        video_path = tmp_path / last_name
        assert video_path.exists() and video_path.stat().st_size > 0

        cap = cv2.VideoCapture(str(video_path))
        try:
            ok_read, decoded = cap.read()
            assert ok_read and decoded is not None and decoded.shape[:2] == (180, 240)
        finally:
            cap.release()

        with urllib.request.urlopen(server.url() + "/api/recording/latest", timeout=3) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") in ("video/mp4", "video/x-msvideo")
            assert len(resp.read()) == video_path.stat().st_size


def test_streamlined_ui_has_record_and_removes_session_metadata():
    maze = MazeMap.from_ascii("#####\n#S..#\n###.#\n#..G#\n#####")
    session = HilSession(maze, HardwareConfig(mode="mock"), planner="bfs")
    with PhoneHilServer(session, host="127.0.0.1", port=0) as server:
        for path in ("/", "/monitor"):
            with urllib.request.urlopen(server.url() + path, timeout=3) as resp:
                html = resp.read().decode("utf-8")
            assert "Ghi hình" in html
            assert "Protocol ID" not in html
            assert "Seed lượt" not in html
            assert "Điều kiện lượt chạy" not in html
