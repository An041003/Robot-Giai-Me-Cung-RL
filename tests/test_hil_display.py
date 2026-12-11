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
