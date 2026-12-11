"""Regression cases found in the Part A audit; no physical devices are opened."""
import json
import math
import time
import urllib.error
import urllib.request
from argparse import Namespace
from dataclasses import replace

import numpy as np
import pytest

from maze_robot.app.phone_hil_server import HilSession, PhoneHilServer
from maze_robot.control.proportional import Command
from maze_robot.core.maze import MazeMap
from maze_robot.hardware.transports import HardwareConfig, ShadowTransport
from maze_robot.integration.closed_loop import ClosedLoopConfig, ClosedLoopNavigator
from maze_robot.integration.virtual_arena import VirtualArenaEngine
from maze_robot.vision.calibration import WorldPoseEstimate


@pytest.fixture
def setup_nav():
    maze = MazeMap.from_ascii("#####\n#S..#\n#.#.#\n#..G#\n#####")
    frame, cal = VirtualArenaEngine(maze).render_frame()
    transport = ShadowTransport()
    nav = ClosedLoopNavigator(maze, cal, transport, planner="bfs")
    return maze, frame, cal, transport, nav


@pytest.mark.parametrize("value", ["false", "true", 1, None])
def test_hardware_enable_requires_json_boolean(value):
    with pytest.raises(ValueError):
        HardwareConfig.from_dict({"mode": "wifi", "hardware_enabled": value})


def test_failed_navigator_is_latched_until_explicit_reset(setup_nav):
    _, _, _, transport, nav = setup_nav
    nav.config = ClosedLoopConfig(max_missing_frames=1)
    nav.process_pose(None, now_s=0)
    before = len(transport.history)
    tel = nav.process_pose(WorldPoseEstimate(.375, .875, 0), now_s=2)
    assert tel.state == "FAILED"
    assert all(c == Command.STOP for c in transport.history[before:])
    nav.reset_session()
    assert nav.process_pose(WorldPoseEstimate(.375, .875, 0), now_s=3).state == "NAVIGATING"


@pytest.mark.parametrize("bad_frame", [None, np.zeros((12, 12, 3), dtype=np.uint8)])
def test_invalid_frame_stops_before_raising(setup_nav, bad_frame):
    *_, transport, nav = setup_nav
    with pytest.raises(ValueError):
        nav.process_frame(bad_frame)
    assert transport.history[-1] == Command.STOP
    assert nav.state.value == "FAILED"


def test_transport_exception_stops_and_latches(setup_nav):
    *_, transport, nav = setup_nav

    def broken_send(_):
        raise OSError("Injected link failure")

    transport.send_timed = broken_send
    with pytest.raises(OSError):
        nav.process_pose(WorldPoseEstimate(.375, .875, 0), now_s=0)
    assert transport.history[-1] == Command.STOP
    assert nav.state.value == "FAILED"


@pytest.mark.parametrize("age", [-1.0, math.nan, math.inf])
def test_invalid_pose_age_never_actuates(setup_nav, age):
    *_, transport, nav = setup_nav
    tel = nav.process_pose(WorldPoseEstimate(.375, .875, 0, age_seconds=age), now_s=1)
    assert tel.command == "STOP"
    assert transport.history[-1] == Command.STOP


def test_target_not_released_at_cell_boundary(setup_nav):
    *_, nav = setup_nav
    initial = nav.process_pose(WorldPoseEstimate(.375, .875, 0), now_s=0)
    tel = nav.process_pose(WorldPoseEstimate(.375, .74, -math.pi / 2), now_s=1)
    assert tel.target_cell == initial.target_cell == (2, 1)


def test_occlusion_then_cell_displacement_replans_adjacent_target(setup_nav):
    *_,nav=setup_nav
    nav.process_pose(WorldPoseEstimate(.375,.875,0),now_s=0)
    nav.process_pose(None,now_s=.5)
    tel=nav.process_pose(WorldPoseEstimate(.875,.875,0),now_s=1)
    assert tel.target_cell==(2,3)
    assert tel.recoveries==1


def test_calibration_grid_must_match_maze(setup_nav):
    maze, _, cal, transport, _ = setup_nav
    with pytest.raises(ValueError):
        ClosedLoopNavigator(maze, replace(cal, rows=7), transport)


def test_camera_watchdog_stops_without_another_frame(setup_nav):
    maze, frame, _, _, _ = setup_nav
    session = HilSession(maze, HardwareConfig(mode="shadow"), planner="bfs")
    try:
        session.process_frame_bgr(frame)
        session.calibrate_latest()
        session.set_mode(auto=True)
        session.process_frame_bgr(frame)
        session.check_camera_watchdog(now_s=session._last_frame_t + 2)
        assert session.auto_mode is False
        assert session.transport.history[-1] == Command.STOP
        assert session.status()["safety_error"] == "camera_timeout"
    finally:
        session.close()


def test_empty_telemetry_has_no_claimed_success(setup_nav):
    maze, _, _, _, _ = setup_nav
    session = HilSession(maze, HardwareConfig(mode="shadow"), planner="bfs")
    try:
        log = session.export_telemetry()
        assert log["schema_version"] == 2
        assert log["outcome"] == "not_started"
        assert log["maze_id"]
    finally:
        session.close()


def test_seeded_arena_cli_keeps_keyword_only_generator(monkeypatch):
    from maze_robot.__main__ import arena_cmd
    seen = []
    monkeypatch.setattr("maze_robot.integration.virtual_arena.run_virtual_arena_window",
                        lambda maze, **_: seen.append(maze))
    arena_cmd(Namespace(maze=None,seed=11,rows=7,cols=7,cell_size=.25,
                        noise=0.0,drift=0.0,cell_pixels=96,host="127.0.0.1",port=0))
    assert seen[0].rows == 7


def test_watchdog_thread_and_http_stop_do_not_require_camera_request(setup_nav):
    maze,frame,*_ = setup_nav
    session=HilSession(maze,HardwareConfig(mode="shadow"),planner="bfs",
                       closed_loop_config=ClosedLoopConfig(max_pose_age_s=.15))
    with PhoneHilServer(session,host="127.0.0.1",port=0) as server:
        session.process_frame_bgr(frame)
        session.calibrate_latest()
        session.set_mode(auto=True)
        deadline=time.monotonic()+2
        while session.auto_mode and time.monotonic()<deadline:
            time.sleep(.03)
        assert session.status()["safety_error"]=="camera_timeout"
        assert session.transport.history[-1]==Command.STOP
        # Even malformed data cannot prevent an emergency STOP request.
        req=urllib.request.Request(server.url()+"/api/emergency_stop",data=b"not json",method="POST")
        with urllib.request.urlopen(req,timeout=2) as resp:
            assert resp.status==200
        req=urllib.request.Request(server.url()+"/api/mode",data=b"[]",method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req,timeout=2)
        assert exc.value.code==400


def test_hil_run_log_preserved_across_reset_and_preview_not_counted(setup_nav):
    maze,frame,*_=setup_nav
    session=HilSession(maze,HardwareConfig(mode="shadow"),planner="bfs")
    try:
        session.process_frame_bgr(frame)
        session.calibrate_latest()
        session.process_frame_bgr(frame)
        assert session.export_telemetry()["outcome"]=="not_started"
        session.set_run_metadata({"condition":"clean","noise_seed":7,"protocol_id":"test"})
        session.set_mode(auto=True)
        session.process_frame_bgr(frame)
        run=session.export_telemetry()
        assert run["outcome"]=="running"
        assert all(not t["reason"].startswith("preview:") for t in run["telemetry"])
        session.emergency_stop()
        assert session.status()["telemetry"]["state"]=="EMERGENCY_STOPPED"
        assert session.status()["telemetry"]["command"]=="STOP"
        session.reset_run(reset_arena=False)
        reset=session.export_telemetry()
        assert reset["run_id"]!=run["run_id"]
        assert reset["archived_runs"][0]["run_id"]==run["run_id"]
        assert reset["archived_runs"][0]["outcome"]=="stopped"
        json.dumps(reset,allow_nan=False)
    finally:
        session.close()
