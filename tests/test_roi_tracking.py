"""ROI tests use isolated rendered fixtures, never live phone experiment data."""
import json
import math
import urllib.error
import urllib.request
from dataclasses import replace

import cv2
import numpy as np
import pytest

from maze_robot.app.phone_hil_server import HilSession, PhoneHilServer
from maze_robot.control.proportional import Command
from maze_robot.core.maze import MazeMap
from maze_robot.hardware.transports import HardwareConfig
from maze_robot.integration.closed_loop import ClosedLoopNavigator
from maze_robot.vision.calibration import detect_all_aruco, render_calibrated_scene
from maze_robot.vision.roi import (
    FrameGeometry,
    FrameMetadata,
    FullFrameRequired,
    RoiTrackingConfig,
    detect_packet_markers,
    robot_roi,
)

MAZE = MazeMap.from_ascii("#####\n#S..#\n#.#.#\n#..G#\n#####")


def crop_packet(frame, roi):
    x, y, w, h = [roi[k] for k in ('x', 'y', 'width', 'height')]
    crop = frame[y:y+h, x:x+w].copy()
    return crop, FrameMetadata(FrameGeometry(frame.shape[1], frame.shape[0], x, y),
                              roi['context_id'])


def ready_session():
    frame, _ = render_calibrated_scene(MAZE, robot_world_pose=(.375, .875, 0))
    session = HilSession(MAZE, HardwareConfig(mode='mock'), planner='bfs')
    session.process_frame_bgr(frame, capture_source='synthetic_fixture')
    session.calibrate_latest()
    session.set_mode(auto=True)
    assert session.status()['tracking']['request_full_frame']
    session.process_frame_bgr(frame, capture_source='synthetic_fixture')
    return session, frame


@pytest.mark.parametrize('angle', [0, 45, 90, 135, 180, -90])
@pytest.mark.parametrize('xy', [(.375, .875), (.625, .875), (.875, .375)])
def test_roi_coordinates_return_to_full_frame_before_homography(angle, xy):
    frame, cal = render_calibrated_scene(MAZE, robot_world_pose=(*xy, math.radians(angle)))
    original = detect_all_aruco(frame)[7]
    roi = robot_roi(original, (frame.shape[1], frame.shape[0]))
    roi['context_id'] = 'fixture'
    crop, meta = crop_packet(frame, roi)
    translated = detect_packet_markers(crop, meta.geometry)[7]
    assert np.linalg.norm(np.array(translated.center_uv)-original.center_uv) < 1.5
    session = HilSession(MAZE, HardwareConfig(mode='mock'), planner='bfs')
    nav = ClosedLoopNavigator(MAZE, cal, session.transport, planner='bfs')
    tel, _ = nav.process_frame(crop, frame_geometry=meta.geometry, auto_actuate=False)
    assert math.hypot(tel.x_m-xy[0], tel.y_m-xy[1]) < .006
    error = (tel.theta_rad-math.radians(angle)+math.pi) % (2*math.pi)-math.pi
    assert abs(error) < math.radians(3)


@pytest.mark.parametrize('geometry', [FrameGeometry(800, 800, -1, 0),
    FrameGeometry(800, 800, 700, 0), FrameGeometry(0, 800), FrameGeometry(True, 800),
    FrameGeometry(800, 800, .5, 0)])
def test_invalid_crop_geometry_is_rejected(geometry):
    with pytest.raises(ValueError):
        geometry.validate(np.zeros((320, 320, 3), np.uint8))


def test_roi_loss_stops_then_fresh_global_frame_reacquires_elsewhere():
    session, frame = ready_session()
    roi = session.status()['tracking']['roi']
    crop, meta = crop_packet(frame, roi)
    session.process_frame_bgr(crop, frame_metadata=meta, payload_bytes=123,
                              capture_source='synthetic_fixture')
    assert session.status()['tracking']['last_frame_kind'] == 'roi'
    assert np.array_equal(session._latest_frame, frame)  # raw full frame is never a mosaic
    blank = np.full_like(crop, 255)
    result = session.process_frame_bgr(blank, frame_metadata=meta)
    assert result['telemetry']['x_m'] is None  # cached robot must not become a detection
    assert result['telemetry']['command'] == 'STOP'
    assert result['tracking']['request_full_frame']
    assert session.transport.history[-1] == Command.STOP
    last_received = session._last_frame_t
    with pytest.raises(FullFrameRequired):
        session.process_frame_bgr(crop, frame_metadata=meta)
    assert session._last_frame_t == last_received
    moved, _ = render_calibrated_scene(MAZE, robot_world_pose=(.875, .375, 0))
    result = session.process_frame_bgr(moved)
    assert not result['tracking']['request_full_frame']
    assert result['telemetry']['current_cell'] == [3, 3]
    log = session.export_telemetry()
    assert len(log['frame_transport']) == len(log['telemetry'])
    assert [f['kind'] for f in log['frame_transport']] == ['full', 'roi', 'roi', 'full']


def test_crop_context_and_shape_fail_closed_and_watchdog_remains_active():
    session, frame = ready_session()
    roi = session.status()['tracking']['roi']
    crop, meta = crop_packet(frame, roi)
    with pytest.raises(FullFrameRequired):
        session.process_frame_bgr(crop, frame_metadata=FrameMetadata(meta.geometry, 'stale'))
    assert session.transport.history[-1] == Command.STOP
    session.check_camera_watchdog(now_s=session._last_frame_t+1)
    assert session.status()['safety_error'] == 'camera_timeout'
    session.reset_run(reset_arena=False)
    assert session.export_telemetry()['frame_transport'] == []
    assert session.export_telemetry()['archived_runs'][0]['frame_transport']
    with pytest.raises(FullFrameRequired):
        session.process_frame_bgr(crop, frame_metadata=meta)


def test_resized_crop_is_not_silently_treated_as_native_pixels():
    session, frame = ready_session()
    crop, meta = crop_packet(frame, session.status()['tracking']['roi'])
    with pytest.raises(FullFrameRequired):
        session.process_frame_bgr(cv2.resize(crop, (160, 160)), frame_metadata=meta)
    assert session.transport.history[-1] == Command.STOP


def test_roi_capture_age_is_checked_and_crops_cannot_recalibrate():
    session, frame = ready_session()
    crop, meta = crop_packet(frame, session.status()['tracking']['roi'])
    result = session.process_frame_bgr(crop, frame_metadata=FrameMetadata(meta.geometry,
        meta.context_id, acquisition_age_s=1))
    assert result['telemetry']['reason'] == 'pose_stale'
    assert session.transport.history[-1] == Command.STOP
    session.reset_run(reset_arena=False)
    with pytest.raises(FullFrameRequired):
        session.calibrate_latest()
    session.process_frame_bgr(frame)
    assert session.calibrate_latest()['calibrated']


def test_http_roi_headers_and_metadata_are_measured_not_invented():
    session, frame = ready_session()
    roi = session.status()['tracking']['roi']
    crop, meta = crop_packet(frame, roi)
    _, jpg = cv2.imencode('.jpg', crop)
    header = {'full_width':frame.shape[1], 'full_height':frame.shape[0],
              'x':meta.geometry.x, 'y':meta.geometry.y, 'context_id':meta.context_id,
              'frame_id':3, 'acquisition_age_ms':5}
    with PhoneHilServer(session, host='127.0.0.1', port=0) as server:
        request = urllib.request.Request(server.url()+'/api/frame',data=jpg.tobytes(),
            headers={'Content-Type':'image/jpeg','X-Frame-Metadata':json.dumps(header),
                     'X-Capture-Source':'synthetic_fixture'})
        with urllib.request.urlopen(request,timeout=3) as response:
            state = json.load(response)
        stats = state['tracking']['last_transport']
        assert stats['kind'] == 'roi' and stats['payload_bytes'] == len(jpg)
        assert stats['decode_ms'] >= 0 and stats['acquisition_age_s'] >= .005
        assert 'overlay_b64' not in state
        header['context_id'] = 'old'
        request.headers['X-frame-metadata'] = json.dumps(header)
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request,timeout=3)
        assert error.value.code == 409
        assert json.loads(error.value.read())['request_full_frame']


@pytest.mark.parametrize('changes', [{'window_px':0}, {'window_px':True},
    {'full_refresh_ms':-1}, {'full_refresh_ms':1.5}, {'preview_period_s':float('nan')}])
def test_invalid_roi_configuration(changes):
    with pytest.raises(ValueError):
        RoiTrackingConfig(**changes)


def test_global_only_on_fallback_can_be_selected_and_logged():
    session = HilSession(MAZE, HardwareConfig(mode='mock'), planner='bfs',
                         roi_config=RoiTrackingConfig(full_refresh_ms=0))
    assert session.status()['tracking']['full_refresh_ms'] == 0
    assert session.export_telemetry()['roi_protocol']['full_refresh_ms'] == 0


@pytest.mark.parametrize('size', [(1920, 1080), (1080, 1920)])
def test_portrait_and_landscape_native_camera_coordinates(size):
    board, cal = render_calibrated_scene(MAZE, robot_world_pose=(.625, .875, .4))
    width, height = size
    ox, oy = (width-800)//2, (height-800)//2
    full = np.full((height, width, 3), 245, np.uint8)
    full[oy:oy+800, ox:ox+800] = board
    cal = replace(cal, image_width=width, image_height=height,
                  corners_uv=tuple((u+ox, v+oy) for u, v in cal.corners_uv))
    marker = detect_all_aruco(full)[7]
    roi = robot_roi(marker, size); roi['context_id'] = 'fixture'
    crop, meta = crop_packet(full, roi)
    session = HilSession(MAZE, HardwareConfig(mode='mock'), planner='bfs')
    nav = ClosedLoopNavigator(MAZE, cal, session.transport, planner='bfs')
    tel, _ = nav.process_frame(crop, frame_geometry=meta.geometry, auto_actuate=False)
    assert math.hypot(tel.x_m-.625, tel.y_m-.875) < .006


def test_roi_resolution_change_stops_instead_of_reusing_wrong_homography():
    session, frame = ready_session()
    crop, meta = crop_packet(frame, session.status()['tracking']['roi'])
    with pytest.raises(ValueError, match='dimensions'):
        session.process_frame_bgr(crop, frame_metadata=FrameMetadata(
            FrameGeometry(1920, 1080, meta.geometry.x, meta.geometry.y), meta.context_id))
    assert not session.auto_mode
    assert session.transport.history[-1] == Command.STOP


@pytest.mark.parametrize('metadata', [[], {'full_width':800.5,'full_height':800},
    {'full_width':800,'full_height':800,'acquisition_age_ms':float('nan')},
    {'full_width':800,'full_height':800,'frame_id':True}])
def test_invalid_frame_metadata_is_rejected(metadata):
    with pytest.raises(ValueError):
        FrameMetadata.from_header(json.dumps(metadata), np.zeros((320,320,3), np.uint8))


def test_roi_translation_preserves_perspective_homography():
    frame, cal = render_calibrated_scene(MAZE, robot_world_pose=(.625,.875,.7),
        perspective_shift=((20,10),(-20,25),(-10,-15),(15,-25)))
    roi = robot_roi(detect_all_aruco(frame)[7], (800,800));roi['context_id']='fixture'
    crop, meta = crop_packet(frame, roi)
    session = HilSession(MAZE, HardwareConfig(mode='mock'), planner='bfs')
    nav = ClosedLoopNavigator(MAZE, cal, session.transport, planner='bfs')
    tel, _ = nav.process_frame(crop, frame_geometry=meta.geometry, auto_actuate=False)
    assert math.hypot(tel.x_m-.625, tel.y_m-.875) < .01
