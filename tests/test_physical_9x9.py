"""Offline physical-arena preparation tests. All actuation uses mock objects."""
import importlib.util
import json
import math
import time
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from maze_robot.app.hil_eval import read_eval_config
from maze_robot.app.phone_hil_server import HilSession, _recommended_qlearning_budget
from maze_robot.control.proportional import Command
from maze_robot.core.maze import Action, MazeMap
from maze_robot.hardware.transports import HardwareConfig
from maze_robot.planning.astar import astar_path
from maze_robot.planning.bfs import shortest_path
from maze_robot.rl.checkpoint import load_policy
from maze_robot.rl.qlearning import rollout_greedy
from maze_robot.vision.calibration import render_calibrated_scene

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def physical_maze():
    return MazeMap.from_ascii((ROOT / 'configs/mazes/physical_9x9.txt').read_text())


@pytest.mark.parametrize('size,budget', [(5, (1500, 150)), (6, (1500, 150)),
                                       (7, (4000, 250)), (9, (4860, 324)),
                                       (11, (6000, 484))])
def test_training_budget(size, budget):
    maze = MazeMap(tuple((False,) * size for _ in range(size)), (0, 0), (size-1, size-1))
    assert _recommended_qlearning_budget(maze) == budget


def test_physical_map_geometry_and_protocol():
    maze = physical_maze()
    assert (maze.rows, maze.cols) == (9, 9)
    assert 30 <= sum(map(sum, maze.walls)) <= 34
    assert not all(maze.walls[0]) and not all(maze.walls[-1])
    degree = [sum(not maze.move((r, c), a)[1] for a in Action)
              for r in range(9) for c in range(9) if maze.is_free((r, c))]
    assert degree.count(1) >= 3 and sum(d >= 3 for d in degree) >= 3
    path = shortest_path(maze)
    assert 18 <= len(path)-1 <= 26
    assert len(path) == len(astar_path(maze))
    config = read_eval_config(ROOT / 'configs/real_robot_9x9.json')
    assert config['kinematics']['cell_size_m'] == .25
    hw = HardwareConfig.from_dict(json.loads(
        (ROOT / 'configs/hardware_esp8266.example.json').read_text()))
    assert hw.hardware_enabled and hw.timeout_s == 2.5
    # A previously generated policy is a local artifact, not required for a clean checkout.
    policy = ROOT / 'artifacts/policies/physical_9x9.json'
    if policy.exists():
        saved = load_policy(policy, expected_maze=maze)
        route, success = rollout_greedy(maze, saved.training.q_values, max_steps=324)
        assert success and len(route) == len(path)


def test_reconstruct_9x9_trains_policy_and_propagates_heights():
    maze = physical_maze()
    frame, _ = render_calibrated_scene(maze, board_margin_m=.10, robot_world_pose=None)
    session = HilSession(maze, HardwareConfig(mode='mock'), planner='bfs',
                         board_margin_m=.10, marker_height_m=.08, camera_height_m=2.4)
    try:
        session.process_frame_bgr(frame, capture_source='synthetic_fixture')
        session.calibrate_latest()
        assert session.calibration.marker_height_m == .08
        assert session.calibration.camera_height_m == 2.4
        # Exercise set_mode's training call, then reconstruct's separate training call.
        session.set_mode(planner='qlearning')
        t = time.perf_counter()
        session.reconstruct_maze_from_latest(adaptive=False)
        elapsed = time.perf_counter() - t
        assert session.maze == maze
        route, success = rollout_greedy(maze, session.q_values, max_steps=324)
        assert success and len(route) == len(shortest_path(maze))
        print(f'9x9 reconstruction + training: {elapsed:.6f} s (PC fixture)')
        assert elapsed < 2.0
        session.set_mode(planner='bfs')
        session.reconstruct_maze_from_latest(adaptive=False)
        assert session.q_values is None
    finally:
        session.close()


def test_initial_session_training_uses_large_budget():
    maze = physical_maze()
    from maze_robot.app import phone_hil_server as hil
    original = hil.train_q_learning
    with patch.object(hil, 'train_q_learning', wraps=original) as train:
        session = HilSession(maze, HardwareConfig(mode='mock'))
    try:
        assert train.call_args.kwargs == {'episodes': 4860, 'seed': 42, 'max_steps': 324}
        assert rollout_greedy(maze, session.q_values, max_steps=324)[1]
    finally:
        session.close()


def test_speed_calculation_and_manual_confirmation_fail_safe():
    tool = script('calibrate_real_robot')
    base = read_eval_config(ROOT / 'configs/real_robot_9x9.json')['control']
    result = tool.control_from_measurements(base, distance_cm=14.625,
                                           right_degrees=78.9, left_degrees=78.9)
    assert result['linear_speed_estimate_mps'] == pytest.approx(.65)
    assert result['angular_speed_estimate_rps'] == pytest.approx(math.radians(78.9)/(.36*.45))
    assert base['linear_speed_estimate_mps'] == .65
    for bad in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError):
            tool.control_from_measurements(base, distance_cm=bad, right_degrees=90, left_degrees=90)
    transport = Mock(config=HardwareConfig(mode='mock'))
    assert not tool.measure_pulse(transport, Command.FORWARD, .5, .45,
                                  confirm=lambda _: 'NO', sleep=lambda _: None)
    transport.send_timed.assert_not_called()
    transport.send_timed.side_effect = RuntimeError('link failed')
    with pytest.raises(RuntimeError):
        tool.measure_pulse(transport, Command.FORWARD, .5, .45,
                           confirm=lambda _: 'CHAY', sleep=lambda _: None)
    transport.stop.assert_called_once()
    transport.reset_mock(side_effect=True)
    assert tool.measure_pulse(transport, Command.RIGHT, .36, .45,
                              confirm=lambda _: 'CHAY', sleep=lambda _: None)
    transport.stop.assert_called_once()


def test_print_geometry_detection_and_robot_heading(tmp_path):
    tool = script('generate_arena_mat_9x9')
    with pytest.raises(ValueError, match='2.57'):
        tool.build_arena(physical_maze(), mat_size_m=2.5)
    arena = tool.build_arena(physical_maze())
    image_path = tmp_path / 'arena.png'
    arena.save(image_path, dpi=(100, 100))
    result = tool.verify_arena(image_path, mat_size_m=2.6)
    assert result['max_grid_error_m'] < .001
    sheet = np.asarray(tool.build_robot_sheet())
    from maze_robot.vision.calibration import detect_all_aruco
    markers = detect_all_aruco(cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    assert list(markers) == [7]
    assert markers[7].pixel_pose.theta_rad == pytest.approx(0, abs=.001)


def test_exploring_starts_achieves_full_cell_coverage_on_6x9_without_breaking_default():
    from maze_robot.rl.checkpoint import policy_from_json, policy_to_json
    from maze_robot.rl.qlearning import train_q_learning

    maze = MazeMap.from_ascii((ROOT / 'configs/mazes/physical_6x9.txt').read_text(encoding='utf-8'))
    std_a = train_q_learning(maze, episodes=400, seed=42, max_steps=120)
    std_b = train_q_learning(maze, episodes=400, seed=42, max_steps=120, exploring_starts=False)
    assert std_a.q_values == std_b.q_values
    assert std_a.config.exploring_starts is False

    exp_res = train_q_learning(maze, episodes=4000, seed=42, max_steps=250, exploring_starts=True)
    assert exp_res.config.exploring_starts is True
    loaded = policy_from_json(policy_to_json(maze, exp_res), expected_maze=maze)
    assert loaded.training.config.exploring_starts is True
    free_cells = [(r, c) for r in range(maze.rows) for c in range(maze.cols) if maze.is_free((r, c))]
    for cell in free_cells:
        _, ok = rollout_greedy(MazeMap(maze.walls, start=cell, goal=maze.goal), exp_res.q_values, max_steps=250)
        assert ok, f"Exploring-starts policy failed from cell {cell}"
