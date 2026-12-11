"""STOP must execute before an HTTP body is received/parsed, on isolated mocks."""
import socket
import time

import pytest

from maze_robot.app.phone_hil_server import HilSession, PhoneHilServer
from maze_robot.core.maze import MazeMap
from maze_robot.hardware.transports import HardwareConfig
from maze_robot.integration.virtual_arena import VirtualArenaEngine, VirtualArenaHttpServer


@pytest.mark.parametrize('target', ['arena', 'hil'])
def test_stop_precedes_wait_for_body_and_malformed_json_is_ignored(target):
    maze = MazeMap.from_ascii('#####\n#S..#\n###.#\n#..G#\n#####')
    if target == 'arena':
        engine = VirtualArenaEngine(maze)
        engine.apply_command_payload({'cmd':'FORWARD','speed':.4,'duration_ms':300})
        server = VirtualArenaHttpServer(engine, port=0)
        path = '/stop'
        stopped = lambda: engine.state_dict()['active_command'] == 'STOP'
    else:
        session = HilSession(maze, HardwareConfig(mode='mock'), planner='bfs')
        server = PhoneHilServer(session, host='127.0.0.1', port=0)
        path = '/api/emergency_stop'
        stopped = lambda: len(session.transport.history) > 0
    with server:
        port = server.port
        with socket.create_connection(('127.0.0.1', port), timeout=2) as client:
            headers = f'POST {path} HTTP/1.0\r\nHost: localhost\r\nContent-Length: 8\r\n\r\n'
            client.sendall(headers.encode())
            deadline = time.monotonic()+1
            while not stopped() and time.monotonic() < deadline:
                time.sleep(.001)
            assert stopped(), 'STOP must not wait for request body'
            client.sendall(b'not-json')
            response = client.recv(4096)
            assert b'200 OK' in response
