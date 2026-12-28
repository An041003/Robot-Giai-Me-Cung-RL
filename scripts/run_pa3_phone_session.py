"""HTTPS-only PA3 phone session with durable logs; never opens physical transport.

Run from the project root with its virtualenv and PYTHONPATH=src. A stop.request
file in --output stops the server gracefully, sends STOP and flushes telemetry.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import logging
import ssl
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from maze_robot.app.hil_eval import read_eval_config
from maze_robot.app.phone_hil_server import HilSession, PhoneHilServer, ensure_self_signed_cert
from maze_robot.core.maze import MazeMap
from maze_robot.hardware.transports import HardwareConfig
from maze_robot.integration.closed_loop import ClosedLoopConfig
from maze_robot.rl.checkpoint import load_policy
from maze_robot.vision.roi import RoiTrackingConfig

logger = logging.getLogger(__name__)


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def persist_session(session: HilSession, output: Path) -> None:
    """Keep setup status separate from actual AUTO trials consumed by eval-real."""
    status = session.status()
    write_json(output / "status.json", {"observed_at": datetime.now(UTC).isoformat(), **status})
    payload = session.export_telemetry()
    runs = [*payload.pop("archived_runs", []), payload]
    for run in runs:
        if run.get("started_at") is not None:
            trials = output / "trials"
            trials.mkdir(exist_ok=True)
            write_json(trials / f"{run['run_id']}.json", run)
    if payload.get("calibration") is not None:
        write_json(output / "calibration.json", payload["calibration"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lan-ip", required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--policy", type=Path,
                        help="Saved Q-Learning policy (default: control_policy_5.json)")
    source.add_argument("--maze", type=Path, help="ASCII maze for a BFS/A* camera test")
    parser.add_argument("--planner", choices=("qlearning", "bfs", "astar"),
                        help="Defaults to qlearning for a policy, bfs for --maze")
    parser.add_argument("--eval-config", type=Path, default=Path("configs/evaluation.json"))
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--arena-port", type=int, default=8765)
    parser.add_argument("--roi-size", type=int, default=320)
    parser.add_argument("--roi-full-refresh-ms", type=int, default=2000)
    parser.add_argument("--board-margin", type=float, default=None,
                        help="Outward corner-marker center offset in meters")
    args = parser.parse_args()
    address = ipaddress.IPv4Address(args.lan_ip)
    if not address.is_private or address.is_loopback:
        raise ValueError("Use the PC's private LAN IPv4 address")
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop_request = args.output / "stop.request"
    if stop_request.exists():
        raise ValueError("Session already stopped; use a new output directory")
    if args.maze is not None:
        planner = args.planner or "bfs"
        if planner == "qlearning":
            parser.error("--maze requires bfs/astar; use --policy for trained Q-Learning")
        maze = MazeMap.from_ascii(args.maze.read_text(encoding="utf-8"))
        q_values = None
        navigation_source = {"maze": str(args.maze),
                             "maze_sha256": hashlib.sha256(args.maze.read_bytes()).hexdigest()}
    else:
        planner = args.planner or "qlearning"
        if planner != "qlearning":
            parser.error("Use --maze for a BFS/A* camera test")
        policy = args.policy or Path("artifacts/thesis_eval/control_policy_5.json")
        saved = load_policy(policy)
        maze, q_values = saved.maze, saved.training.q_values
        navigation_source = {"policy": str(policy),
                             "policy_sha256": hashlib.sha256(policy.read_bytes()).hexdigest()}
    protocol = read_eval_config(args.eval_config)
    roi_config = RoiTrackingConfig(window_px=args.roi_size,
                                   full_refresh_ms=args.roi_full_refresh_ms)
    hardware = HardwareConfig(mode="virtual_arena",
                              endpoint_url=f"http://127.0.0.1:{args.arena_port}",
                              hardware_enabled=False)
    # A fresh per-session directory avoids stale IP SANs/certificates from old LANs.
    cert_pair = ensure_self_signed_cert(args.output / "tls", lan_ip=str(address))
    if cert_pair is None:
        raise RuntimeError("HTTPS certificate creation failed; refusing HTTP fallback")
    context = ssl.create_default_context(cafile=str(cert_pair[0]))
    der = ssl.PEM_cert_to_DER_cert(cert_pair[0].read_text(encoding="ascii"))
    provenance = {
        "created_at": datetime.now(UTC).isoformat(),
        "mode": "phone_camera_hil_virtual_arena",
        "hardware_enabled": False,
        "phone_url": f"https://{address}:{args.port}",
        "arena_url": hardware.endpoint_url,
        "planner": planner,
        **navigation_source,
        "eval_config": protocol,
        "board_margin_m": args.board_margin,
        "roi_config": {"window_px":roi_config.window_px,
                       "full_refresh_ms":roi_config.full_refresh_ms,
                       "preview_period_s":roi_config.preview_period_s},
        "certificate_sha256": hashlib.sha256(der).hexdigest(),
        "physical_robot_validation": "not_run",
        "trial_logs": "trials/*.json (only AUTO runs actually started)",
    }
    write_json(args.output / "session.json", provenance)
    session = HilSession(maze, hardware,
                         cell_size_m=protocol["kinematics"]["cell_size_m"],
                         board_margin_m=args.board_margin,
                         planner=planner, q_values=q_values,
                         closed_loop_config=ClosedLoopConfig(**protocol["control"]),
                         roi_config=roi_config)
    try:
        with PhoneHilServer(session, host=str(address), port=args.port,
                            cert_pair=cert_pair) as server:
            # Validate the actual LAN URL, SAN and chain against our specific cert.
            with urllib.request.urlopen(server.url(host_override=str(address)) + "/api/state",
                                        context=context, timeout=5) as response:
                if response.status != 200:
                    raise RuntimeError("HTTPS preflight failed")
            logger.info("READY %s; virtual transport only; no camera frames injected",
                        server.url(host_override=str(address)))
            while not stop_request.exists():
                persist_session(session, args.output)
                time.sleep(0.5)
    finally:
        session.emergency_stop()
        persist_session(session, args.output)
        logger.info("STOP sent; telemetry flushed")


if __name__ == "__main__":
    main()
