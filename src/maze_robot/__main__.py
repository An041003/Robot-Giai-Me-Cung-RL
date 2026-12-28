"""CLI entrypoint: demo, simulator and dependency doctor; never drives real hardware."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

from maze_robot.app.experiments import (
    evaluate_policy,
    rows_to_csv,
    run_experiment,
    write_experiment,
)
from maze_robot.core.maze import MazeMap
from maze_robot.planning.bfs import shortest_path
from maze_robot.rl.checkpoint import load_policy, save_policy
from maze_robot.rl.qlearning import TrainingConfig, rollout_greedy, train_q_learning
from maze_robot.sim.generation import generate_maze, maze_to_ascii

DEMO_MAZE = """#######
#S....#
#.###.#
#...#.#
###.#.#
#...G.#
#######"""


def demo(args: argparse.Namespace) -> None:
    maze = MazeMap.from_ascii(DEMO_MAZE)
    reference = shortest_path(maze)
    if reference is None:
        raise RuntimeError("Demo maze unexpectedly unsolvable")
    trained = train_q_learning(maze, episodes=args.episodes, seed=args.seed,
                               max_steps=args.max_steps)
    route, success = rollout_greedy(maze, trained.q_values, max_steps=args.max_steps)
    result = {
        "mode": "offline_demo_only", "maze_rows": maze.rows, "maze_cols": maze.cols,
        "bfs_steps": len(reference)-1, "q_learning_episodes": trained.episodes,
        "q_learning_training_successes": trained.successes,
        "q_learning_greedy_success": success,
        "q_learning_greedy_steps": len(route)-1,
        "path_efficiency": round((len(reference)-1)/(len(route)-1), 4)
        if success and len(route)>1 else None,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("[Offline demo] Camera/robot thật chưa được triển khai")
        for key, value in result.items():
            print(f"{key}: {value}")


def doctor(_: argparse.Namespace) -> None:
    packages = {"gymnasium": "gymnasium", "pygame": "pygame", "cv2": "opencv-contrib-python (cv2)",
                "numpy": "numpy", "streamlit": "streamlit", "serial": "pyserial",
                "pandas": "pandas", "matplotlib": "matplotlib", "PIL": "Pillow", "pytest": "pytest"}
    missing = []
    for module, label in packages.items():
        try:
            imported = importlib.import_module(module)
            version = getattr(imported, "__version__", "installed")
            print(f"[OK] {label}: {version}")
            if module == "cv2" and not hasattr(imported, "aruco"):
                missing.append("OpenCV aruco contrib module")
        except ImportError:
            missing.append(label)
            print(f"[MISSING] {label}")
    if missing:
        raise SystemExit("Required packages missing: " + ", ".join(missing))
    print("[OK] Simulator + dashboard + CV dependencies are importable.")


def simulator(args: argparse.Namespace) -> None:
    from maze_robot.sim.gym_env import MazeEnv

    saved = load_policy(args.policy) if args.policy else None
    maze = saved.maze if saved is not None else read_maze(args.maze)
    if saved is not None and args.maze:
        load_policy(args.policy, expected_maze=read_maze(args.maze))
    if args.human and not os.environ.get("DISPLAY") and os.name != "nt" and sys.platform != "darwin":
        print("DISPLAY unavailable; headless systems: use 'python -m maze_robot sim' (RGB array).")
        raise SystemExit(2)
    horizon = (args.max_steps if args.max_steps is not None
               else saved.training.config.max_steps if saved else 100)
    env = MazeEnv(maze, max_steps=horizon,
                  render_mode="human" if args.human else "rgb_array",
                  wall_penalty=saved.training.config.wall_penalty if saved else -5.0)
    try:
        observation, _ = env.reset(seed=42)
        path = (rollout_greedy(maze, saved.training.q_values, max_steps=horizon)[0]
                if saved is not None else shortest_path(maze))
        if path is None:
            raise RuntimeError("No demo path")
        differences = {(-1, 0): 0, (1, 0): 1, (0, -1): 2, (0, 1): 3}
        reward = 0.0
        terminated = maze.start == maze.goal
        for before, after in pairwise(path):
            delta = (after[0]-before[0], after[1]-before[1])
            action = (max(range(4), key=lambda a: saved.training.q_values.get(
                (before, a), 0.0)) if delta == (0, 0) else differences[delta])
            observation, reward, terminated, truncated, _ = env.step(action)
            if args.human:
                import time
                time.sleep(0.25)
            if terminated or truncated:
                break
        array = env.render()
        print(f"Simulator: policy={'Q-Learning' if saved else 'BFS'}, shape={array.shape}, "
              f"final={observation.tolist()}, reward={reward}, success={terminated}")
    except KeyboardInterrupt:
        print("Simulator closed")
    finally:
        env.close()


def read_maze(path: str | None) -> MazeMap:
    return MazeMap.from_ascii(Path(path).read_text(encoding="utf-8") if path else DEMO_MAZE)


def generate(args: argparse.Namespace) -> None:
    maze = generate_maze(rows=args.rows, cols=args.cols, seed=args.seed)
    text = maze_to_ascii(maze)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)


def train(args: argparse.Namespace) -> None:
    maze = read_maze(args.maze)
    config = TrainingConfig(
        episodes=args.episodes,
        seed=args.seed,
        max_steps=args.max_steps,
        exploring_starts=bool(getattr(args, "exploring_starts", False)),
    )
    experiment = run_experiment(maze, config)
    if experiment.training is None:
        raise ValueError("Maze has no path; training skipped")
    report_dir = write_experiment(args.output, maze, experiment)
    save_policy(args.policy, maze, experiment.training)
    print(json.dumps({"policy": str(args.policy), "report_dir": str(report_dir),
                      "evaluation": asdict(experiment.evaluations[-1])}, indent=2))


def evaluate(args: argparse.Namespace) -> None:
    saved = load_policy(args.policy,
                        expected_maze=read_maze(args.maze) if args.maze else None)
    result, route = evaluate_policy(saved.maze, saved.training, max_steps=args.max_steps)
    print(json.dumps({"mode": "simulation", "evaluation": asdict(result), "route": route},
                     indent=2))


def benchmark(args: argparse.Namespace) -> None:
    data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    config = TrainingConfig(**data["training"])
    maze_seeds = data["maze_seeds"]
    training_seeds = data["training_seeds"]
    for seeds in (maze_seeds, training_seeds):
        if not isinstance(seeds, list) or not seeds or any(type(v) is not int for v in seeds):
            raise ValueError("Benchmark seeds must be non-empty integer lists")
        if len(set(seeds)) != len(seeds):
            raise ValueError("Benchmark seeds must be unique")
    # Validate dimensions/configuration before creating any output directories.
    mazes = [(seed, generate_maze(**data["maze"], seed=seed)) for seed in maze_seeds]
    destination = Path(args.output) / ("batch-" + uuid4().hex)
    destination.mkdir(parents=True, exist_ok=False)
    rows = []
    for maze_seed, maze in mazes:
        for seed in training_seeds:
            experiment = run_experiment(maze, replace(config, seed=seed))
            run_dir = write_experiment(destination, maze, experiment)
            rows.extend({"run_id": run_dir.name, "maze_seed": maze_seed, **asdict(row)}
                        for row in experiment.evaluations)
    (destination / "summary.csv").write_text(rows_to_csv(rows), encoding="utf-8")
    (destination / "config.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    aggregate = []
    for name in ("BFS", "A*", "Q-Learning"):
        group = [row for row in rows if row["algorithm"] == name]
        aggregate.append({"algorithm": name, "runs": len(group),
                          "successes": sum(row["success"] for row in group),
                          "success_rate": sum(row["success"] for row in group) / len(group)})
    (destination / "aggregate.csv").write_text(rows_to_csv(aggregate), encoding="utf-8")
    print(json.dumps({"scope": "fixed_maze_retraining", "output": str(destination),
                      "results": aggregate}, indent=2))


def arena_cmd(args: argparse.Namespace) -> None:
    from maze_robot.integration.virtual_arena import (
        ArenaDisplayConfig,
        run_virtual_arena_window,
    )
    from maze_robot.sim.kinematics import KinematicConfig

    if args.maze:
        maze = read_maze(args.maze)
    elif args.seed is not None:
        maze = generate_maze(rows=args.rows, cols=args.cols, seed=args.seed)
    else:
        maze = MazeMap.from_ascii("#####\n#S..#\n#.#.#\n#..G#\n#####")
    kcfg = KinematicConfig(
        cell_size_m=args.cell_size,
        linear_noise_std=args.noise,
        angular_noise_std=args.noise,
        heading_drift_rad_per_m=args.drift,
    )
    marker_pixels = getattr(args, "robot_marker_pixels", 52)
    if not 16 <= marker_pixels <= 512:
        raise ValueError("robot-marker-pixels must be between 16 and 512")
    dcfg = ArenaDisplayConfig(
        cell_pixels=args.cell_pixels,
        robot_marker_px=marker_pixels,
        corner_marker_px=getattr(args, "corner_marker_pixels", 72),
        border_pixels=getattr(args, "border_pixels", 160),
        board_margin_m=getattr(args, "board_margin", None),
    )
    print(
        f"[Virtual Robot Arena] Maze {maze.rows}x{maze.cols} | "
        f"HTTP http://{args.host}:{args.port} | [SPACE]Stop [D]Disturb [R]Reset [Q]Quit"
    )
    run_virtual_arena_window(
        maze,
        host=args.host,
        port=args.port,
        kinematic_config=kcfg,
        display_config=dcfg,
    )


def hil_server_cmd(args: argparse.Namespace) -> None:
    import time

    from maze_robot.app.phone_hil_server import (
        HilSession,
        PhoneHilServer,
        detect_lan_ip,
        ensure_self_signed_cert,
    )
    from maze_robot.hardware.transports import load_hardware_config
    from maze_robot.vision.roi import RoiTrackingConfig

    saved = load_policy(
        args.policy, expected_maze=read_maze(args.maze) if args.maze else None,
    ) if args.policy else None
    if saved is not None:
        maze = saved.maze
        q_values = saved.training.q_values
    elif args.maze:
        maze = read_maze(args.maze)
        q_values = None
    elif args.seed is not None:
        maze = generate_maze(rows=args.rows, cols=args.cols, seed=args.seed)
        q_values = None
    else:
        maze = MazeMap.from_ascii("#####\n#S..#\n#.#.#\n#..G#\n#####")
        q_values = None

    hw_cfg = load_hardware_config(args.hardware)
    control_config = None
    if args.eval_config:
        from maze_robot.app.hil_eval import read_eval_config
        from maze_robot.integration.closed_loop import ClosedLoopConfig
        protocol = read_eval_config(args.eval_config)
        if protocol["kinematics"]["cell_size_m"] != args.cell_size:
            raise ValueError("--cell-size must match the experiment protocol")
        control_config = ClosedLoopConfig(**protocol["control"])
    session = HilSession(
        maze,
        hw_cfg,
        cell_size_m=args.cell_size,
        board_margin_m=args.board_margin,
        marker_height_m=args.marker_height,
        camera_height_m=args.camera_height,
        planner=args.planner,
        q_values=q_values,
        closed_loop_config=control_config,
        roi_config=RoiTrackingConfig(window_px=getattr(args, "roi_size", 320),
            full_refresh_ms=getattr(args, "roi_full_refresh_ms", 2000)),
    )
    lan_ip = detect_lan_ip()
    cert_pair = (
        ensure_self_signed_cert(Path("artifacts/hil_tls"), lan_ip=lan_ip)
        if args.https
        else None
    )
    if args.https and cert_pair is None:
        print("[WARN] Không tìm thấy openssl để tạo HTTPS tự ký; chuyển sang HTTP thường.")
    with PhoneHilServer(session, host=args.host, port=args.port, cert_pair=cert_pair) as server:
        print(f"[Phone HIL Server] Local:  {server.url(host_override='127.0.0.1')}")
        print(f"[Phone HIL Server] Phone:  {server.url(host_override=lan_ip)}")
        print(f"[Phone HIL Server] Target: {hw_cfg.mode} ({hw_cfg.endpoint_url})")
        if args.camera:
            session.start_ip_camera(args.camera)
            print(f"[Phone HIL Server] Connected camera source: {args.camera}")
        print("Nhấn Ctrl+C để dừng (tự động phát STOP khẩn cấp).")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\n[Phone HIL Server] Đã dừng an toàn.")


def eval_suite_cmd(args: argparse.Namespace) -> None:
    from maze_robot.app.hil_eval import (
        read_eval_config,
        render_eval_figures,
        run_eval_suite,
        verify_reproduction,
    )
    if args.figures_only:
        render_eval_figures(args.output)
        print(f"Regenerated 4 figures from CSV: {args.output}")
        return
    destination = run_eval_suite(args.output, read_eval_config(args.config), progress=print)
    if args.verify_against:
        result = verify_reproduction(args.verify_against, destination)
        (destination / "reproduction.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
    print(f"Evaluation artifacts: {destination}")


def eval_real_cmd(args: argparse.Namespace) -> None:
    from maze_robot.app.hil_eval import summarize_hil_or_real_logs
    result = summarize_hil_or_real_logs(args.logs, args.sim_summary, args.output)
    print(json.dumps({"status": result["status"], "measured_runs": len(result["rows"]),
                      "comparable_groups": len(result["gaps"]), "issues": result["issues"],
                      "output": args.output}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Maze robot modular scaffold")
    sub = parser.add_subparsers(dest="command", required=True)
    demo_parser = sub.add_parser("demo", help="Stdlib BFS/Q-learning")
    demo_parser.add_argument("--episodes", type=int, default=2500)
    demo_parser.add_argument("--seed", type=int, default=42)
    demo_parser.add_argument("--max-steps", type=int, default=100)
    demo_parser.add_argument("--json", action="store_true")
    sub.add_parser("doctor", help="Check simulator/dashboard dependencies")
    sim_parser = sub.add_parser("sim", help="Run Gymnasium simulator (Pygame optional)")
    sim_parser.add_argument("--human", action="store_true", help="Open desktop Pygame GUI")
    sim_parser.add_argument("--maze", help="ASCII maze file (default: demo)")
    sim_parser.add_argument("--policy", help="Replay saved Q-learning policy; no retraining")
    sim_parser.add_argument("--max-steps", type=int)
    generate_parser = sub.add_parser("generate", help="Generate a reproducible connected maze")
    generate_parser.add_argument("--rows", type=int, default=9)
    generate_parser.add_argument("--cols", type=int, default=9)
    generate_parser.add_argument("--seed", type=int, default=42)
    generate_parser.add_argument("--output", help="Write ASCII maze to this file")
    train_parser = sub.add_parser("train", help="Train, save policy and export experiment logs")
    train_parser.add_argument("--maze", help="ASCII maze file (default: demo)")
    train_parser.add_argument("--episodes", type=int, default=2500)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--max-steps", type=int, default=100)
    train_parser.add_argument("--exploring-starts", action="store_true",
                              help="Start half of episodes from random free cells for 100% map coverage")
    train_parser.add_argument("--policy", default="artifacts/policies/demo.json")
    train_parser.add_argument("--output", default="artifacts/experiments")
    eval_parser = sub.add_parser("evaluate", help="Evaluate a saved policy without training")
    eval_parser.add_argument("--policy", required=True)
    eval_parser.add_argument("--maze", help="Optional ASCII map compatibility check")
    eval_parser.add_argument("--max-steps", type=int)
    bench_parser = sub.add_parser("benchmark", help="Run fixed-maze experiments over map/seed sets")
    bench_parser.add_argument("--config", default="configs/simulation.json")
    bench_parser.add_argument("--output", default="artifacts/experiments")
    arena_parser = sub.add_parser("arena", help="Launch PC-screen Virtual Robot Arena (ArUco HIL)")
    arena_parser.add_argument("--maze", help="ASCII maze file (default: 5x5 HIL maze)")
    arena_parser.add_argument("--rows", type=int, default=5)
    arena_parser.add_argument("--cols", type=int, default=5)
    arena_parser.add_argument("--seed", type=int)
    arena_parser.add_argument("--cell-size", type=float, default=0.25)
    arena_parser.add_argument("--cell-pixels", type=int, default=96)
    arena_parser.add_argument("--robot-marker-pixels", type=int, default=52,
                              help="Robot ArUco size on screen; use 72 for phone-camera demos")
    arena_parser.add_argument("--corner-marker-pixels", type=int, default=72,
                              help="Corner ArUco size on screen")
    arena_parser.add_argument("--border-pixels", type=int, default=160,
                              help="Outer border around the maze grid in pixels")
    arena_parser.add_argument("--board-margin", type=float, default=None,
                              help="Outward corner-marker center offset in meters")
    arena_parser.add_argument("--noise", type=float, default=0.0, help="Wheel slip noise std")
    arena_parser.add_argument("--drift", type=float, default=0.0, help="Heading drift rad/m")
    arena_parser.add_argument("--host", default="127.0.0.1")
    arena_parser.add_argument("--port", type=int, default=8765)
    hil_parser = sub.add_parser("hil-server", help="Launch Phone Camera HIL web server (PA3)")
    hil_parser.add_argument("--hardware", default="configs/hardware.json")
    hil_parser.add_argument("--maze", help="ASCII maze file (default: 5x5 HIL maze)")
    hil_parser.add_argument("--policy", help="Saved Q-learning policy JSON")
    hil_parser.add_argument("--eval-config", help="Use the same control parameters as the simulation protocol")
    hil_parser.add_argument("--rows", type=int, default=5)
    hil_parser.add_argument("--cols", type=int, default=5)
    hil_parser.add_argument("--seed", type=int)
    hil_parser.add_argument("--cell-size", type=float, default=0.25)
    hil_parser.add_argument("--board-margin", type=float, help="Measured outward corner-marker center offset in meters")
    hil_parser.add_argument("--marker-height", type=float, default=0.0,
                            help="Robot marker height in meters; 0 disables parallax compensation")
    hil_parser.add_argument("--camera-height", type=float,
                            help="Overhead camera height in meters, greater than marker height")
    hil_parser.add_argument("--planner", choices=("qlearning", "bfs", "astar"), default="qlearning")
    hil_parser.add_argument("--camera", help="Optional fallback IP Webcam URL or webcam index")
    hil_parser.add_argument("--host", default="0.0.0.0")
    hil_parser.add_argument("--port", type=int, default=8443)
    hil_parser.add_argument("--https", action="store_true", help="Serve self-signed HTTPS for phone")
    hil_parser.add_argument("--roi-size", type=int, default=320)
    hil_parser.add_argument("--roi-full-refresh-ms", type=int, default=2000,
                            help="Periodic full camera frame; 0 means only initialization/fallback")
    suite_parser = sub.add_parser("eval-suite", help="Part A algorithms/control/ArUco evaluation")
    suite_parser.add_argument("--config", default="configs/evaluation.json")
    suite_parser.add_argument("--output", default="artifacts/thesis_eval")
    suite_parser.add_argument("--figures-only", action="store_true", help="Plot existing CSV without rerunning experiments")
    suite_parser.add_argument("--verify-against", help="Compare scientific metrics with an earlier suite directory")
    real_parser = sub.add_parser("eval-real", help="Validate HIL/robot logs and compute matched Sim-to-Real gaps")
    real_parser.add_argument("--logs", required=True)
    real_parser.add_argument("--sim-summary", default="artifacts/thesis_eval/open_vs_closed_summary.json")
    real_parser.add_argument("--output", default="artifacts/sim_to_real")
    args = parser.parse_args()
    try:
        {"demo": demo, "doctor": doctor, "sim": simulator, "generate": generate,
         "train": train, "evaluate": evaluate, "benchmark": benchmark,
         "arena": arena_cmd, "hil-server": hil_server_cmd,
         "eval-suite": eval_suite_cmd, "eval-real": eval_real_cmd}[args.command](args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
