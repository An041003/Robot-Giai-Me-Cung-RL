"""Interactive module-level test benches. Start: streamlit run src/maze_robot/app/dashboard.py."""
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

# The app must also run directly from the repo without an editable pip install.
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from maze_robot.app.experiments import evaluate_policy, rows_to_csv, run_experiment
from maze_robot.app.workbench import render_workbench
from maze_robot.control.proportional import Pose2D, decide_control
from maze_robot.core.maze import Action, MazeMap
from maze_robot.hardware.transport import MockTransport
from maze_robot.integration.mock_loop import run_mock_closed_loop
from maze_robot.planning.astar import astar_path
from maze_robot.planning.bfs import shortest_path
from maze_robot.rl.checkpoint import maze_id, policy_from_json, policy_to_json
from maze_robot.rl.qlearning import TrainingConfig, rollout_greedy, train_q_learning
from maze_robot.sim.generation import generate_maze, maze_to_ascii
from maze_robot.sim.gym_env import MazeEnv
from maze_robot.vision.localization import locate_aruco, make_test_aruco_frame
from maze_robot.vision.maze_reconstruction import reconstruct_walls, synthetic_maze_image

DEFAULT_MAZE = """#######
#S....#
#.###.#
#...#.#
###.#.#
#...G.#
#######"""

st.set_page_config(page_title="Maze Robot | Trung tâm dự án", page_icon="🧩", layout="wide")
with st.sidebar:
    st.markdown("## Maze Robot")
    workspace = st.radio("Không gian làm việc", ["Trung tâm dự án", "Kiểm thử module"],
                         key="workspace_view")
if workspace == "Trung tâm dự án":
    render_workbench(ROOT)
    st.stop()

st.title("🧩 Robot giải mê cung • Module Test Lab")
st.caption("Màn hình kiểm thử độc lập — mặc định dùng mô phỏng và dữ liệu synthetic, KHÔNG điều khiển robot thật")

with st.sidebar:
    st.header("Mê cung dùng chung")
    source = st.radio(
        "Nguồn bản đồ", ["ASCII", "Mê cung phức tạp 15×15", "Sinh theo seed"], key="map_source"
    )
    if source == "ASCII":
        raw_maze = st.text_area("ASCII map (# tường, . đường, S bắt đầu, G đích)",
                                value=DEFAULT_MAZE, height=190)
    elif source == "Mê cung phức tạp 15×15":
        preset_path = ROOT / "configs/mazes/complex_15x15.txt"
        raw_maze = preset_path.read_text(encoding="utf-8")
        st.caption("Mẫu 15×15 tham khảo bố cục phức tạp (`configs/mazes/complex_15x15.txt`).")
    else:
        generated_rows = st.number_input("Số hàng (lẻ)", 5, 51, 9, 2)
        generated_cols = st.number_input("Số cột (lẻ)", 5, 51, 9, 2)
        maze_seed = st.number_input("Maze seed", value=42, step=1)
    st.caption("Mỗi tab có nút Run Test riêng. DQN / YOLO / hardware thật chưa triển khai.")
try:
    maze = (MazeMap.from_ascii(raw_maze)
            if source in ("ASCII", "Mê cung phức tạp 15×15") else generate_maze(
                rows=int(generated_rows), cols=int(generated_cols), seed=int(maze_seed)))
except ValueError as exc:
    st.error(f"Bản đồ không hợp lệ: {exc}")
    st.stop()

current_map_id = maze_id(maze)
st.sidebar.caption(f"Map ID: {current_map_id[:12]}")
st.sidebar.download_button("Tải maze ASCII", maze_to_ascii(maze), "maze.txt", "text/plain")


def show_grid(path=None, *, position=None, heading=None):
    environment = MazeEnv(maze, render_mode="rgb_array", cell_size=52)
    if position is not None:
        environment.position = position
    frame = environment.render()
    if path:
        for index, (r, c) in enumerate(path):
            if (r, c) in (maze.start, maze.goal, position):
                continue
            frame[r*52+16:r*52+36, c*52+16:c*52+36] = (240, 170, 50)
    st.image(frame, caption=f"Grid {maze.rows} × {maze.cols} | S xanh lá • G đỏ • robot xanh dương • lộ trình vàng")


def path_details(route, label):
    if route is None:
        st.error(f"{label}: Không tìm được đường đến đích")
    else:
        st.success(f"{label}: {len(route)-1} bước, {len(route)} ô")
        st.code(" → ".join(map(str, route)), language="text")
        show_grid(route)


tabs = st.tabs(["M00 Core", "M01 Simulator", "M02 BFS / A*", "M03 Q-Learning", "M04 Maze Vision",
                "M05 ArUco", "M06 Controller", "M07 Integration", "M08 Benchmark", "M09 Transport"])

with tabs[0]:
    st.subheader("M00 • Core grid / map contracts")
    st.write("Kiểm tra dữ liệu lưới 4 hướng, start/goal và va tường.")
    if st.button("Run Core Contract Test", key="core_go"):
        moves = []
        for action in Action:
            next_cell, collided = maze.move(maze.start, action)
            moves.append({"action": action.name, "next_cell": list(next_cell),
                          "collided": collided})
        st.json({"rows": maze.rows, "cols": maze.cols,
                 "start": list(maze.start), "goal": list(maze.goal), "moves": moves})
        st.success("PASS: ASCII đã validate; xem danh sách legal moves")
    show_grid()


with tabs[1]:
    st.subheader("M01 • Gymnasium + Pygame Simulator")
    st.write("Thử step/reset theo giao thức Gymnasium. Màn Pygame desktop mở bằng CLI riêng.")
    action_name = st.selectbox("Hướng đi", [a.name for a in Action], key="sim_action")
    if st.session_state.get("sim_map_id") != current_map_id:
        st.session_state.sim_env = MazeEnv(maze, render_mode="rgb_array", max_steps=300)
        st.session_state.sim_env.reset(seed=42)
        st.session_state.sim_map_id = current_map_id
        st.session_state.sim_finished = False
        st.session_state.sim_output = None
    env = st.session_state.sim_env
    if st.button("Reset Simulator", key="sim_reset"):
        env.reset(seed=42)
        st.session_state.sim_finished = False
        st.session_state.sim_output = None
    if st.button("Run Simulator Test", key="sim_go",
                 disabled=st.session_state.sim_finished):
        before = env.position
        obs, reward, term, trunc, info = env.step(int(Action[action_name]))
        st.session_state.sim_finished = term or trunc
        st.session_state.sim_output = {"before": before, "after": list(map(int, obs)),
                                       "reward": reward, "terminated": term,
                                       "truncated": trunc, **info}
    if st.session_state.sim_output is not None:
        st.json(st.session_state.sim_output)
    show_grid(position=env.position)
    if st.session_state.sim_finished:
        st.info("Episode kết thúc. Nhấn Reset Simulator để chạy lại.")
    st.code("python -m maze_robot sim --human", language="bash")

with tabs[2]:
    st.subheader("M02 • Lập kế hoạch A* / BFS")
    algorithm = st.radio("Thuật toán", ["BFS", "A*"], horizontal=True)
    if st.button("Run Pathfinding Test", key="path_go"):
        path_details(shortest_path(maze) if algorithm == "BFS" else astar_path(maze), algorithm)

with tabs[3]:
    st.subheader("M03 • Q-Learning tabular — thử trên một maze cố định")
    episodes = st.slider("Training episodes", 100, 10000, 2500, 100)
    seed = st.number_input("Random seed", min_value=0, max_value=100000, value=42, step=1)
    horizon = st.number_input("Giới hạn bước/episode", 1, 10000, 300, key="rl_horizon")
    if st.button("Train & Evaluate", key="rl_go"):
        with st.spinner("Đang huấn luyện trên CPU..."):
            output = train_q_learning(maze, episodes=episodes, seed=int(seed),
                                       max_steps=int(horizon))
            st.session_state.rl_current = (current_map_id, output)
    uploaded_policy = st.file_uploader("Nạp Q-table JSON đã lưu", ["json"], key="policy_upload")
    if st.button("Load & Evaluate Policy", key="policy_load"):
        if uploaded_policy is None:
            st.error("Hãy chọn policy JSON trước khi nạp")
        else:
            try:
                saved = policy_from_json(uploaded_policy.getvalue(), expected_maze=maze)
                st.session_state.rl_current = (current_map_id, saved.training)
            except (ValueError, UnicodeError) as exc:
                st.error(str(exc))
    current_policy = st.session_state.get("rl_current")
    if current_policy is not None and current_policy[0] == current_map_id:
        output = current_policy[1]
        evaluation, route = evaluate_policy(maze, output)
        success = evaluation.success
        st.metric("Training success", f"{output.successes}/{output.episodes}")
        st.metric("Greedy evaluation", "PASS" if success else "FAIL")
        st.json(asdict(evaluation))
        st.caption("Training success là số episode khám phá đạt đích, không phải success rate của robot thật.")
        history = pd.DataFrame([asdict(entry) for entry in output.history])
        st.line_chart(history.set_index("episode")[["reward"]].rolling(50, min_periods=1).mean())
        st.line_chart(history.set_index("episode")[["steps", "collisions"]].rolling(
            50, min_periods=1).mean())
        with st.expander("Training config và reward"):
            st.json({**asdict(output.config), "step_penalty": -1, "goal_reward": 100})
        st.download_button("Tải policy JSON", policy_to_json(maze, output),
                           f"policy-{current_map_id[:12]}.json", "application/json")
        st.download_button("Tải training CSV", rows_to_csv(history.to_dict("records")),
                           "training.csv", "text/csv")
        replay_step = (st.slider("Xem từng bước greedy", 0, len(route)-1, 0,
                                key=f"replay_{current_map_id[:12]}_{len(route)}")
                       if len(route) > 1 else 0)
        show_grid(route[:replay_step+1], position=route[replay_step])
    elif current_policy is not None:
        st.info("Bản đồ đã đổi: cần training lại hoặc nạp policy phù hợp.")
    st.caption("Một Q-table cho một maze/start/goal. Benchmark nhiều maze là training riêng từng map; chưa chứng minh generalization.")

with tabs[4]:
    st.subheader("M04 • Tái dựng ma trận tường từ ảnh (synthetic / ảnh đã hiệu chỉnh)")
    st.caption("MVP chỉ phân loại ô tối/sáng khi đã biết kích thước grid và có ảnh bird's-eye. Chưa tự suy luận start/goal.")
    upload = st.file_uploader("Ảnh BGR/RGB đã rectified (tùy chọn)", ["png", "jpg", "jpeg"], key="maze_image")
    threshold = st.slider("Threshold", 0, 255, 110)
    if st.button("Run Maze Vision Test", key="cv_maze_go"):
        frame = synthetic_maze_image(maze) if upload is None else cv2.imdecode(
            np.frombuffer(upload.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            st.error("Không đọc được ảnh")
        else:
            try:
                walls = reconstruct_walls(frame, rows=maze.rows, cols=maze.cols,
                                           threshold=threshold)
                st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="Ảnh vào")
                st.code("\n".join("".join("#" if v else "." for v in line) for line in walls))
                if upload is None:
                    st.success("PASS: đối chiếu ma trận synthetic" if walls == maze.walls
                               else "FAIL: reconstruction khác ma trận mẫu")
                else:
                    st.info("Ảnh tải lên: cần xác nhận ground truth thủ công")
            except ValueError as exc:
                st.error(str(exc))

with tabs[5]:
    st.subheader("M05 • Robot Vision — ArUco (synthetic/upload)")
    uploaded_marker = st.file_uploader("Frame ArUco (tùy chọn)", ["png", "jpg", "jpeg"], key="marker_image")
    if st.button("Run ArUco Test", key="aruco_go"):
        image = (make_test_aruco_frame() if uploaded_marker is None else cv2.imdecode(
            np.frombuffer(uploaded_marker.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR))
        if image is None:
            st.error("Không đọc được ảnh")
        else:
            pose = locate_aruco(image)
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if pose is None:
                st.error("FAIL: Không phát hiện marker — controller phải STOP")
            else:
                st.success(f"Detected marker ID={pose.marker_id}")
                st.json({"u_px": round(pose.u, 2), "v_px": round(pose.v, 2),
                         "theta_rad": round(pose.theta_rad, 3)})
                st.caption("Pixel pose chưa phải x_m/y_m; cần homography/calibration để chạy robot thật.")

with tabs[6]:
    st.subheader("M06 • Controller — xem lệnh an toàn trên MockTransport")
    c1, c2, c3 = st.columns(3)
    with c1:
        x_m = st.number_input("Robot x (m)", value=0.0, step=0.5)
        y_m = st.number_input("Robot y (m)", value=0.0, step=0.5)
    with c2:
        deg = st.slider("Robot heading (độ)", -180, 180, 0)
        pose_age = st.slider("Pose age (giây)", 0.0, 2.0, 0.0, 0.1)
    with c3:
        target_x = st.number_input("Target x (m)", value=1.0, step=0.5)
        target_y = st.number_input("Target y (m)", value=0.0, step=0.5)
    if st.button("Run Controller Test", key="control_go"):
        decision = decide_control(Pose2D(x_m, y_m, np.deg2rad(deg), pose_age),
                                  (target_x, target_y))
        transport = MockTransport()
        transport.send(decision.command)
        st.json({"command": decision.command.value, "reason": decision.reason,
                 "distance_m": round(decision.distance_m, 3),
                 "heading_error_rad": round(decision.heading_error_rad, 3),
                 "transport": "MockTransport", "commands": [c.value for c in transport.history]})
        if decision.reason == "pose_stale":
            st.warning("Safe STOP vì pose quá cũ")

with tabs[7]:
    st.subheader("M07 • Ghép thử RL/BFS → Controller → MockRobot")
    policy = st.radio("Nguồn route", ["BFS", "Q-Learning"], horizontal=True)
    cell_size = st.number_input("Kích thước ô mô phỏng (m)", 0.01, 2.0, 0.1, 0.01)
    command_budget = st.number_input("Ngân sách lệnh", 1, 10000, 500)
    stale_pose = st.checkbox("Giả lập pose quá cũ → STOP")
    if st.button("Run Integration Test", key="integration_go"):
        route = shortest_path(maze)
        if policy == "Q-Learning":
            current_policy = st.session_state.get("rl_current")
            if current_policy is None or current_policy[0] != current_map_id:
                route = None
                st.info("Train hoặc nạp policy cho maze này ở M03 trước.")
            else:
                trained = current_policy[1]
                route, success = rollout_greedy(maze, trained.q_values,
                                                max_steps=trained.config.max_steps)
                if not success:
                    route = None
        if route is None:
            st.error("Không có route hợp lệ để tích hợp")
        else:
            result = run_mock_closed_loop(maze, route, cell_size_m=float(cell_size),
                                          max_commands=int(command_budget),
                                          force_stale_pose=stale_pose)
            st.metric("Closed-loop mock", "PASS" if result.success else "FAIL")
            st.write("Reason:", result.reason)
            st.write("Issued commands:", len(result.commands))
            st.code(" → ".join(command.value for command in result.commands))
            show_grid(list(result.visited))
        st.caption("Robot giả lập di chuyển lý tưởng theo từng ô; chưa phải kiểm chứng camera feedback vật lý.")

with tabs[8]:
    st.subheader("M08 • Benchmark & các thành phần mở rộng")
    benchmark_seeds = st.text_input("Training seeds (phân cách bằng dấu phẩy)", "7,42,123")
    benchmark_episodes = st.number_input("Benchmark episodes", 1, 10000, 2500)
    benchmark_horizon = st.number_input("Giới hạn bước chung BFS/A*/RL", 1, 10000, 300)
    if st.button("Run Benchmark", key="benchmark_go"):
        try:
            seeds = [int(value.strip()) for value in benchmark_seeds.split(",")]
            if len(set(seeds)) != len(seeds):
                raise ValueError("Seeds không được trùng nhau")
            rows = []
            with st.spinner("Benchmark fixed maze với nhiều training seed..."):
                for benchmark_seed in seeds:
                    config = TrainingConfig(episodes=int(benchmark_episodes), seed=benchmark_seed,
                                            max_steps=int(benchmark_horizon))
                    experiment = run_experiment(maze, config)
                    rows.extend(asdict(row) for row in experiment.evaluations)
            st.session_state.benchmark_current = (current_map_id, rows)
        except ValueError as exc:
            st.error(str(exc))
    current_benchmark = st.session_state.get("benchmark_current")
    if current_benchmark is not None and current_benchmark[0] == current_map_id:
        rows = current_benchmark[1]
        frame = pd.DataFrame(rows)
        st.dataframe(frame, hide_index=True)
        st.dataframe(frame.groupby("algorithm")["success"].agg(["count", "mean"]))
        st.download_button("Tải benchmark CSV", rows_to_csv(rows), "benchmark.csv", "text/csv")
    st.caption("CLI benchmark --config configs/simulation.json chạy nhiều maze × nhiều seed và lưu đầy đủ policy/log. Các bảng này chỉ đo mô phỏng.")
    st.info("DQN (M03 extension), YOLO (M05 extension), Serial/Wi-Fi và Sim-to-Real benchmark: chưa triển khai; cần nhiệm vụ, dữ liệu và thiết bị riêng.")
    st.caption("Mỗi module cần đồng thời có code, test tự động, test screen và biên bản nghiệm thu. Xem docs/TEST_MATRIX.md.")

with tabs[9]:
    st.subheader("M09 • RobotTransport (Mock ONLY)")
    st.warning("Không mở Serial/Wi-Fi và không gửi command tới động cơ thật.")
    from maze_robot.control.proportional import Command
    test_commands = st.multiselect("Lệnh muốn thử", [cmd.value for cmd in Command],
                                    default=["LEFT", "FORWARD", "STOP"])
    if st.button("Run Transport Mock Test", key="transport_go"):
        fake_link = MockTransport()
        for name in test_commands:
            fake_link.send(Command(name))
        fake_link.stop()
        st.json({"mode": "MOCK", "dispatched": [cmd.value for cmd in fake_link.history],
                 "final_command": fake_link.history[-1].value, "hardware_connected": False})
        st.success("PASS: command log ghi nhận và kết thúc bằng STOP (mock)")
