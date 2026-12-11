"""Project overview, saved results and interactive experiments (M08)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from datetime import timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from maze_robot.app.experiments import (
    evaluate_policy,
    rows_to_csv,
    run_experiment,
    write_experiment,
)
from maze_robot.app.run_store import SavedRun, discover_runs, parse_seeds, read_download, read_run
from maze_robot.core.maze import MazeMap
from maze_robot.integration.mock_loop import run_mock_closed_loop
from maze_robot.rl.checkpoint import load_policy
from maze_robot.rl.qlearning import TrainingConfig
from maze_robot.sim.generation import generate_maze
from maze_robot.sim.gym_env import MazeEnv

LOCAL_TIMEZONE = timezone(timedelta(hours=7))
DEMO_MAZE = "#######\n#S....#\n#.###.#\n#...#.#\n###.#.#\n#...G.#\n#######"
COMPLEX_15X15_MAZE = (
    "###############\n"
    "#S..#...#.....#\n"
    "###.#.#.#.###.#\n"
    "#...#.#.#.#.#.#\n"
    "#.###.#.#.#...#\n"
    "#.#...#.#.#####\n"
    "#.#.###.#.....#\n"
    "#...#...###.#.#\n"
    "#.###.#...#.#.#\n"
    "#...#.#.###.#.#\n"
    "###.#.#.#...#.#\n"
    "#...#...#.###.#\n"
    "#.#######.#...#\n"
    "#.........#.#G#\n"
    "###############"
)


def load_complex_15x15_maze(root: Path) -> MazeMap:
    path = root / "configs/mazes/complex_15x15.txt"
    text = path.read_text(encoding="utf-8") if path.exists() else COMPLEX_15X15_MAZE
    return MazeMap.from_ascii(text)
STATUS_LABELS = {
    "implemented+unit-tested": "Có mã & kiểm thử",
    "ui-tested": "Đã nghiệm thu UI",
    "hardware-validated": "Đã kiểm chứng thiết bị",
    "scaffold": "Đang phát triển",
    "planned": "Chờ triển khai",
    "blocked": "Đang bị chặn",
}


def format_time(run: SavedRun) -> str:
    return run.timestamp.astimezone(LOCAL_TIMEZONE).strftime("%d/%m/%Y · %H:%M:%S")


def draw_frame(maze: MazeMap, route: list[tuple[int, int]], step: int):
    size = min(52, max(16, 600 // max(maze.rows, maze.cols)))
    env = MazeEnv(maze, render_mode="rgb_array", cell_size=size)
    position = route[step]
    env.position = position
    frame = env.render()
    for row, col in route[:step + 1]:
        if (row, col) not in (maze.start, maze.goal, position):
            padding = max(3, size // 3)
            frame[row*size+padding:(row+1)*size-padding,
                  col*size+padding:(col+1)*size-padding] = (20, 184, 166)
    env.close()
    return frame


def set_step(key: str, value: int) -> None:
    st.session_state[key] = value


def move_step(key: str, delta: int, last: int) -> None:
    st.session_state[key] = min(last, max(0, st.session_state.get(key, 0) + delta))


def render_replay(run: SavedRun, prefix: str) -> None:
    algorithm = st.radio("Đường đi cần xem", list(run.routes), horizontal=True,
                         key=f"{prefix}_algorithm_{run.run_id}")
    route = run.routes[algorithm]
    step_key = f"{prefix}_step_{run.run_id}_{algorithm}"
    st.session_state.setdefault(step_key, 0)
    last = len(route) - 1
    play = st.toggle("Tự động phát", key=f"{prefix}_play_{run.run_id}_{algorithm}")
    controls = st.columns(3)
    controls[0].button("Về đầu", key=f"{prefix}_start", on_click=set_step,
                       args=(step_key, 0), width="stretch")
    controls[1].button("Lùi một bước", key=f"{prefix}_back", on_click=move_step,
                       args=(step_key, -1, last), width="stretch")
    controls[2].button("Tiếp một bước", key=f"{prefix}_next", on_click=move_step,
                       args=(step_key, 1, last), width="stretch")

    @st.fragment(run_every=0.3 if play and st.session_state[step_key] < last else None)
    def replay():
        advanced = play and st.session_state[step_key] < last
        if advanced:
            st.session_state[step_key] += 1
        step = st.session_state[step_key]
        if last:
            step = st.slider("Bước hiện tại", 0, last, key=step_key)
        st.image(draw_frame(run.maze, route, step), width="content")
        st.caption(f"Bước {step}/{last} · Ô hiện tại {route[step]} · Đích {run.maze.goal}")
        if advanced and step == last:
            st.rerun()

    replay()
    st.caption("Xanh dương: robot · Đỏ: đích · Xanh ngọc: đường đã đi. Thời gian phát chỉ để trực quan hóa.")


def render_metrics(run: SavedRun) -> None:
    row = run.q_learning
    columns = st.columns(4)
    columns[0].metric("Q-learning", "ĐẠT ĐÍCH" if row.success else "CHƯA ĐẠT")
    columns[1].metric("Bước di chuyển", row.path_length)
    columns[2].metric("Va tường", row.collisions)
    columns[3].metric("Hiệu quả đường đi", f"{row.path_efficiency:.0%}"
                       if row.path_efficiency is not None else "—")


def metric_table(run: SavedRun) -> pd.DataFrame:
    return pd.DataFrame([{
        "Thuật toán": row.algorithm, "Đạt đích": row.success,
        "Số hành động": row.action_steps, "Bước di chuyển": row.path_length,
        "Va tường": row.collisions, "Reward": row.reward,
        "Đường ngắn nhất": row.shortest_steps, "Hiệu quả": row.path_efficiency,
        "Training (s)": row.training_seconds,
        "Đánh giá (ms)": row.evaluation_seconds * 1000, "Kết thúc": row.reason,
    } for row in run.evaluations])


def render_curves(run: SavedRun, prefix: str) -> None:
    try:
        saved = load_policy(run.directory / "policy.json", expected_maze=run.maze)
    except (OSError, ValueError) as exc:
        st.info(f"Chưa đọc được lịch sử training của lần này: {exc}")
        return
    history = pd.DataFrame([asdict(entry) for entry in saved.training.history]).set_index("episode")
    window = st.select_slider("Làm mượt theo số episode", [1, 10, 25, 50, 100],
                              value=50, key=f"{prefix}_smooth_{run.run_id}")
    curves = history[["reward", "steps", "collisions", "success"]].rolling(
        window, min_periods=1).mean()
    left, right = st.columns(2)
    with left:
        st.caption("Reward trung bình")
        st.line_chart(curves[["reward"]], color=["#0d9488"])
    with right:
        st.caption("Số bước và số lần va tường")
        st.line_chart(curves[["steps", "collisions"]], color=["#2563eb", "#f59e0b"])
    st.caption("Tỷ lệ đạt đích trong training (có khám phá)")
    st.line_chart(curves[["success"]].rename(columns={"success": "Tỷ lệ"}), color=["#0d9488"])
    st.caption("Các đường trên là thống kê episode training; kết quả greedy ở bảng so sánh là đánh giá riêng.")


def render_downloads(run: SavedRun, prefix: str) -> None:
    columns = st.columns(4)
    for column, name, label in zip(columns,
                                    ("report.json", "evaluation.csv", "training.csv", "policy.json"),
                                    ("Báo cáo JSON", "Đánh giá CSV", "Training CSV", "Policy JSON"),
                                    strict=True):
        try:
            content = read_download(run, name)
        except (OSError, ValueError):
            continue
        column.download_button(label, content, f"{run.run_id[:8]}-{name}",
                               key=f"{prefix}_download_{name}", width="stretch")


def render_results(runs: list[SavedRun], root: Path) -> SavedRun | None:
    st.subheader("Kết quả đã lưu")
    st.caption("Đọc từ các lần chạy trên máy, bao gồm cả batch và các lần không đạt đích.")
    if not runs:
        st.info("Chưa có kết quả. Mở tab Thử nghiệm mới để chạy lần đầu.")
        return None
    filter_columns = st.columns([2, 1])
    map_options = ["Tất cả bản đồ", *sorted({run.q_learning.map_id for run in runs})]
    selected_map = filter_columns[0].selectbox("Bản đồ", map_options,
        format_func=lambda value: value if value == "Tất cả bản đồ" else value[:12],
        key="wb_filter_map")
    result_filter = filter_columns[1].selectbox("Kết quả Q-learning",
        ["Tất cả", "Đạt đích", "Chưa đạt"], key="wb_filter_result")
    filtered = [run for run in runs
                if (selected_map == "Tất cả bản đồ" or run.q_learning.map_id == selected_map)
                and (result_filter == "Tất cả" or run.q_learning.success == (result_filter == "Đạt đích"))]
    if not filtered:
        st.info("Không có lần chạy phù hợp bộ lọc.")
        return None
    indexed = {str(run.directory.relative_to(root)): run for run in filtered}
    if st.session_state.get("wb_selected_run") not in indexed:
        st.session_state.wb_selected_run = next(iter(indexed))
    selected = st.selectbox("Chọn lần chạy", list(indexed), key="wb_selected_run",
        format_func=lambda key: f"{format_time(indexed[key])} · {indexed[key].maze.rows}×"
                                f"{indexed[key].maze.cols} · seed {indexed[key].config.seed} · "
                                f"{'Đạt đích' if indexed[key].q_learning.success else 'Chưa đạt'} · "
                                f"{indexed[key].run_id[:8]}")
    run = indexed[selected]
    render_metrics(run)
    st.dataframe(metric_table(run), hide_index=True, width="stretch")
    viewer, details = st.columns([1.05, 1])
    with viewer, st.container(border=True):
        st.markdown("#### Xem lại đường đi")
        render_replay(run, "wb_saved")
    with details, st.container(border=True):
        st.markdown("#### Thử lại kết quả")
        st.write("Nạp chính sách đã lưu để đánh giá lại hoặc chạy controller mock.")
        stale = st.checkbox("Giả lập pose quá cũ", key="wb_retest_stale")
        budget = st.number_input("Ngân sách lệnh mock", 1, 10000, 500, key="wb_retest_budget")
        if st.button("Đánh giá lại policy", key="wb_evaluate_saved", width="stretch"):
            try:
                saved = load_policy(run.directory / "policy.json", expected_maze=run.maze)
                evaluation, _ = evaluate_policy(run.maze, saved.training)
                st.session_state.wb_retest = (run.run_id, asdict(evaluation), None)
            except (OSError, ValueError) as exc:
                st.error(f"Không thể đánh giá policy: {exc}")
        if st.button("Chạy thử controller mock", key="wb_mock_saved", width="stretch"):
            try:
                saved = load_policy(run.directory / "policy.json", expected_maze=run.maze)
                evaluation, route = evaluate_policy(run.maze, saved.training)
                if not evaluation.success:
                    raise ValueError("Policy chưa tới đích; không có route đầy đủ để chạy mock")
                mock = run_mock_closed_loop(run.maze, route, cell_size_m=0.1,
                                            max_commands=int(budget), force_stale_pose=stale)
                st.session_state.wb_retest = (run.run_id, None, asdict(mock))
            except (OSError, ValueError) as exc:
                st.error(f"Không thể chạy mock: {exc}")
        result = st.session_state.get("wb_retest")
        if result is not None and result[0] == run.run_id:
            output = result[1] if result[1] is not None else result[2]
            message = "ĐẠT" if output["success"] else "DỪNG / CHƯA ĐẠT"
            st.success(message) if output["success"] else st.warning(message)
            if result[1] is not None:
                left, right = st.columns(2)
                left.metric("Bước policy đã đi", output["path_length"])
                right.metric("Va tường khi đánh giá lại", output["collisions"])
            else:
                left, right = st.columns(2)
                left.metric("Lệnh mock đã phát", len(output["commands"]))
                right.metric("Ô mock đã ghé", len(output["visited"]))
            reasons = {"goal_reached": "Đã tới đích", "pose_stale": "Dừng vì pose quá cũ",
                       "command_budget_exceeded": "Dừng vì hết ngân sách lệnh",
                       "step_limit": "Chưa tới đích trong giới hạn bước"}
            st.write(reasons.get(output["reason"], output["reason"]))
            with st.expander("Chi tiết lần thử lại"):
                st.json(output)
        st.caption("Đánh giá lại không training và không ghi đè báo cáo gốc. Transport dùng mock.")
    with st.expander("Biểu đồ quá trình học", expanded=True):
        render_curves(run, "wb_saved")
    with st.expander("Cấu hình và nguồn số liệu"):
        st.json({"run_id": run.run_id, "map_id": run.q_learning.map_id,
                 "timestamp": run.timestamp.isoformat(), **asdict(run.config)})
    render_downloads(run, "wb_saved")
    return run


def render_trial(root: Path, selected: SavedRun | None) -> None:
    st.subheader("Tạo một thử nghiệm mới")
    st.caption("Chọn maze và cấu hình, chạy Q-learning cùng BFS/A*, rồi lưu kết quả để xem lại.")
    sources = ["Mê cung mẫu", "Mê cung phức tạp 15×15", "Sinh theo seed", "Nhập ASCII"]
    if selected is not None:
        sources.append("Bản đồ từ kết quả đã chọn")
    source = st.radio("Nguồn maze thử nghiệm", sources, horizontal=True, key="wb_trial_source")
    with st.form("wb_trial_form"):
        if source == "Sinh theo seed":
            columns = st.columns(3)
            rows = columns[0].number_input("Số hàng (lẻ)", 5, 31, 9, 2, key="wb_rows")
            cols = columns[1].number_input("Số cột (lẻ)", 5, 31, 9, 2, key="wb_cols")
            maze_seed = columns[2].number_input("Maze seed", value=11, step=1, key="wb_maze_seed")
        elif source == "Nhập ASCII":
            ascii_maze = st.text_area("Bản đồ (# tường, . đường, S xuất phát, G đích)",
                                      DEMO_MAZE, height=180, key="wb_ascii")
        columns = st.columns(3)
        episodes = columns[0].number_input("Số episode training", 1, 10000, 2500, key="wb_episodes")
        horizon = columns[1].number_input("Giới hạn bước chung", 1, 10000, 300, key="wb_horizon")
        seeds_text = columns[2].text_input("Training seed (có thể nhập nhiều)", "42", key="wb_seeds")
        with st.expander("Tham số học"):
            columns = st.columns(3)
            alpha = columns[0].number_input("Alpha", 0.01, 1.0, 0.2, 0.01, key="wb_alpha")
            gamma = columns[1].number_input("Gamma", 0.0, 1.0, 0.95, 0.01, key="wb_gamma")
            penalty = columns[2].number_input("Phạt tường bổ sung", -100.0, 0.0, -5.0, key="wb_penalty")
            columns = st.columns(3)
            epsilon_start = columns[0].number_input("Epsilon ban đầu", 0.0, 1.0, 1.0, key="wb_eps_start")
            epsilon_min = columns[1].number_input("Epsilon tối thiểu", 0.0, 1.0, 0.05, key="wb_eps_min")
            epsilon_decay = columns[2].number_input("Epsilon decay", 0.001, 1.0, 0.995,
                                                    format="%.3f", key="wb_eps_decay")
        submitted = st.form_submit_button("Huấn luyện & lưu kết quả", type="primary", width="stretch")
    if submitted:
        try:
            seeds = parse_seeds(seeds_text)
            config = TrainingConfig(int(episodes), seeds[0], int(horizon), float(alpha), float(gamma),
                                    float(epsilon_start), float(epsilon_min), float(epsilon_decay),
                                    float(penalty))
            maze = (generate_maze(rows=int(rows), cols=int(cols), seed=int(maze_seed))
                    if source == "Sinh theo seed" else load_complex_15x15_maze(root)
                    if source == "Mê cung phức tạp 15×15" else MazeMap.from_ascii(ascii_maze)
                    if source == "Nhập ASCII" else selected.maze
                    if source == "Bản đồ từ kết quả đã chọn" else MazeMap.from_ascii(DEMO_MAZE))
            saved_keys = []
            with st.status("Đang training và đánh giá...", expanded=True) as status:
                progress = st.progress(0.0)
                for index, seed in enumerate(seeds):
                    st.write(f"Seed {seed}: Q-learning, đối chứng và ghi báo cáo")
                    experiment = run_experiment(maze, replace(config, seed=seed))
                    directory = write_experiment(root, maze, experiment)
                    saved_keys.append(str(directory.relative_to(root)))
                    progress.progress((index + 1) / len(seeds))
                status.update(label="Đã lưu kết quả", state="complete", expanded=False)
            st.session_state.wb_last_trials = saved_keys
            st.session_state.wb_pending_run = saved_keys[-1]
            st.rerun()
        except (ValueError, OSError) as exc:
            st.error(f"Chưa chạy được thử nghiệm: {exc}")
    last_trials = st.session_state.get("wb_last_trials", [])
    if last_trials:
        try:
            latest = read_run(root / last_trials[-1])
            st.success(f"Đã lưu {len(last_trials)} lần chạy. Xem lại tại tab Kết quả đã lưu.")
            render_metrics(latest)
            st.dataframe(metric_table(latest), hide_index=True, width="stretch")
            render_downloads(latest, "wb_trial")
        except (OSError, ValueError) as exc:
            st.warning(f"Không đọc được lần chạy vừa tạo: {exc}")
    st.caption("Reward mặc định: bước −1, đích +100; phạt tường cộng thêm theo cấu hình. Mỗi maze được train riêng.")


def render_progress(project: Path) -> None:
    st.subheader("Tiến độ theo sản phẩm")
    try:
        progress = json.loads((project / "configs/project_progress.json").read_text(encoding="utf-8"))
        st.caption(f"Bản cập nhật {progress['updated_at']} · Trạng thái phát triển, không phải % nghiệm thu toàn đồ án.")
        for item in progress["milestones"]:
            with st.container(border=True):
                title, state = st.columns([3, 1])
                title.markdown(f"**{item['name']}**")
                state.write(STATUS_LABELS[item["status"]])
                st.caption(f"{item['module']} · {item['detail']}")
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("Chưa đọc được bản ghi tiến độ của dự án.")
    record_path = project / "artifacts/test_reports/latest.json"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        with st.container(border=True):
            st.markdown("#### Kiểm chứng gần nhất")
            st.write(f"{record['timestamp']} · {record['tests_passed']} tests PASS")
            st.write(f"Lint: {record['lint']} · Dependencies: {record['doctor']}")
            st.caption("Đây là bản ghi lần kiểm thử gần nhất, không phải tiến trình test đang chạy.")
    except (OSError, ValueError, KeyError, TypeError):
        st.info("Chưa có bản ghi kiểm thử máy ở artifacts/test_reports/latest.json.")


def render_evaluation(project: Path) -> None:
    st.subheader("Thực nghiệm và vận hành PA3")
    st.caption("Kết quả mô phỏng đã chạy; camera điện thoại và robot vật lý cần thực nghiệm riêng.")
    root = project / "artifacts/thesis_eval"
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest["schema_version"] != 1 or manifest["mode"] != "rendered_simulation":
            raise ValueError("Manifest không tương thích")
        names = ("multi_size_aggregate.csv", "open_vs_closed_summary.json", "vision_accuracy_summary.json")
        for name in names:
            if hashlib.sha256((root/name).read_bytes()).hexdigest() != manifest["files"][name]:
                raise ValueError(f"Hash không khớp: {name}")
        control = json.loads((root / names[1]).read_text(encoding="utf-8"))
        vision = json.loads((root / names[2]).read_text(encoding="utf-8"))
        counts = manifest["counts"]
        columns = st.columns(3)
        columns[0].metric("Đánh giá BFS / A* / RL", counts["algorithm_evaluations"])
        columns[1].metric("Lượt điều khiển liên tục", counts["control_trials"])
        columns[2].metric("Mẫu đo ArUco render", counts["vision_samples"])
        st.caption(f"Lần chạy {manifest['timestamp']} · Protocol {manifest['protocol_id'][:12]}")
        frame = pd.DataFrame(control["aggregate"])
        size = st.selectbox("Kích thước thực nghiệm", sorted(frame["size"].unique()), key="wb_eval_size")
        st.markdown("**Open-loop / Closed-loop**")
        selected = frame[frame["size"] == size]
        st.dataframe(selected[["condition", "mode", "runs", "successes", "failures", "success_rate",
            "success_ci_low", "success_ci_high", "wall_collisions_mean", "path_efficiency_mean",
            "commands_sent_mean", "recoveries_mean", "final_distance_to_goal_cm_mean"]],
            hide_index=True, width="stretch")
        st.caption("Mọi lượt thất bại nằm trong mẫu số. CI 95% Wilson; hiệu quả đường đi chỉ trên lượt thành công.")
        st.markdown("**Sai số thị giác ArUco**")
        vf = pd.DataFrame(vision["aggregate"])
        st.dataframe(vf[vf["size"] == size][["view", "runs", "successes", "failures",
            "position_error_mm_mean", "position_error_mm_std", "angular_error_deg_mean",
            "angular_error_deg_std", "latency_ms_mean"]], hide_index=True, width="stretch")
        st.caption("Ground truth lấy từ renderer; số đo này chưa mô tả sai số camera hoặc robot vật lý.")
        from maze_robot.app.hil_eval import FIGURES
        with st.expander("4 biểu đồ thực nghiệm (300 DPI)"):
            for name in FIGURES:
                content = (root/name).read_bytes()
                if hashlib.sha256(content).hexdigest() != manifest["files"][name]:
                    raise ValueError(f"Hash biểu đồ không khớp: {name}")
                st.image(content, caption=name, width="stretch")
        with st.expander("Tải dữ liệu và cấu hình tái lập"):
            for name in ("multi_size_summary.csv", "multi_size_aggregate.csv", "qlearning_history.csv",
                         "open_vs_closed.csv", "open_vs_closed_summary.json", "vision_accuracy.csv",
                         "vision_accuracy_summary.json", "config.json", "manifest.json"):
                st.download_button(name, (root/name).read_bytes(), name, key=f"wb_eval_download_{name}")
        st.code(f"Protocol ID cho log thực tế: {manifest['protocol_id']}", language="text")
    except FileNotFoundError:
        st.info("Chưa có bộ thực nghiệm hoàn chỉnh. Chạy eval-suite để tạo dữ liệu.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Chưa thể xác minh bộ số liệu thực nghiệm: {exc}")
    with st.expander("Khởi chạy Virtual Arena và Phone HIL", expanded=True):
        st.write("Mở hai terminal trong project, kích hoạt .venv và đặt PYTHONPATH=src.")
        st.code("python -m maze_robot arena\npython -m maze_robot hil-server --https", language="powershell")
        st.write("Trên điện thoại cùng Wi-Fi: mở URL HTTPS do hil-server in ra, bật camera, "
                 "giữ cố định và lấy đủ 4 marker góc. Hiệu chuẩn → Dựng Map → chọn policy → "
                 "Chạy Tự Động → thử đẩy lệch → STOP → tải log từng lượt.")
        st.write("Đổi kích thước/seed: truyền cùng --rows, --cols, --seed cho cả hai lệnh. "
                 "Robot thật dùng cùng lõi, cấu hình transport và firmware theo docs/PHYSICAL_EXPERIMENTS.md.")
        st.code("python -m maze_robot eval-suite --output artifacts/thesis_eval\n"
                "python -m maze_robot eval-real --logs artifacts/hil_runs --output artifacts/sim_to_real",
                language="powershell")
    gap_path = project / "artifacts/sim_to_real/sim_to_real_summary.json"
    if gap_path.exists():
        try:
            gaps = json.loads(gap_path.read_text(encoding="utf-8"))
            st.write(f"Sim-to-Real: {gaps['status']}")
            if gaps["gaps"]:
                st.dataframe(pd.DataFrame(gaps["gaps"]), hide_index=True)
            else:
                st.info("Chưa có lượt HIL/robot vật lý khớp protocol để tính gap.")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(f"Không đọc được tổng hợp Sim-to-Real: {exc}")


def render_workbench(project: Path) -> None:
    root = project / "artifacts/experiments"
    pending = st.session_state.pop("wb_pending_run", None)
    if pending is not None:
        st.session_state.wb_selected_run = pending
        st.session_state.wb_filter_map = "Tất cả bản đồ"
        st.session_state.wb_filter_result = "Tất cả"
    st.html("""<style>
      .block-container {padding-top:2rem; max-width:1500px;}
      [data-testid="stMetric"] {border:1px solid #dbe5ee;border-radius:12px;padding:16px;}
      .project-hero {background:linear-gradient(120deg,#0f253e,#124b56);border-radius:18px;
                     padding:28px 32px;color:white;margin-bottom:24px;}
      .project-hero h1 {color:white;margin:8px 0;font-size:2.1rem;}
      .project-hero p {color:#d1e8ed;margin:0;}
      .project-eyebrow {font-size:.72rem;letter-spacing:.18em;color:#5eead4;}
    </style><div class="project-hero"><div class="project-eyebrow">MAZE ROBOT · RESEARCH WORKSPACE</div>
      <h1>Quan sát kết quả. Thử nghiệm ý tưởng.</h1>
      <p>Theo dõi dự án điều hướng robot và chạy thử chính sách trên mô phỏng.</p></div>""")
    runs, issues = discover_runs(root)
    st.sidebar.markdown("### Chế độ mô phỏng")
    st.sidebar.caption("Giai đoạn hiện tại: mô phỏng → nhận thức offline → robot cuối kỳ.")
    st.sidebar.button("Làm mới kết quả", key="wb_refresh", width="stretch")
    st.sidebar.caption("Báo cáo được đọc từ các lần chạy đã lưu trên máy.")
    overview, results, trial, progress, evaluation = st.tabs(
        ["Tổng quan", "Kết quả đã lưu", "Thử nghiệm mới", "Tiến độ", "Thực nghiệm & PA3"])
    with overview:
        columns = st.columns(4)
        columns[0].metric("Lần chạy đã lưu", len(runs))
        columns[1].metric("Bản đồ đã thử", len({run.q_learning.map_id for run in runs}))
        successes = sum(run.q_learning.success for run in runs)
        columns[2].metric("Q-learning đạt đích", f"{successes}/{len(runs)}" if runs else "—")
        columns[3].metric("Tỷ lệ trên các lần đã lưu", f"{successes/len(runs):.0%}" if runs else "—")
        st.caption("Số liệu thực tế trên máy; tính cả các lần không đạt. Mỗi maze được train riêng, chưa đo Sim-to-Real.")
        left, right = st.columns([1.5, 1])
        with left, st.container(border=True):
            st.markdown("#### Các lần chạy gần nhất")
            if runs:
                frame = pd.DataFrame([{"Thời gian": format_time(run), "Maze": f"{run.maze.rows}×{run.maze.cols}",
                    "Seed": run.config.seed, "Episode": run.config.episodes,
                    "Kết quả": "Đạt đích" if run.q_learning.success else "Chưa đạt",
                    "Bước": run.q_learning.path_length} for run in runs[:8]])
                st.dataframe(frame, hide_index=True, width="stretch")
            else:
                st.info("Chưa có số liệu. Bắt đầu trong tab Thử nghiệm mới.")
        with right, st.container(border=True):
            st.markdown("#### Bắt đầu từ đâu?")
            st.write("**01 · Xem lại** — chọn một lần chạy, phát đường đi và xem learning curves.")
            st.write("**02 · Thử nghiệm** — đổi maze, seed hoặc số episode; kết quả tự lưu.")
            st.write("**03 · Theo dõi** — xem hạng mục đã kiểm thử và phần còn chờ thiết bị.")
        if runs:
            with st.container(border=True):
                st.markdown("#### So sánh thuật toán trên các lần đã lưu")
                data = pd.DataFrame([asdict(row) for run in runs for row in run.evaluations])
                comparison = data.groupby("algorithm")["success"].agg(["count", "sum", "mean"])
                comparison["mean"] *= 100
                st.dataframe(comparison.rename(columns={"count": "Lần đánh giá", "sum": "Đạt đích",
                                                        "mean": "Tỷ lệ đạt đích (%)"}), width="stretch")
                st.download_button("Tải toàn bộ đánh giá CSV", rows_to_csv([
                    {"run_id": run.run_id, "timestamp": run.timestamp.isoformat(), **asdict(row)}
                    for run in runs for row in run.evaluations]), "all-evaluations.csv", key="wb_export_all")
    if issues:
        with st.expander(f"{len(issues)} báo cáo chưa đọc được"):
            st.write("Các báo cáo này không được tính vào chỉ số tổng quan.")
            for issue in issues:
                st.code(issue, language="text")
    with results:
        selected = render_results(runs, root)
    with trial:
        render_trial(root, selected)
    with progress:
        render_progress(project)
    with evaluation:
        render_evaluation(project)
