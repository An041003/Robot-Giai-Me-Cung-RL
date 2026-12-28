# Hệ thống điều hướng robot giải mê cung sử dụng học tăng cường và phản hồi thị giác

Repository **Robot-Giai-Me-Cung-RL** — đồ án điều hướng robot bằng **Reinforcement Learning, Visual Feedback và Sim-to-Real**. Hệ thống tổ chức theo **Module-first M00–M09**, tích hợp mô phỏng, BFS/A*, Q-Learning, ArUco, điều khiển vòng kín và phương án **PA3 Virtual Robot Arena + Phone Camera HIL**. Kiến trúc kỹ thuật: [ARCHITECTURE](docs/ARCHITECTURE.md).

> **Cập nhật 11/12/2026:** Camera Android Chrome qua LAN/HTTPS đã chạy PA3 đến đích trên 5×5, 15×15 và 30×30. Lượt 30×30 dùng **BFS + ROI**, 392,797 giây, 870/900 lệnh; thiếu marker 15/2290 frame, đều STOP rồi quét toàn khung lại. [Log và giới hạn phép đo](docs/ROI_TRACKING.md). Các lượt thất bại vẫn được giữ. Accuracy với ground truth đồng bộ, robot vật lý và Sim-to-Real thật **chờ thực nghiệm**. DQN/YOLO/PID chưa triển khai. Xem [quy trình thực nghiệm](docs/EXPERIMENTS.md), [vận hành PA3](docs/PA3_PHONE_DEMO.md).

Bản công khai hiện gồm **mã nguồn, tests, cấu hình, map và tài liệu kỹ thuật**.
Policy lưu sẵn, bộ số liệu/manifest, log camera trong `artifacts/` và hồ sơ/bản
thảo trong `reports/` được giữ ở máy, chưa phát hành trong repository này.
Các đường dẫn bằng chứng trong tài liệu áp dụng cho bản dự án có bộ dữ liệu.
Khóa HTTPS, profile trình duyệt, môi trường ảo và ghi chú nội bộ không đưa lên Git.

Để thử map 30×30 từ bản clone mà không cần policy lưu sẵn, dùng hai terminal
với `PYTHONPATH=src` sau khi cài môi trường:

```powershell
# Terminal 1
.\.venv\Scripts\python.exe -m maze_robot arena --maze configs/mazes/complex_30x30.txt --cell-pixels 40 --robot-marker-pixels 72
# Terminal 2 — BFS baseline để thử camera/ROI
.\.venv\Scripts\python.exe -m maze_robot hil-server --maze configs/mazes/complex_30x30.txt --planner bfs --eval-config configs/evaluation.json --https --roi-size 320 --roi-full-refresh-ms 0
```

## Chạy hệ thống kỹ thuật

Tại project root trên Windows; thiết lập một lần, sau đó dùng cùng `.venv`:

```powershell
.\scripts\setup_env.ps1
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m maze_robot doctor
.\.venv\Scripts\python.exe -m maze_robot demo --json
.\.venv\Scripts\python.exe -m streamlit run src/maze_robot/app/dashboard.py
```

Nếu PowerShell chặn script, tạo venv bằng `python -m venv .venv`, rồi dùng
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
Dashboard: <http://127.0.0.1:8501>, tab **Thực nghiệm & PA3** đọc dữ liệu đã kiểm tra hash.

Mở hai terminal khác, cùng đặt `PYTHONPATH=src`:

```powershell
.\.venv\Scripts\python.exe -m maze_robot arena
.\.venv\Scripts\python.exe -m maze_robot hil-server --https
```

Điện thoại cùng Wi-Fi mở URL HTTPS do server in ra → bật camera → lấy đủ marker
góc 0/1/2/3 và marker robot 7 → hiệu chuẩn → dựng map → AUTO → thử đẩy lệch → STOP
→ tải log JSON. Đây là hướng dẫn vận hành, chưa phải bằng chứng camera thật đã chạy.

**Demo Android Chrome có log tự động:** dùng
[hướng dẫn PA3 Phone Demo](docs/PA3_PHONE_DEMO.md). Recorder
`scripts/run_pa3_phone_session.py` bắt buộc HTTPS và transport Virtual Arena,
lưu riêng từng lượt AUTO trong `trials/`, giữ cả lượt failed/stopped trước Reset.
Với policy/mê cung đã lưu và khớp nhau, không cần Dựng Map cho lượt đầu.
`status.json` là trạng thái vận hành, không phải kết quả thực nghiệm.

**Xem camera điện thoại từ PC:** mở `https://<IP-PC>:8443/monitor`, đặt cạnh
Arena. Có ảnh cập nhật cùng nút Reset/hiệu chuẩn/AUTO/STOP và lưu điều kiện lượt,
không dùng webcam PC. Kẹp điện thoại cố định rồi hiệu chuẩn; camera chỉ quay
Arena, tránh quay cả cửa sổ monitor vì preview cũng chứa marker.

**Full HD + Digital ROI:** chọn Full HD và ROI tự động khi AUTO. Calibration dùng
ảnh toàn khung; tracking gửi crop native khoảng 320×320, cộng offset trước homography,
mất marker thì STOP và xin full-frame mới. `--roi-full-refresh-ms 0` chỉ dùng full
khi cần bắt lại; mặc định 2000 ms làm mới toàn cảnh định kỳ. Có log byte/thời gian
theo packet và [bộ đo/tài liệu ROI](docs/ROI_TRACKING.md); không coi CPU speedup
trên ảnh dựng là FPS Wi-Fi hoặc accuracy camera thật.

Chạy bộ số liệu, lặp lại để kiểm tra tái lập, hoặc chỉ vẽ lại biểu đồ:

```powershell
.\.venv\Scripts\python.exe -m maze_robot eval-suite --output artifacts/thesis_eval
.\.venv\Scripts\python.exe -m maze_robot eval-suite --output artifacts/thesis_eval_repeat --verify-against artifacts/thesis_eval
.\.venv\Scripts\python.exe -m maze_robot eval-suite --output artifacts/thesis_eval --figures-only
.\.venv\Scripts\python.exe scripts/verify_part_a.py
```

`eval-suite` giữ toàn bộ CSV/JSON, policy, learning history, command/frame telemetry,
ground-truth trajectory, manifest và **4 PNG 300 DPI**. Thư mục đầu ra phải rỗng;
chọn tên mới nếu đã có dữ liệu, không ghi đè lịch sử. UUID/timestamp/latency thay đổi,
các metric khoa học được đối chiếu bằng digest. [Chi tiết cấu hình và cách đếm](docs/EXPERIMENTS.md).
Với bộ dữ liệu đã có tại lần bàn giao, source lúc đo được giữ riêng trong
`artifacts/measurement_source/src`; xem lệnh tái lập revision đó trong tài liệu
thực nghiệm. Không trộn hai revision khi dùng `--verify-against`.

Khi có log điện thoại/robot:

```powershell
$session = (Get-Content artifacts/pa3_active_session.txt -Raw).Trim()
.\.venv\Scripts\python.exe -m maze_robot eval-real --logs "$session/trials" --sim-summary artifacts/thesis_eval/open_vs_closed_summary.json --output "$session/summary"
```

Không có log thì kết quả là `waiting_for_physical_experiment`, không sinh gap giả.
Để chuyển sang robot: xác nhận firmware packet/watchdog, đo hình học và camera,
đổi `configs/hardware.json` từ `shadow` sang `wifi`/`serial` với `hardware_enabled: true`
sau dry-run. Giữ nguyên lõi RL/vision/controller; adapter firmware có thể cần chỉnh
theo thiết bị. [Hướng dẫn thực nghiệm vật lý](docs/PHYSICAL_EXPERIMENTS.md).

## Màn hình xem kết quả, tiến độ và thử nghiệm

Windows: nhấp đúp **`Mo_giao_dien.cmd`**, hoặc chạy:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/maze_robot/app/dashboard.py
```

Mở <http://127.0.0.1:8501>. Trang mặc định **Trung tâm dự án** gồm:

- **Tổng quan:** số lần chạy, số maze, kết quả Q-learning và so sánh thuật toán
  từ báo cáo thực tế trên máy, tính cả những lần thất bại.
- **Kết quả đã lưu:** lọc map/kết quả, chọn run, phát đường đi từng bước hoặc
  tự động, xem learning curves; đánh giá lại policy, chạy mock và tải CSV/JSON.
- **Thử nghiệm mới:** maze mẫu, generator, ASCII hoặc maze từ run đã chọn;
  chỉnh số episode, seed, giới hạn bước và hyperparameters. Kết quả tự lưu
  thành run mới, vẫn còn khi đóng/mở lại giao diện.
- **Tiến độ:** trạng thái phát triển từng sản phẩm, phần chờ thiết bị và bản
  ghi kiểm thử gần nhất. Đây là snapshot có ngày cập nhật, không phải % nghiệm thu.
- **Thực nghiệm & PA3:** bảng so sánh theo kích thước, sai số ArUco, 4 biểu đồ,
  dữ liệu tải xuống, protocol ID và hướng dẫn vận hành Arena/Phone HIL.

Sidebar **Kiểm thử module** mở lại các tab M00–M09. Xem [hướng dẫn UI](docs/PROJECT_UI.md).

Kết quả kiểm chứng hiện hành ở `artifacts/test_reports/latest.json`; stdout,
JUnit và screenshot được lưu riêng. AppTest/browser automation không thay thế
manual UI sign-off hoặc nghiệm thu thiết bị.

## Luồng mô phỏng hoàn chỉnh

Chạy tại project root. Dùng trực tiếp Python trong `.venv` để không cần activate
khi PowerShell chặn chạy script:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m maze_robot generate --rows 9 --cols 9 --seed 11 --output artifacts/maze.txt
.\.venv\Scripts\python.exe -m maze_robot train --maze artifacts/maze.txt --episodes 2500 --max-steps 300 --policy artifacts/policy.json
.\.venv\Scripts\python.exe -m maze_robot evaluate --policy artifacts/policy.json --maze artifacts/maze.txt
.\.venv\Scripts\python.exe -m maze_robot sim --policy artifacts/policy.json
.\.venv\Scripts\python.exe -m maze_robot benchmark --config configs/simulation.json
.\.venv\Scripts\python.exe -m streamlit run src/maze_robot/app/dashboard.py
```

Thêm `--human` vào lệnh `sim` để mở Pygame. Lệnh `train` tự tạo thư mục run mới
trong `artifacts/experiments/` chứa `policy.json`, `training.csv`, `evaluation.csv`
và `report.json`. `benchmark` dùng cấu hình JSON, tạo một run cho mỗi cặp
maze seed/training seed cùng bảng tổng hợp `summary.csv` và `aggregate.csv`.
Q-table được training riêng trên từng maze; kết quả này không đo unseen generalization.

Dashboard: sidebar chọn ASCII hoặc sinh maze theo seed; M01 step/reset liên tiếp;
M03 train, xem curves, tải/nạp policy và xem từng bước; M07 chạy mock với policy
đã nạp/train và thử stale pose/budget; M08 benchmark và tải CSV.

Mốc mô phỏng trước UI tổng quan (2026-10-31): **52 pytest PASS, không SKIP; ruff/doctor PASS**.
Streamlit AppTest và Pygame dummy-display đã chạy; nghiệm thu GUI thủ công
và camera/robot thật vẫn NOT RUN. Batch mẫu 3 maze × 3 training seed:
Q-learning đạt đích 9/9, mỗi maze được train riêng.

## 1. Tài liệu dự án

| File | Mục đích |
|---|---|
| [docs/MODULE_PLAN.md](docs/MODULE_PLAN.md) | Bảng M00–M09, phân rã module, DAG và thứ tự tích hợp |
| [docs/TEST_MATRIX.md](docs/TEST_MATRIX.md) | Màn test mỗi module, positive/negative tests, checklist nghiệm thu |
| [docs/SIMULATION_FIRST.md](docs/SIMULATION_FIRST.md) | Kế hoạch, phạm vi và kết quả kiểm chứng giai đoạn simulation-first |
| [docs/PROJECT_UI.md](docs/PROJECT_UI.md) | Hướng dẫn giao diện Trung tâm dự án và lưu/phát lại thử nghiệm |
| [reports/Bao_cao_DATN_draft.md](reports/Bao_cao_DATN_draft.md) | Bản thảo sáu chương với bảng/hình đo mô phỏng; vật lý và phản hồi chờ số liệu |
| [docs/USER_FEEDBACK_FORM.md](docs/USER_FEEDBACK_FORM.md) | Phiếu phản hồi năm tiêu chí, cách tổng hợp và kịch bản video demo |
| `docs/module_specs/M00.md` ... `M09.md` | Đặc tả độc lập theo từng module |

> **Ghi chú:** Tài liệu nội bộ phục vụ AI coding agent (`AGENTS.md`, `Architecture.md`, `TASK_BOARD.md`, `HANDOFF_TEMPLATE.md`, `agents/`, `reviews/`) được tổ chức riêng trong thư mục `.agents/` và không đưa vào phạm vi commit/nộp chính thức.

## 2. Cài sẵn môi trường ảo + simulator + màn hình test

Yêu cầu Python **3.11+** và Internet khi cài lần đầu. Script tạo `.venv`, cài project ở chế độ `editable` (`pip install -e .`) để gọi được `python -m maze_robot` ở mọi thư mục sau khi activate, đồng thời tự cài **Gymnasium, Pygame, Streamlit, OpenCV contrib/ArUco, NumPy, Pandas, Matplotlib, Pillow, pyserial, pytest, ruff**.

**Linux/macOS:**

```bash
git clone https://github.com/An041003/Robot-Giai-Me-Cung-RL.git
cd Robot-Giai-Me-Cung-RL
bash scripts/setup_env.sh
source .venv/bin/activate
bash scripts/run_dashboard.sh
```

**Windows PowerShell:**

```powershell
git clone https://github.com/An041003/Robot-Giai-Me-Cung-RL.git
cd Robot-Giai-Me-Cung-RL
.\scripts\setup_env.ps1
.\.venv\Scripts\Activate.ps1
.\scripts\run_dashboard.ps1
```

Mở địa chỉ Streamlit in ra trên terminal (thường <http://localhost:8501>). Trên dashboard có **10 tab** `M00 Core` tới `M09 Transport`, mỗi tab có nút `Run ... Test` và một bảng/ảnh/state để kiểm tra. **M01 Simulator** có thêm cửa sổ desktop Pygame riêng:

```bash
python -m maze_robot sim --human   # Cần GUI desktop
python -m maze_robot sim           # Headless RGB-array smoke test
```

Sau khi cài xong:

```bash
python -m maze_robot doctor
python -m maze_robot demo --json
python -m pytest -q
python -m ruff check src tests
```

### Dependencies (`requirements.txt` và `pyproject.toml`)

- **`requirements.txt`** (mặc định qua `scripts/setup_env.*`): gồm toàn bộ base dependencies (Gymnasium, Pygame, Streamlit, OpenCV contrib/ArUco, NumPy, Pandas, Matplotlib, Pillow, pyserial) và công cụ kiểm thử/lint (`pytest`, `ruff`).
- **Tùy chọn mở rộng (`pyproject.toml` extras):** `dqn` (`torch`) và `yolo` (`ultralytics`), cài bằng `bash scripts/setup_env.sh --with-dqn` / `--with-yolo` (Windows: `-WithDqn` / `-WithYolo`) hoặc `pip install -e ".[dqn]"` / `".[yolo]"`. Với GPU, cần chọn wheel PyTorch theo CUDA/driver của máy; cài package không đồng nghĩa đã triển khai DQN/YOLO.

Nếu không có mạng: `bash scripts/setup_env.sh --no-deps` hoặc `setup_env.ps1 -NoDeps` chỉ tạo `.venv`; chạy được demo phần thuần Python. **Dashboard, Gymnasium/Pygame và OpenCV không chạy được** trước khi cài base dependencies. `.venv` không đóng gói vào ZIP vì không portable.

## 3. Phân module và màn hình test

| ID | Module | Màn hình / Chế độ |
|---|---|---|
| M00 | Core MazeMap, Action | `M00 Core`, validate ASCII grid |
| M01 | Simulator Gymnasium/Pygame | `M01 Simulator`, step/render và cửa sổ Pygame |
| M02 | BFS/A* | `M02 BFS / A*`, vẽ đường, đo shortest path |
| M03 | Q-Learning | `M03 Q-Learning`, chỉnh seed/episodes, train/evaluate |
| M04 | Maze reconstruction | `M04 Maze Vision`, ảnh synthetic/upload → wall matrix |
| M05 | ArUco localization | `M05 ArUco`, marker → pixel pose; PA3 có world calibration |
| M06 | Controller | `M06 Controller`, chỉnh target/pose/pose age, xem STOP/LEFT/RIGHT/FORWARD |
| M07 | Closed-loop integration | M07 mock; PA3 frame ArUco → world pose → timed commands |
| M08 | Evaluation demo | `M08 Benchmark`, so sánh BFS/A*/Q-Learning trên cùng maze |
| M09 | Robot transport | Tab M09 mock; PA3 dùng Shadow/HTTP/Serial với safety config |

**Giới hạn:** M04 cần grid biết trước, occupancy đen/trắng và start/goal cấu hình;
chưa có dữ liệu camera/robot thật. Homography/world pose và động học liên tục đã có.
Benchmark train Q-table riêng từng maze, không chứng minh unseen generalization.
Ground-truth tolerance có thể bác bỏ xác nhận đích từ camera; mọi thất bại được giữ.

## 4. Kiểm thử và nghiệm thu

- `pytest` kiểm tra hợp đồng dữ liệu, BFS/A*, Q-Learning seed, CV synthetic, controller STOP, MockTransport và mock integration. `test_sim.py` chỉ chạy khi Gymnasium được cài; nếu bị `SKIP`, **không** được ghi simulator đã nghiệm thu.
- Streamlit: người dùng tự mở từng tab, nhấn `Run ... Test`, thử ít nhất một input hợp lệ và một input lỗi, lưu screenshot và phiếu test (xem `docs/TEST_MATRIX.md`).
- G0: chốt contract → G1: unit+UI từng module → G2: ghép mock → G3: camera/robot thật sau safety checks. G3 chưa thực hiện.
- Không tự động kết nối serial hay phát lệnh robot thật từ bất kỳ demo nào.

## 5. Lệnh nhanh / troubleshoot

Nếu cần chạy demo không cần cài gì khác ngoài Python:

```bash
PYTHONPATH=src python -m maze_robot demo --episodes 2500 --seed 42
PYTHONPATH=src python -m unittest discover -s tests -p test_maze.py -v
```

**Không tải được packages:** thử trên máy có mạng/PyPI truy cập được; không đổi Python system packages, không dùng quyền admin toàn hệ thống. **Pygame không mở cửa sổ:** chạy trên desktop có display server, hoặc chọn `python -m maze_robot sim`. **OpenCV ArUco thiếu:** dùng `opencv-contrib-python`, không cài chồng `opencv-python` cùng môi trường.

Nguồn định hướng nằm trong thư mục `reports/` (`reports/bao_cao_robot_me_cung_v2_diagram.pdf`). Các quyết định chia module, cấu trúc code, màn test là **đề xuất hiện thực hóa**, không phải thông số phần cứng đã được xác nhận trong báo cáo.

Robot vật lý 9×9 có profile riêng, công cụ in bạt/marker A4 và đo tốc độ:
[Hướng dẫn vận hành 9×9](docs/REAL_ROBOT_9X9.md). Bộ benchmark Phần A và
hardware mặc định giữ nguyên; kết quả kiểm thử PC không thay nghiệm thu vật lý.
