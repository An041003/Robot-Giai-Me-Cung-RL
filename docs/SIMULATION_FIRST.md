# Simulation-first — cập nhật 2026-10-31

> Hồ sơ lịch sử. Từ 2026-12-10 đã có kinematics/slip/push, calibration world pose,
> PA3 Arena/Phone HIL và eval-suite. Trạng thái hiện hành và giới hạn nằm ở
> [EXPERIMENTS.md](EXPERIMENTS.md), [PHYSICAL_EXPERIMENTS.md](PHYSICAL_EXPERIMENTS.md)
> và `configs/project_progress.json`; không dùng danh sách còn thiếu cũ làm current status.

## Phạm vi đã thống nhất

Người dùng cung cấp robot ở giai đoạn cuối. Ưu tiên hiện tại: luồng offline
sinh/nhập maze → simulator → BFS/A*/Q-learning → lưu/nạp policy → đánh giá
→ mock controller → xuất dữ liệu. Phần cứng, camera thực và Sim-to-Real vẫn
là yêu cầu giai đoạn sau theo phiếu giao nhiệm vụ, không bị loại khỏi đồ án.

## Integrator review và tương thích

Thực hiện tuần tự M01, M03, M06/M07 rồi M08 và ghép qua public contracts.
Không có coding agent khác đang sửa owner files. Giữ nguyên `core/MazeMap`,
action enum, reward và đơn vị tọa độ; không đổi requirements. Các thay đổi
chéo module được rà soát ở vai trò integrator trong lần tích hợp này:

| Module | Thay đổi | Call sites/tests chịu tác động |
|---|---|---|
| M01 | Thêm `sim/generation.py`; GUI xử lý nút đóng; start=goal không step tiếp; `wall_penalty` optional cho replay đúng reward config | CLI, dashboard M01/sidebar, `test_generation.py`, `test_sim.py` |
| M02 | Đổi lambda heuristic A* thành hàm có type hint để đạt lint; giữ thuật toán | `test_astar.py` |
| M03 | `TrainingConfig`, episode history; giữ API train/rollout cũ; JSON checkpoint mới | CLI, M03/M07/M08, `test_rl.py`, `test_checkpoint.py`, `test_cli.py` |
| M06 | Từ chối config tolerance/age không finite | M06/M07; `test_control.py` |
| M07 | Tolerance theo cell size; kiểm tra budget trước send | M07, `test_mock_integration.py` |
| M08 | Evaluator/logger stdlib dùng chung CLI/UI; horizon thống nhất | `app/experiments.py`, dashboard M08, `test_experiments.py`, `test_cli.py` |

M09 chỉ thêm chú thích lint để giữ `ValueError` của contract `send()` cũ;
tests vision chỉ sắp xếp import theo lint, không đổi thuật toán vision.

Các API mới và định nghĩa metrics đã cập nhật ở `.agents/Architecture.md` mục 5.3.
`TrainingResult(q_values, successes, episodes)` vẫn tạo được bằng constructor
cũ; checkpoint/evaluator mới yêu cầu `config` và history từ kết quả train mới.

## Cách chạy

Từ project root, sau khi cài dependencies vào `.venv`:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m maze_robot generate --rows 9 --cols 9 --seed 11 --output artifacts/maze.txt
.\.venv\Scripts\python.exe -m maze_robot train --maze artifacts/maze.txt --episodes 2500 --max-steps 300 --policy artifacts/policy.json
.\.venv\Scripts\python.exe -m maze_robot evaluate --policy artifacts/policy.json --maze artifacts/maze.txt
.\.venv\Scripts\python.exe -m maze_robot sim --policy artifacts/policy.json
.\.venv\Scripts\python.exe -m maze_robot benchmark --config configs/simulation.json
.\.venv\Scripts\python.exe -m streamlit run src/maze_robot/app/dashboard.py
```

`sim --human --policy ...` mở Pygame và phát lại chính sách đã lưu, không training
lại hoặc thay bằng BFS khi policy thất bại. `evaluate --maze ...` kiểm tra map
khớp checkpoint. Có thể bỏ `--maze` để dùng map đã lưu trong policy.

`configs/simulation.json` là cấu hình thí nghiệm mẫu, không phải thông số robot:
3 maze seed × 3 training seed, maze 9×9, 2500 episodes, horizon 300. Mỗi cặp
train bảng riêng; đo fixed-maze learning, không khẳng định unseen generalization.

## Kiểm tra trên dashboard

1. Sidebar chọn `Sinh theo seed`, chỉnh số hàng/cột lẻ và seed, tải ASCII;
   đổi qua ASCII để thử map lỗi/no-path.
2. M01: chọn RIGHT/DOWN... và `Run Simulator Test` nhiều lần; vị trí được giữ
   giữa các lần bấm. `Reset Simulator` khởi tạo episode mới.
3. M03: `Train & Evaluate`, xem reward/steps/collisions curves, config và greedy
   result; kéo thanh replay. Tải policy JSON và history CSV, nạp lại policy.
   Policy khác map/goal phải báo lỗi. Đổi bản đồ không dùng lại policy cũ.
4. M07: chọn Q-Learning để dùng policy từ M03; thử cell size 0.1 m, stale pose
   và command budget nhỏ. Đây là các tham số mô phỏng, không mô tả robot thật.
5. M08: chạy nhiều seed trên map hiện tại, cùng horizon cho cả 3 thuật toán;
   tải CSV. Batch CLI dùng nhiều maze và lưu mọi run riêng, có timestamp/map ID.

## Kết quả kiểm chứng

Trạng thái: **implemented+unit-tested** cho phần bổ sung M01/M03/M06/M07/M08.
Windows, Python 3.12.10, `.venv`; đã cài `requirements-dev.txt` từ PyPI vào
venv, không đổi requirements hoặc system packages. Lệnh cài mặc định ban đầu
không tìm được gói; lần cài với index PyPI rõ ràng đã thành công.

Các lệnh đã thực hiện (đặt `PYTHONPATH=src`, dùng `.venv/Scripts/python.exe`):

| Lệnh / kiểm tra | Kết quả thực tế |
|---|---|
| `-m pytest -q` | **PASS: 52 passed, 41 subtests passed in 8.71s; không SKIP** |
| `-m ruff check src tests` | **PASS: All checks passed** |
| `-m maze_robot doctor` | **PASS** toàn bộ base packages và pytest |
| `-m compileall -q src tests` | PASS |
| AST import boundary scan | PASS; không có dependency cấm core/planning/RL/vision |
| CLI generate → train → save → evaluate | PASS, maze 9×9 seed 11, train seed 42, 2500 episodes, horizon 300 |
| `-m maze_robot sim --policy artifacts/policy.json` | PASS, RGB frame 432×432, final `[7,7]`, success=true |
| Pygame human renderer | PASS tự động với SDL dummy display và sự kiện đóng cửa sổ; không phải nghiệm thu desktop thủ công |
| Streamlit AppTest | PASS 4 tests: step/reset, train/replay/integration/benchmark, invalid maze, generated/no-path maze |
| `-m maze_robot benchmark --config configs/simulation.json` | PASS, 3 maze × 3 training seeds; BFS/A*/Q-learning đều 9/9 thành công |
| Saved policy → mock (cell size 0.1 m) | PASS, 25 visited cells / 53 commands; stale pose → STOP |

Dependency doctor: Gymnasium 1.4.0, Pygame 2.6.1, OpenCV contrib 4.14.0,
NumPy 2.5.4, Streamlit 1.66.1, pyserial 3.5, Pandas 2.3.3, Matplotlib 3.11.2,
Pillow 12.3.0, pytest 9.2.0. Ruff 0.17.3. Không có Git repository nên commit
hash là null; không có PR/merge hoặc thay đổi thiết bị.

Bằng chứng tại máy (được `.gitignore` bỏ qua, không đóng gói venv):

- `artifacts/maze.txt`, `artifacts/policy.json`: maze seed 11 và policy train
  seed 42. Greedy đi 24 bước, 0 collision, efficiency 1.0 so với BFS 24 bước.
- `artifacts/experiments/9324379b4a834fe190ca14f28a66342e/`: single-maze report,
  training CSV, evaluation CSV và checkpoint.
- `artifacts/experiments/batch-5afd8ba1f85a4c67a588f6e6cf8b5736/`: 9 run,
  config, raw summary và aggregate. Cả 9 greedy Q-learning có efficiency 1.0.
  Đây là kết quả trên bộ nhỏ và được train riêng từng map; chưa chứng minh
  độ ổn định trên dataset lớn hoặc unseen-policy generalization.

Trong vòng kiểm chứng đầu có lỗi xuống dòng CSV trên Windows; đã sửa
lineterminator và regression đã PASS. Các lỗi lint đã được sửa hoặc ghi rõ
contract cần giữ (transport ValueError). Không có test thất bại còn tồn đọng.

**Manual UI/Pygame: NOT RUN**, chưa có screenshot/sign-off thủ công cho từng
module. **Camera/robot thật: NOT RUN**. Automation không tự chuyển trạng thái
thành `ui-tested` hay `hardware-validated`.

## Phần còn lại

- Manual UI/Pygame acceptance với screenshot theo `TEST_MATRIX.md`.
- Mô phỏng động học liên tục và disturbance nếu cần kiểm chứng controller sâu
  hơn grid/mock; hiện chưa mô hình hóa motor, trượt bánh hay độ trễ camera.
- Calibration và adapter PixelPose → Pose2D; frame/video feedback với timestamp.
- Driver robot, watchdog và benchmark Sim-to-Real khi thiết bị được cung cấp.
- DQN/YOLO là extension sau khi luồng Q-learning + visual feedback cơ bản ổn định.
