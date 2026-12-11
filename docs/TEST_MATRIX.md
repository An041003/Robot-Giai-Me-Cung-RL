# TEST MATRIX — mỗi module có một màn demo/test và quality gate

## 1. Chạy các màn hình test

Dashboard mặc định vào **Trung tâm dự án** (tổng quan/kết quả/thử nghiệm/tiến độ).
Sidebar chọn **Kiểm thử module** để tới các tab M00–M09 mô tả bên dưới.
Windows có thể nhấp đúp `Mo_giao_dien.cmd` để tránh execution policy của PowerShell.

Sau `bash scripts/setup_env.sh` hoặc `powershell -File scripts/setup_env.ps1`, kích hoạt `.venv`, rồi:

```bash
# Linux/macOS
bash scripts/run_dashboard.sh
# Windows PowerShell
.\scripts\run_dashboard.ps1
```

Truy cập địa chỉ localhost do Streamlit in ra (thường `http://localhost:8501`). Mỗi tab là **một màn module** với nút `Run ... Test`, trạng thái/đầu ra của riêng phần đó. Desktop Pygame: `python -m maze_robot sim --human` (máy phải có GUI). Headless: `python -m maze_robot sim`.

## 2. Ma trận test độc lập

| Module | Screen và thao tác | Kỳ vọng phải thấy | Automated tests | Điều kiện nhận PASS |
|---|---|---|---|---|
| M00 Core | Tab M00, Run Core Contract Test; nhập ASCII hợp lệ/lỗi ở sidebar | Maze hiển thị; lỗi map báo đỏ không crash | `test_maze.py` | Validate map, action mapping, no-wall traversal |
| M01 Simulator | Tab M01, chọn hướng, `Run Simulator Test`; CLI `sim --human` | Nhìn frame trước/sau, reward/collision/terminated | `test_sim.py` | Reset/step chuẩn Gym; render array và Pygame khi có desktop |
| M02 Planning | Tab M02 chọn BFS/A*, `Run Pathfinding Test` | Đường đi hiển thị, số bước; không có path phải báo lỗi | `test_astar.py`, `test_maze.py` | A* và BFS có shortest length giống nhau trên grid unit-cost |
| M03 RL | Tab M03 seed/episodes, `Train & Evaluate` | Train successes, greedy success, route; thay seed được | `test_rl.py` | Fixed maze nhỏ giải được; hai lần cùng seed cùng kết quả |
| M04 Maze Vision | Tab M04 synthetic/upload, `Run Maze Vision Test` | Ảnh camera giả và matrix tường; synthetic phải match ground truth | `test_vision.py` | Dimension/threshold/grid đảm bảo, không tự đoán S/G |
| M05 Robot Vision | Tab M05, `Run ArUco Test`, thử ảnh blank/upload | Marker ID, center px, góc; blank không có pose | `test_vision.py` | Có marker → PixelPose; mất marker → None, không trả fake world pose |
| M06 Controller | Tab M06 thay pose/target/age rồi `Run Controller Test` | FORWARD/LEFT/RIGHT; age lớn → STOP | `test_control.py` | STOP khi mất/stale/nan; không mở motor thật |
| M07 Integration | Tab M07 chọn BFS hoặc Q-Learning, `Run Integration Test` | Command trace, số lệnh, visited cells, PASS mock | `test_mock_integration.py` | Path valid đi đến goal; stale pose/budget → STOP |
| M08 Benchmark | Tab M08, `Run Benchmark` | Bảng BFS, A*, Q-learning, success/steps/ratio | `test_astar.py`, `test_rl.py` | Dùng cùng maze, fix seed; không gán mock metrics thành kết quả robot thật |
| M09 Transport | Tab M09 chọn lệnh, `Run Transport Mock Test` | Nhật ký lệnh, STOP cuối, hardware_connected=false | `test_control.py` | Default MockTransport; real ports không tự kết nối |

**Cập nhật 2026-12-10:** camera streaming, world calibration và HTTP/Serial adapter
đã có qua PA3 Phone HIL; tests ở `test_calibration.py`, `test_virtual_arena.py`,
`test_closed_loop_hil.py`, `test_part_a_safety.py`. HTTP chỉ loopback, Serial dùng
stub; chưa nghiệm thu điện thoại/robot thật. DQN/YOLO vẫn chưa triển khai.

M08 thêm `test_hil_eval.py` (thí nghiệm thật trên renderer/physics, reproducibility,
schema, PNG, false goal và matched log aggregation), `test_evaluation_ui.py`
(AppTest đọc/hash-check dữ liệu) và `scripts/verify_part_a.py` lưu stdout/JUnit.
`eval-suite` sinh CSV/JSON/4 PNG theo `docs/EXPERIMENTS.md`; mọi physical gate ở
`docs/PHYSICAL_EXPERIMENTS.md` vẫn chờ thiết bị.

## 3. Automation & CI cục bộ

```bash
python -m maze_robot doctor                     # import đủ các gói base
python -m maze_robot demo --json               # BFS + Q-learning stdlib
python -m maze_robot sim                       # Gymnasium array/headless
python -m pytest -q                            # toàn bộ tests
python -m ruff check src tests                 # static lint
python -m compileall -q src tests              # syntax
python -m maze_robot benchmark --config configs/simulation.json
```

Khi phụ thuộc chưa cài, `test_sim.py` có thể `SKIP`; kết quả `OK (skipped=...)` **không đạt nghiệm thu M01**. `doctor` sẽ FAIL nếu các thư viện cơ bản chưa cài. Tests CV có thể SKIP khi thiếu OpenCV contrib; cũng không được coi là đã pass module.

Simulation-first bổ sung `test_generation.py`, `test_checkpoint.py`,
`test_experiments.py`, `test_cli.py`: generator/ASCII, policy roundtrip và
wrong-map rejection, chung horizon/no-path, export CSV/JSON và CLI end-to-end.
`test_dashboard.py` dùng Streamlit AppTest cho step/reset, training/replay,
integration stale pose và benchmark. Đây là UI automation; vẫn cần manual
UI + screenshot riêng trước khi gắn nhãn `ui-tested`.

`test_run_store.py` kiểm tra report hợp lệ/hỏng, batch, mẫu số thất bại và
giới hạn file tải. `test_workbench.py` kiểm tra dự án trống, nhiều seed,
persist/reload, replay, đánh giá lại/mock stale pose, filter và no-path.
`scripts/verify_workbench_browser.py` mở trình duyệt headless bằng profile
riêng, click UI, tạo **một run thực** và lưu screenshot/evidence trong artifacts.

Các regression đặc biệt: cell size 0.1 m vẫn cần FORWARD, không phát thêm
motion sau budget, controller từ chối NaN/Inf config. Emergency/final STOP
được miễn normal command budget. Xem `SIMULATION_FIRST.md` để bấm màn mới.

## 4. Quy trình manual UI + bằng chứng

Cho **mỗi module**, lưu theo mẫu (có thể đặt tại `artifacts/test_reports/Mxx.md`, `artifacts/screenshots/Mxx.png`; `.gitignore` bỏ qua artifacts lớn):

```text
Module ID: Mxx
Revision/commit: ...
OS + Python + dependency versions: ...
Command: ...
Fixture/config/seed: ...
Expected: ...
Observed: ...
Automated: PASS/FAIL/SKIP/NOT RUN (nêu rõ)
UI: PASS/FAIL/NOT RUN (đính kèm screenshot)
Hardware: MOCK/REAL (nếu REAL thì ghi device, người xác nhận, STOP/watchdog)
Blockers/limitations: ...
Sign-off / date: ...
```

Bắt buộc test cả **positive path + negative path**: map không hợp lệ, maze không giải được, ngắt camera/marker, stale pose, wrong calibration, timeout, full stop và invalid route. Không đánh dấu `PASS` nếu chỉ xem màn hình render mà chưa nhấn nút test và kiểm tra output.

## 5. Acceptance gate khi ghép

1. Version contract M00 ổn định; không đổi field name / action enum / units dưới các module khác.
2. Chạy tất cả automated tests, không FAIL; mọi `SKIP` được phân loại chưa nghiệm thu module tương ứng.
3. Mỗi tab đã mở và chạy với ít nhất một fixture hợp lệ và một input lỗi; ảnh bằng chứng và test record.
4. Integration M07 với `MockTransport` bắt buộc chứng minh case stale pose → STOP; không mở serial/wifi.
5. Trước hardware thật: safety plan, người giám sát, emergency STOP/watchdog, camera calibration, baud/network details được xác nhận; chạy dry-run đầy đủ trước.
