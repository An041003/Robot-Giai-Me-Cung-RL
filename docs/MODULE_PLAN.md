# MODULE PLAN — chia đồ án cho nhiều model/agent độc lập

## 1. Quy tắc triển khai

**Module** = khối chức năng có trách nhiệm, code, giao diện dữ liệu và test độc lập. **Coding model/agent** = AI lập trình được giao một hoặc vài module; **RL model** = mô hình Q-Learning/DQN dùng trong thuật toán. Ba khái niệm này không được lẫn nhau.

Có thể giao M00–M02 cho model A, M03 cho model B, M04–M05 cho model C, M06/M09 cho model D, và M07/M08 cho model tích hợp. Prompt mẫu có tại `.agents/agents/`; trạng thái công việc tại `.agents/TASK_BOARD.md`. Tất cả dùng **hợp đồng thống nhất ở `.agents/Architecture.md`**, không thiết kế interface cục bộ rồi mới sửa khi ghép.

| ID | Module / chủ sở hữu file | Đầu vào → đầu ra | Màn test | Trạng thái hiện tại |
|---|---|---|---|---|
| M00 | Core `src/maze_robot/core/` | ASCII/walls,start,goal → MazeMap/StepResult | M00 Core và sidebar map | Có mã & unit tests |
| M01 | Simulator `sim/` | Seed → MazeMap; grid step / continuous state | M01 Simulator, Pygame/Arena | Seeded generator, Gymnasium, kinematics/slip/push/watchdog |
| M02 | Planning `planning/` | MazeMap → `list[Cell] / None` | M02 BFS/A* | Có mã & unit tests |
| M03 | RL `rl/` | MazeMap / config → Q-table/history; JSON ↔ saved policy | M03 Q-Learning | Training telemetry, lưu/nạp theo map; DQN chưa có |
| M04 | Maze vision `vision/maze_reconstruction.py`, `vision/calibration.py` | Frame + 4 marker/grid geometry → rectified walls | M04 + Phone HIL | Homography và reconstruction đã có; dữ liệu ảnh thực chờ thiết bị |
| M05 | Robot vision `vision/localization.py`, `vision/calibration.py` | Frame → pixel/world pose hoặc None | M05 + Phone HIL | Calibration world pose; benchmark sai số render; YOLO chưa có |
| M06 | Controller `control/` | Pose2D/world target → ControlDecision | M06 Controller | Rule-based & STOP có; PID chưa có |
| M07 | Integration `integration/` | Camera frame + calibration/policy → timed commands | M07 mock + PA3 Arena/Phone | Closed-loop visual, waypoint confirmation, recovery, terminal STOP; chưa robot thật |
| M08 | UI/Benchmark `app/` + docs | Reports/config → replay/trial/eval-suite/eval-real | Trung tâm dự án + M08 + PA3 | Nhiều cỡ/seed, 4 figures, v2 run logs, camera watchdog, Sim-to-Real tổng hợp |
| M09 | Robot transport `hardware/` | Command → Mock/Shadow/HTTP/Serial | M09 mock + PA3 HTTP | Adapters/interlock/write timeout; firmware và thiết bị thật chờ kiểm chứng |

**Trạng thái chỉ dùng:** `planned`, `scaffold`, `implemented+unit-tested`, `ui-tested`, `hardware-validated`, `blocked`. Không dùng `đã hoàn thành` cho phần chưa có dữ liệu thực.

## 2. Hợp đồng chung bắt buộc — khóa trước khi chia task

- `MazeMap(walls: tuple[tuple[bool,...],...], start: Cell, goal: Cell)`; `Cell = (row:int,col:int)`; `True` nghĩa là tường.
- `Action`: `UP=0, DOWN=1, LEFT=2, RIGHT=3`. No diagonals. `MazeMap.move()` trả `(next_cell, collided)`.
- `Gymnasium MazeEnv`: `reset(seed) → (np.ndarray([row,col]),info)`, `step(action) → (obs,reward,terminated,truncated,info)`.
- `BFS/A*`: `list[Cell]` bao gồm start/goal hoặc `None`; route không có đoạn nhảy ô, không cắt tường.
- Q-learning: `train_q_learning(MazeMap,episodes,seed,...) → TrainingResult`; `rollout_greedy() → (path,success)`. DQN khi thêm phải là backend khác và giữ route adapter giống nhau.
- Maze Vision MVP: `reconstruct_walls(bird_eye_bgr, rows,cols) → tuple[tuple[bool,...],...]`; **không tự suy ra S/G** và không nhận diện mép tường phức tạp.
- Robot vision MVP: `locate_aruco(frame) → PixelPose(u,v,theta_rad,marker_id) / None`. Không được truyền PixelPose vào controller world XY trực tiếp; bước calibration/pixel→world phải có thật.
- Controller: `decide_control(Pose2D(x_m,y_m,theta_rad,age_seconds), target_xy_m) → ControlDecision`; mất pose/lỗi/stale → STOP.
- Robot link: `RobotTransport.send(Command)` và `.stop()`; default MockTransport không mở cổng thật.
- Orchestrator: không gọi robot thật khi test; route sai/pose lỗi/timeout phải dừng.

API phiên bản v0.2. Không sửa enum/đơn vị/hợp đồng ở trên chỉ trong PR module; mọi thay đổi cần PR interface riêng, sửa contract tests và các module chịu tác động.

**Integrator update 2026-10-31:** bổ sung API generator, telemetry/checkpoint và
evaluator, giữ core/action/reward contracts cũ. Review call sites và tests ghi
ở `SIMULATION_FIRST.md`; metadata/schema ở `.agents/Architecture.md` mục 5.3. Robot
được ghép cuối theo yêu cầu người dùng; G3 vẫn là cổng nghiệm thu riêng.

## 3. Mô hình chia task có thể giao cho từng coding model

1. **Model A / simulator + baseline:** M00, M01, M02. Không import `vision`, `hardware` trong `sim/planning`. Demo ở M01/M02 và unit tests phải PASS.
2. **Model B / policy:** M03 Q-learning trước, DQN sau. Chỉ import `core/sim` và output standardized route/next target. Phải có seed, checkpoint format, tests terminal/truncated và unseen maze nếu tuyên bố generalization.
3. **Model C / vision:** M04, M05. Đầu vào ảnh/fixtures, đầu ra matrix hoặc pose có type rõ. Không gửi lệnh motor. Chứng minh homography/ArUco bằng synthetic tests, rồi thực nghiệm ảnh thật nếu có.
4. **Model D / control + transport:** M06, M09. Ưu tiên STOP, mock/dry-run, age checks. Hardware thật phải opt-in và yêu cầu mô tả thiết bị trước.
5. **Model E / integration + evaluation:** M07, M08. Chỉ ghép các API công bố; không import internal/private của module khác. Benchmark phải phân biệt mock/real và thu log run metadata.

## 4. Dependency graph / thứ tự ghép

```mermaid
flowchart LR
  M00[M00 Core contracts] --> M01[M01 Simulator]
  M00 --> M02[M02 Planning]
  M01 --> M03[M03 RL]
  M02 --> M08[M08 Benchmark]
  M03 --> M07[M07 Integration]
  M04[M04 Maze Vision] --> M07
  M05[M05 Robot Vision] --> M07
  M06[M06 Control] --> M07
  M09[M09 Transport] --> M07
  M07 --> M08
```

Ghép làm 4 cổng:

- **G0 / contract freeze:** type/schema/action/tọa độ và mock fixtures đã chốt.
- **G1 / unit + local UI:** mỗi module qua unit tests, test màn riêng (xem `TEST_MATRIX.md`), không ảnh hưởng module khác.
- **G2 / integration mock:** route BFS/Q-Learning → target cell → Pose2D **synthetic** → controller → MockTransport; invalid route/stale pose → STOP; tất cả xanh.
- **G3 / camera/robot thật:** bắt buộc calibration, thông số phần cứng, emergency stop, kiểm tra safety và người xác nhận. G3 **chưa được thực hiện**.

**Quy trình PR/merge**: tạo `feature/M03-qlearning` → tự test → cung cấp log & ảnh màn demo → review API và quality gates → merge → chạy `python -m pytest` + smoke `doctor` + G2 lại. Tránh nhiều agent chỉnh `core/`, `requirements.txt`, `app/dashboard.py` cùng lúc; model tích hợp phụ trách file dùng chung sau khi nhận giao diện của từng module.

## 5. Giao việc mẫu

```text
[Agent scope] M04 Maze Vision
Ownership: src/maze_robot/vision/maze_reconstruction.py, tests/test_vision.py (phần M04)
Inputs: bird_eye_bgr + known rows/cols; Outputs: wall matrix (True=wall)
Must not edit: core/actions, control, hardware, other agents' tasks
Work: implement homography, threshold reconstruction, error handling
Test: synthetic image roundtrip, invalid dimensions, 3 sample images
UI screen: M04, upload fixture and show reconstruction vs ground truth
Definition of Done: pytest PASS, demo manually verified, screenshot saved to artifacts/ (not commit large media), contract unchanged
Handoff: changed files, actual command/results, limitations, integration notes
```

Chỉ coi phần mới là `ui-tested` khi **người thực sự mở màn hình, chạy nút Run Test và đối chiếu đầu ra**. Unit test không thay cho bước này.
