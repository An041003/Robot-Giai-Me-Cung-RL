# Kiến trúc hệ thống Robot-Giai-Me-Cung-RL

Hệ thống điều hướng robot giải mê cung sử dụng học tăng cường và phản hồi thị
giác. Kiến trúc Module-first M00–M09 tách lập kế hoạch trên lưới khỏi nhận thức,
điều khiển chuyển động và kết nối thiết bị. PA3 dùng camera điện thoại thật quan
sát robot mô phỏng trên màn hình PC; không đồng nghĩa đã thử robot vật lý.

| Module | Vai trò | Mã nguồn chính |
|---|---|---|
| M00 | MazeMap, action và chuyển trạng thái | `core/` |
| M01 | Sinh mê cung, môi trường grid và động học | `sim/` |
| M02 | BFS/A* làm baseline | `planning/` |
| M03 | Train, lưu và nạp Q-Learning cho map cố định | `rl/` |
| M04 | Hiệu chuẩn bốn góc, tái dựng occupancy | `vision/calibration.py`, `vision/maze_reconstruction.py` |
| M05 | Định vị marker ArUco, ROI theo pixel gốc | `vision/calibration.py`, `vision/roi.py` |
| M06 | Điều khiển hướng và vị trí | `control/` |
| M07 | Vòng kín, xác nhận waypoint và phục hồi | `integration/closed_loop.py` |
| M08 | Dashboard, Phone HIL, thực nghiệm và log | `app/`, `scripts/run_pa3_phone_session.py` |
| M09 | Mock/Shadow/HTTP/Serial, Virtual Arena | `hardware/`, `integration/virtual_arena.py` |

Các đường dẫn trong bảng tương đối với `src/maze_robot/`, trừ `scripts/`.

```mermaid
flowchart LR
    Phone[Camera điện thoại HTTPS] --> Vision[ArUco / homography / ROI]
    Vision --> Pose[Pose thế giới]
    Map[MazeMap] --> Policy[Q-Learning hoặc baseline BFS/A*]
    Policy --> Target[Ô đích kế tiếp]
    Target --> Loop[Vòng điều khiển kín]
    Pose --> Loop
    Loop --> Link[RobotTransport]
    Link --> Arena[Virtual Robot Arena PA3]
    Arena --> Phone
    Loop --> Logs[Telemetry / CSV / JSON]
    Logs --> Dashboard[Dashboard]
```

## Hợp đồng dữ liệu và an toàn

- Grid dùng `(row, col)`, tăng xuống/phải; tường là `True`. Action cố định:
  `UP=0`, `DOWN=1`, `LEFT=2`, `RIGHT=3`.
- Ảnh dùng `(u,v)` tăng phải/xuống; thế giới dùng mét, x tăng phải, y tăng lên,
  theta tăng ngược chiều kim đồng hồ. Homography gắn với kích thước ảnh và map.
- ROI cắt ở độ phân giải gốc. Góc marker trong crop được cộng offset trước
  homography; nền preview không được dùng để định vị. Context/bounds không hợp
  lệ phải STOP và yêu cầu ảnh toàn khung mới.
- Mất/stale pose, lỗi transport, timeout hoặc hết ngân sách phải dừng. Hardware
  thật chỉ được bật bằng cấu hình riêng; mặc định demo hiện tại là virtual-only.
- Policy RL chỉ chọn ô kề; controller chịu trách nhiệm thực thi chuyển động.
  BFS/A* là baseline và được ghi đúng planner trong log.
- Recorder ghi riêng từng lượt AUTO thật, giữ cả failed/stopped; setup preview
  không được tính thành lượt thực nghiệm. Manifest ghi hash dữ liệu và nguồn.

## Tái lập và phần chờ thực nghiệm

`artifacts/thesis_eval/` và `thesis_eval_repeat/` giữ các phép đo mô phỏng cùng
manifest; `artifacts/measurement_source/src/` giữ snapshot nguồn khi đo, khác
nguồn hiện hành đã bổ sung UI/ROI. Không chạy đè các thư mục này.

PA3 đã chạy camera thật đến đích trên 5×5/15×15; lượt30×30 dùng BFS+ROI. Đây là
kiểm chứng camera với robot ảo. Firmware, motor tuning, watchdog trên MCU,
ground truth đồng bộ và matched Sim-to-Real robot vật lý còn chờ thực nghiệm.

Xem [thực nghiệm](EXPERIMENTS.md), [Phone HIL](PA3_PHONE_DEMO.md),
[ROI](ROI_TRACKING.md) và [robot vật lý](PHYSICAL_EXPERIMENTS.md).
