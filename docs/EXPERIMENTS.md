# Bộ thực nghiệm Phần A

Phạm vi là PGNV nội dung 3–5: sản phẩm kỹ thuật và số liệu chạy thật bằng mô phỏng.
Chưa thay thế nội dung 6: robot vật lý, Sim-to-Real, video và phản hồi người dùng.

## Cấu hình và tái lập

`configs/evaluation.json` là giả định thí nghiệm được công khai, không phải thông số
robot hay KPI do PGNV quy định. Dùng Python trong `.venv`, `PYTHONPATH=src`.

```powershell
python -m maze_robot eval-suite --output artifacts/thesis_eval
python -m maze_robot eval-suite --output artifacts/thesis_eval_repeat --verify-against artifacts/thesis_eval
python -m maze_robot eval-suite --output artifacts/thesis_eval --figures-only
```

Đầu ra mới phải rỗng để bảo toàn kết quả cũ. `manifest.json` chứa config/protocol
hash, hash mã nguồn tại lúc bắt đầu, cờ nguồn đổi trong lúc chạy, Python/OS/package
versions, hash mọi artifact và digest các metric khoa học. Reproduction kiểm tra
toàn bộ hash artifact, cùng protocol/source/packages và metric deterministic;
không đòi UUID, timestamp hay thời gian thực thi giống nhau. Nên dùng đúng phiên bản
trong manifest để tái tạo; thay OpenCV có thể đổi subpixel detection.

## Thiết kế ba thí nghiệm

1. **Thuật toán:** 5×5, 7×7, 9×9 gồm cả tường biên; mỗi cỡ 5 maze seed
   `[11,22,33,44,55]` × 3 training seed `[7,42,123]`. 45 Q-table riêng,
   135 đánh giá BFS/A*/Q-Learning. Chung horizon 300, 2500 episode; epsilon
   evaluation 0, reward bước −1/đích +100/phạt tường bổ sung −5. Không dùng BFS
   thay policy RL thất bại. Đây là fixed-maze retraining, không phải holdout.
2. **Điều khiển:** mỗi cỡ dùng maze seed 11, policy training seed 7; 5 noise seed
   `[7,42,99,123,2026]`, 4 điều kiện, mỗi điều kiện chạy cả open/closed: 120 lượt.
   `clean` không nhiễu; các điều kiện khác dùng noise vận tốc tuyến tính 0.08,
   noise quay 0.06, heading drift 0.30 rad/m. `slip_drift_push` thêm dịch x 0.025 m
   (chỉ áp dụng nếu không va tường) và quay 0.9 rad tại 1.6 s. `occlusion_push`
   giữ cùng nhiễu/đẩy, thêm frame trống trong khoảng 2.0–2.8 s.
   Mỗi noise realization được ghi trong kinematics của log; cùng seed không có
   nghĩa hai controller lấy cùng chuỗi mẫu noise sau khi số xung khác nhau.
3. **ArUco:** 3 cỡ × 5 seed × 5 vị trí free có jitter ±2 cm × 6 hướng
   `[0,90,-90,180,42,-49]` độ × 2 góc nhìn = 900 frame. Góc nghiêng dùng phép
   chiếu phối cảnh được lưu bằng calibration, jitter góc ảnh theo seed.
   Calibration từ bốn marker trong ảnh riêng, không dùng calibration ground truth
   của renderer cho estimator. Ground truth vị trí/hướng robot do renderer cung cấp.

Open-loop dựng toàn bộ lịch xung từ route trước khi chạy, không sửa lệnh theo
camera/ground truth. Closed-loop dùng `ClosedLoopNavigator.process_frame()` trên
frame thực sự render từ `VirtualArenaEngine`; estimator không nhận ground truth.
Hai bên cùng speed/pulse limits, initial heading, time limit 240 s và command
budget 900. Xung đi qua JSON packet quantization như HTTP transport (ms/speed).
Transport trong phép đo là adapter in-process để bỏ network jitter; HTTP PA3 được
kiểm chứng riêng bằng integration tests, chưa đo RTT Wi-Fi robot.

Robot mô phỏng: ô 0.25 m, bán kính 0.06 m, tốc độ tối đa 0.28 m/s, 2.4 rad/s;
dt 0.02 s. Đây là mô hình thử nghiệm, chưa được fit từ phần cứng.

## Định nghĩa metric

| Metric | Cách tính |
|---|---|
| Success | Ground truth cách tâm đích ≤0.035 m; closed-loop còn phải xác nhận GOAL_REACHED đủ 2 frame |
| false_goal_confirmation | Navigator xác nhận đích nhưng ground truth ngoài tolerance; tính là thất bại |
| Path length thuật toán | Số lần chuyển cell; khác số action nếu va tường |
| Path length liên tục | Tổng quãng dịch chuyển do động học qua substep; không cộng độ dịch của cú đẩy |
| Path efficiency | BFS shortest steps / số chuyển cell thực tế (Manhattan); chỉ trên lượt thành công, thất bại để null |
| Wall collisions | Số lần physics phát hiện tiếp xúc và chặn xung, không phải lực/độ nghiêm trọng va chạm |
| Commands sent | Lệnh thường navigator phát, có STOP xác nhận waypoint; không tính STOP khẩn cấp/cuối lượt và chờ settle |
| Recoveries | Số lần state machine định vị lại sau mất pose/đổi cell bất ngờ; sửa góc nội ô không làm tăng counter |
| Disturbance recovery | Lượt có cú đẩy thực sự được áp dụng và sau đó đạt tiêu chí success / tổng lượt có cú đẩy |
| Latency | Thời gian OpenCV xử lý pose/frame trên CPU, không gồm network hoặc camera exposure |
| Camera FPS | (Số telemetry frame −1) / khoảng timestamp đầu-cuối; ở sim dùng thời gian mô phỏng |
| Processing FPS | Frame xử lý / wall-clock của phép chạy sim; không đồng nghĩa tốc độ camera thật |

Các bảng aggregate có n/mean/sample SD cho từng metric; tỷ lệ có Wilson 95% CI.
Đây là thống kê mô tả trên tập maze/seed nhỏ; lặp training seed trên cùng maze
không tạo thêm maze độc lập. Không dùng CI này để tuyên bố ý nghĩa thống kê
hoặc khái quát ra mọi mê cung/robot. Không loại thất bại khỏi mẫu số success.

## Artifact contract

| File/thư mục | Nội dung |
|---|---|
| multi_size_summary.csv/json | Mọi đánh giá, map/run ID, seed, horizon, route metric và runtime |
| multi_size_aggregate.csv | Thuật toán × kích thước, mọi lần thành công/thất bại |
| algorithm_runs/ | Policy, report, route, config và history cho mỗi lần training |
| qlearning_history.csv | Mọi episode của cả 45 lần training |
| control_policy_N.json / control_maze_N.txt | Policy và maze dùng để ghép lại cùng protocol trên PA3 |
| open_vs_closed.csv / open_vs_closed_summary.json | Mọi lượt và bảng tổng hợp điều khiển |
| control_runs/ | Command packet, sự kiện đẩy, telemetry ArUco và ground-truth trajectory |
| vision_accuracy.csv / vision_accuracy_summary.json | Mọi sample, missed detection và sai số cm/mm/độ |
| vision_fixtures/ | Ảnh render mẫu cùng calibration/measurement cho đối chiếu |
| fig1_algo_comparison.png | Success với CI, số bước và thời gian evaluation (không training) |
| fig2_qlearning_curves.png | Reward/steps/success training; trung bình ± SD sau smoothing từng run 50 episode |
| fig3_open_vs_closed.png | Success với CI và va chạm ± SD, gộp các cỡ, không loại thất bại |
| fig4_vision_error.png | Boxplot sai số vị trí mm/hướng độ, n detection hiển thị rõ |

Các PNG dùng 300 DPI, font Unicode, tái tạo trực tiếp từ CSV. Thời gian training
được ghi riêng, không so runtime training Q-learning với runtime search BFS/A*.

## Bằng chứng tại lần bàn giao 10/12/2026

`artifacts/thesis_eval` và `artifacts/thesis_eval_repeat` đã chạy đầy đủ và khớp
4 scientific digests (algorithms, history, control, vision), cùng source/packages,
không đổi source trong lúc chạy. Source đúng thời điểm đo được bảo toàn tại
`artifacts/measurement_source/src` và đối chiếu bằng hash trong manifest.

Sau phép đo, producer được sửa metadata Git chưa có commit (`HEAD` → `null`),
clamp sai số làm tròn Wilson CI rất nhỏ vào [0,1], và sửa trạng thái STOP trên
Phone UI. `scripts/normalize_eval_exports.py` giữ bản export gốc dưới
`provenance/before_export_normalization`, ghi provenance xử lý và cập nhật hash;
không đổi raw scientific values/digests. `export_fix_invariance.json` xác nhận
producer cuối chạy lại tập 5×5/seed 2026 khớp kết quả khoa học của tập chính.

Để lặp **đúng source của bộ dữ liệu bàn giao** (chọn thư mục đầu ra mới):

```powershell
$env:PYTHONPATH = 'artifacts/measurement_source/src'
.\.venv\Scripts\python.exe -m maze_robot eval-suite --config artifacts/thesis_eval/config.json --output artifacts/reproduction_frozen --verify-against artifacts/thesis_eval
$env:PYTHONPATH = 'src'
```

Khi tạo bộ dữ liệu mới từ source hiện tại, chạy cả original/repeat bằng cùng
source hiện tại; strict source comparison sẽ từ chối trộn revision.

Kiểm chứng cuối: 107 pytest PASS, 51 subtests PASS, không SKIP; Ruff `src tests`
và các script thay đổi, Doctor PASS. Dashboard/replay và Phone HIL browser
automation PASS; Phone HIL chỉ dùng frame synthetic + HTTP localhost. Records
ở `artifacts/test_reports`, không phải nghiệm thu camera điện thoại thật.

## Chuyển sang log HIL/robot

`eval-real` đọc schema v2 của `/api/export_log`, xử lý cả `archived_runs` sau reset,
deduplicate `run_id`, giữ failure/stopped, loại preview/lượt chưa hoàn tất và
mock/shadow/synthetic/unverified. Schema cũ thiếu ranh giới lượt được báo lỗi,
không suy ra success từ một frame.

Chỉ so matched map/planner/condition/noise seed/protocol ID/control config/cell size.
Gap = metric đo − metric mô phỏng; success gap theo đơn vị fraction. Log có
metadata không khớp vẫn được tổng hợp riêng, không sinh bảng gap. Capture source
là khai báo trong log; cần người thực nghiệm xác nhận thiết bị và protocol thật.

Nếu chưa có dữ liệu thực, `status=waiting_for_physical_experiment`, bảng rỗng.
Không tự điền accuracy/physical path từ mô phỏng. Sai số vị trí vật lý cần ground
truth độc lập, không thể lấy chính pose camera làm nhãn đúng.
