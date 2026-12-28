# Cấu hình

Phân chia cấu hình simulator, RL, vision/camera calibration, controller và hardware khi các module tương ứng được triển khai. Không commit token, mật khẩu Wi-Fi, số serial thiết bị hoặc cấu hình nhạy cảm.

`simulation.json` dùng cho `python -m maze_robot benchmark --config configs/simulation.json`.
`maze.rows/cols` phải lẻ >=5; `maze_seeds` và `training_seeds` là danh sách
integer không trùng. `training` chứa hyperparameters của `TrainingConfig`;
training seed trong mỗi run lấy từ `training_seeds`.
Reward mặc định: step -1, goal +100, wall penalty bổ sung -5.
Mỗi maze/seed được train riêng; chưa đo khả năng chuyển policy sang maze mới.

`evaluation.json` cấu hình bộ `eval-suite`: 3 kích thước, maze/training/noise seeds,
hyperparameters, kinematics, control, time budget, push/occlusion và mẫu vision.
Đây là giả định mô phỏng có ghi log; không phải kích thước/tốc độ robot đã đo.
Sửa config tạo protocol ID mới và cần chạy lại suite trong thư mục mới.

`hardware.json` mặc định `virtual_arena` trên loopback và `hardware_enabled=false`.
Chuyển `shadow` để chạy khô; `wifi`/`serial` chỉ khi có thiết bị/firmware được xác
nhận và boolean JSON `hardware_enabled=true`. Không dùng chuỗi `"true"`/`"false"`.
Không ghi credential hay địa chỉ thiết bị riêng vào bản công khai.
Chi tiết packet và safety: `docs/PHYSICAL_EXPERIMENTS.md`.

`mazes/complex_15x15.txt` là mê cung mẫu phức tạp chuẩn lưới `15×15` (tham khảo bố cục mê cung kiểm thử nhiều nhánh/xoắn ốc, có đường đi ngắn nhất 46 bước) dùng được trực tiếp trong CLI (`--maze configs/mazes/complex_15x15.txt`), `arena`, `hil-server` và chọn nhanh trên giao diện Streamlit.

`hardware_esp8266.example.json` là mẫu bật Wi-Fi cho thiết bị thật, endpoint
`http://mazerobot.local`; chỉ dùng khi chủ động chọn qua `--hardware`.
Sao chép thành `hardware_esp8266.local.json` trước khi điền địa chỉ mạng riêng.
`real_robot_9x9.json` giữ schema `read_eval_config`, tách profile động học và
controller khỏi benchmark Phần A. Tham số tốc độ là ước lượng ban đầu, chờ đo.
`mazes/physical_9x9.txt` là thiết kế 32 ô tường, 18 bước tối ưu, không cần
viền tường kín. File in, policy offline và quy trình đo ở
[REAL_ROBOT_9X9.md](../docs/REAL_ROBOT_9X9.md).
