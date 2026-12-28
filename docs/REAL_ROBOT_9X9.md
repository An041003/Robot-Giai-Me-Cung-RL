# Vận hành robot vật lý 9×9

Profile này tách khỏi bộ benchmark Phần A. `configs/evaluation.json` và
`configs/hardware.json` giữ nguyên. Các tốc độ `0.65 m/s`, `8.5 rad/s` là
ước lượng ban đầu tại tỷ lệ điều khiển đã chọn, phải đo lại trên mặt bạt trước AUTO.

## Chuẩn bị file in và policy

Từ root dự án:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe scripts/generate_arena_mat_9x9.py
.\.venv\Scripts\python.exe -m maze_robot train `
  --maze configs/mazes/physical_9x9.txt --episodes 4860 --max-steps 324 --seed 42 `
  --policy artifacts/policies/physical_9x9.json --output artifacts/physical_9x9/training
```

`artifacts/print_9x9/arena_9x9.png`: bạt 2,60 × 2,60 m, 100 DPI, lưới 9×9
ô 25 cm, tâm marker cách nhau 245 cm. In đúng 260 × 260 cm, không co giãn theo
khổ vật liệu. Không dùng `arena_preview.png` để in. Lưới trống để đặt Formex,
không in sẵn tường đen; bố trí 32 miếng theo `configs/mazes/physical_9x9.txt`.
Map thiết kế có 7 đường cụt, đường BFS/A* ngắn nhất 18 bước; đây là cấu hình
thiết kế, chưa phải số liệu chạy robot.

Bạt 2,50 m không chứa được marker: khoảng hai tâm 245 cm + phần đen 9 cm
đã là 254 cm; giữ thêm hai viền trắng 1,5 cm cần tối thiểu 257 cm. Công cụ từ
chối kích thước nhỏ hơn 2,57 m thay vì cắt hoặc đổi tọa độ marker.

`robot_top_id7_a4.pdf` là bản A4 riêng. Chọn **Actual size / 100%**, không
Fit to page. Kiểm tra phần đen rộng 80 mm bằng thước. Cắt theo khung 110 mm
để giữ viền trắng 15 mm. Cạnh phải của marker trùng mũi xe (+X); mũi tên nằm
ngoài khung cắt để chỉ hướng dán. Marker góc dùng phần đen 90 mm.

## Cấu hình và đo tốc độ

Sao chép mẫu một lần nếu chưa có cấu hình local:

```powershell
if (!(Test-Path configs/hardware_esp8266.local.json)) {
  Copy-Item configs/hardware_esp8266.example.json configs/hardware_esp8266.local.json
}
.\.venv\Scripts\python.exe scripts/calibrate_real_robot.py
```

Máy phải cùng mạng với robot. Công cụ kiểm tra `/health`, gửi STOP, rồi yêu cầu
gõ `CHAY` riêng trước mỗi pulse: FORWARD 500 ms, RIGHT 360 ms, LEFT 360 ms.
Chuẩn bị khoảng sàn trống; nhập quãng đường cm và góc độ thật bằng số dương.
Từ chối xác nhận sẽ hủy các pulse còn lại. Lỗi hoặc ngắt chương trình phát STOP;
MCU vẫn có watchdog độc lập 1000 ms.

Kết quả in khối `control` để xem xét trước khi thay vào
`configs/real_robot_9x9.json`; công cụ không tự ghi đè config. Tốc độ quy đổi
chia cả thời gian pulse và tỷ lệ speed vì controller nhân lại tỷ lệ khi tính pulse.
PWM firmware có ngưỡng khởi động, nên đây là xấp xỉ cục bộ ở speed đã đo.
Nếu hai góc quay lệch >15%, công cụ nhắc cân chỉnh PWM rồi đo lại. Các hằng
`LEFT_PWM_SCALE` / `RIGHT_PWM_SCALE` trong firmware cần biên dịch và nạp lại.

Có thể kiểm tra phép tính offline bằng `--dry-run --distance-cm <số đo>
--right-degrees <số đo> --left-degrees <số đo>`. Chế độ này không đọc config
hardware, không truy cập mạng, không tạo số đo thay người vận hành.

`http://mazerobot.local` là endpoint mặc định. Nếu mDNS không được mạng hỗ trợ,
dùng IP đọc từ Serial trong bản `hardware_esp8266.local.json`. Giữ IP, Wi-Fi
credentials, TLS và file local ngoài Git.

## Chạy vòng kín và đo Sim-to-Real

Đo chiều cao camera và marker thật, thay hai giá trị ví dụ bên dưới. Bù parallax
ước lượng chân chiếu camera bằng tâm ảnh: dùng camera hướng xuống và cố định;
độ nghiêng hoặc lệch principal point cần calibration ngoại tại, không được coi
sai số fixture là độ chính xác camera thật. Mặc định `--marker-height 0.0`
và không có `--camera-height` giữ hành vi cũ; bù chỉ bật khi cung cấp cả hai.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m maze_robot hil-server `
  --hardware configs/hardware_esp8266.local.json `
  --eval-config configs/real_robot_9x9.json `
  --maze configs/mazes/physical_9x9.txt `
  --policy artifacts/policies/physical_9x9.json `
  --cell-size 0.25 --board-margin 0.10 `
  --marker-height 0.08 --camera-height 2.50 `
  --planner qlearning --https
```

Nếu đồng thời chỉ định `--maze` và `--policy`, CLI kiểm tra map của policy khớp.
Mở camera điện thoại, calibrate 4 góc, kiểm tra pose/hướng trên monitor trước AUTO.
`Dựng Map` vô hiệu policy cũ và train lại theo map mới khi dùng Q-Learning.
Budget map ≤36 ô giữ 1500 episodes/150 steps; map lớn dùng
`min(6000, max(4000, cells*60))` episodes và `max(250, cells*4)` steps.
BFS/A* là baseline được chọn rõ ràng, không tự thay thế Q-Learning.

Chạy BFS kiểm tra bám đường trước, rồi ba lượt Q-Learning, thử che marker,
đẩy lệch xe và đổi vật cản như `docs/PHYSICAL_EXPERIMENTS.md`. Xuất log từng
lượt qua giao diện vào `artifacts/hil_runs/`, giữ mọi lượt thất bại và video.
Chỉ so sánh với mô phỏng có protocol/metadata tương ứng; profile vật lý mới
không tạo sẵn một nhóm mô phỏng tương đồng với benchmark Phần A đã khóa.

```powershell
.\.venv\Scripts\python.exe -m maze_robot eval-real `
  --logs artifacts/hil_runs --output artifacts/sim_to_real
```

Kiểm thử PC/ảnh in chỉ chứng minh phần mềm và hình học fixture. Đo định vị tĩnh
ở tâm + bốn góc, đo động học, thử watchdog mất Wi-Fi/camera khi chạy và nghiệm
thu vòng kín trên bạt thật vẫn cần thực nghiệm có người vận hành.
