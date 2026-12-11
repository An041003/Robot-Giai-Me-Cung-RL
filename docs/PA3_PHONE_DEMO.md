# PA3 — Demo bằng Android Chrome và camera điện thoại thật

PA3 quay màn hình PC bằng camera điện thoại, xử lý ArUco trên Python và gửi lệnh
đến **robot ảo**. Đây là Phone Camera HIL, chưa phải kiểm chứng robot vật lý.
Không gửi ảnh dựng/synthetic vào server đang thu thực nghiệm.

## Phiên đang chạy

Đọc `artifacts/pa3_active_session.txt` để lấy thư mục phiên hiện tại. Địa chỉ điện
thoại nằm trong `session.json` → `phone_url`; Dashboard trên PC là
`http://127.0.0.1:8501`. IP có thể đổi khi đổi mạng hoặc khởi động lại router.

PC có thể dùng Ethernet, điện thoại dùng Wi-Fi của cùng router. Tránh Wi-Fi Guest
có client isolation. Không cần Internet hoặc mở cổng router. Giữ màn hình PC sáng,
Arena không bị cửa sổ khác che và điện thoại không khóa màn hình khi chạy AUTO.

## Thao tác trên Android Chrome

### Cố định điện thoại và xem camera trên PC

1. Dùng tripod có kẹp điện thoại hoặc giá kẹp bàn chắc, hướng camera sau vào Arena.
   Điều chỉnh để đủ marker 0–3 và robot 7, có viền quanh khung. Không cần cầm máy
   khi chạy; giữ màn hình điện thoại sáng và Chrome ở tab đang gửi camera.
2. PC mở **`https://<IP-PC>:8443/monitor`**. Trang này tự cập nhật ảnh, marker,
   FPS và trạng thái từ điện thoại; không mở webcam PC và không gửi frame mới.
   Nếu PC hỏi về chứng chỉ tự ký, chấp nhận riêng đúng URL LAN của phiên này.
3. Đặt Arena bên trái, monitor bên phải. **Camera chỉ quay vùng Arena**, không
   quay cả trang monitor: hình preview cũng chứa marker và có thể gây nhận nhầm
   ID trùng. Sắp xếp vị trí/kích thước cửa sổ xong rồi mới hiệu chuẩn.
4. Bật camera HD trên điện thoại. Nhìn ảnh trên PC để chỉnh giá đỡ cho rõ và đủ
   bốn góc; sau đó dùng các nút **Reset lượt → Hiệu chuẩn 4 góc → Chạy tự động**
   ngay trên PC. Có thể lưu điều kiện/protocol và dừng khẩn cấp từ PC.
5. Sau hiệu chuẩn không dịch điện thoại, màn hình hoặc cửa sổ Arena. Nếu đã dịch,
   dừng → Reset → hiệu chuẩn lại. Đóng monitor chỉ đóng trang xem, không tắt luồng
   điện thoại; muốn dừng robot phải bấm **DỪNG KHẨN CẤP**.

### Bật camera và chạy lượt

1. Mở `phone_url` bằng Chrome. Chứng chỉ HTTPS tự ký được tạo riêng cho IP PC và
   phiên này. Tại cảnh báo chứng chỉ của đúng URL LAN, chọn **Nâng cao → Tiếp tục**.
   Không cần bật flag Chrome hoặc tắt tính năng bảo mật toàn cục.
2. Chọn **Full HD (1920×1080)** và **ROI tự động khi AUTO**, rồi bấm
   **Bật Camera Điện Thoại**, cho phép camera sau. Có thể chọn HD 720p/HD 4:3.
   JPEG 0,88; thiết bị có thể trả độ phân giải khác,
   kích thước thực sẽ hiện sau khi bật và được lưu trong calibration.
   Nếu Wi-Fi chậm/FPS giảm nhiều, dùng **Tiết kiệm Wi-Fi** (640×480, JPEG 0,72).
   Đổi chất lượng sẽ tắt camera và phát STOP; cần Reset/hiệu chuẩn lại trước AUTO.
   Nếu từng từ chối, mở quyền
   Camera của riêng trang này trong Chrome và tải lại. Camera cần HTTPS.
   Trước AUTO gửi full-frame; AUTO gửi crop native khoảng 320×320 và tự bắt lại
   bằng full-frame khi mất marker. Xem [hợp đồng và số đo ROI](ROI_TRACKING.md).
3. Đặt điện thoại cố định, lấy đủ bốn marker ngoài góc **0, 1, 2, 3** và marker
   robot **7**. Giảm phản chiếu; tránh quá sát hoặc nghiêng mạnh. Kiểm tra mục
   **Markers** đã thấy đủ ID; bấm **Hiệu chuẩn 4 góc** sau khi ổn định.
4. Lượt đầu chọn `clean`, seed `7`; điền Protocol ID từ
   `artifacts/thesis_eval/manifest.json` nếu đang đối chiếu bộ đo hiện có, rồi
   bấm **Lưu protocol trước lượt chạy**. Đây là mô tả điều kiện bạn thực sự thử,
   không tự động tạo nhiễu trong Arena. Seed không tạo nhiễu cho camera thật.
5. Nếu đã lái tay, bấm **Reset** để đưa robot về start; hiệu chuẩn lại nếu vừa di
   chuyển điện thoại. Giữ **Q-Learning**, bấm **Chạy Tự Động**. Phiên sử dụng policy đã lưu cho đúng
   mê cung 5×5; không cần **Dựng Map** cho lượt kiểm tra đầu tiên. Theo dõi pose,
   cell/đích, FPS và trạng thái điều khiển.
6. Bấm **DỪNG KHẨN CẤP** để kiểm tra dừng. Log lượt này có outcome `stopped`,
   không tính thành công. Bấm **Reset** để bắt đầu lượt mới; các lượt cũ được giữ.
7. Lượt thử đẩy lệch: chọn nhãn điều kiện phù hợp trước AUTO, bấm **Đẩy Lệch** khi
   đang chạy và quan sát. Lượt che khuất: che marker robot/rời camera khỏi màn
   hình; watchdog phải STOP khi pose/camera quá cũ. Reset trước lượt tiếp theo.
   Ghi rõ thao tác thực tế; nút Đẩy Lệch hiện dùng góc 0,55 rad, không mặc nhiên
   tương đương protocol benchmark với push 0,9 rad tại thời điểm cố định.

Không hiệu chuẩn lại giữa lượt đang chạy. Nếu di chuyển điện thoại, STOP → Reset
→ hiệu chuẩn lại. Khi lỗi `camera_timeout`, giữ nguyên lỗi trong log, kiểm tra
Wi-Fi/FPS rồi Reset; không nới watchdog để che lỗi mất camera.

Đường vàng trên preview được vẽ bên dưới robot và vùng viền trắng của marker;
nhãn ID/khung robot nằm bên ngoài vùng đó. Đây là lớp hiển thị sau nhận diện,
không được ghi lên ảnh camera đầu vào của detector. Sau khi cập nhật server,
tải lại trang, bật camera và hiệu chuẩn lại; URL và chứng chỉ có thể giữ nguyên.
Giảm che marker trên preview không tự chứng minh tracking camera thật tốt hơn;
cần đo lại trong cùng cách đặt điện thoại, ánh sáng và lộ trình.

Lỗi và trạng thái trên điện thoại/ảnh preview hiển thị tiếng Việt, ví dụ
“Mất marker quá lâu; đã dừng an toàn”, “Hãy bấm Reset trước khi bắt đầu lượt mới”.
JSON vẫn giữ mã gốc như `marker_missing_timeout`; API bổ sung `error_message`
tiếng Việt để giao diện hiển thị mà không đổi mã dùng phân tích thực nghiệm.

## Log được ghi tự động

`scripts/run_pa3_phone_session.py` bắt buộc HTTPS, bind IP LAN được chọn và chỉ
tạo `HardwareConfig(mode="virtual_arena", hardware_enabled=False)` với endpoint
loopback. Không đọc cấu hình bật motor/Serial/Wi-Fi robot từ bên ngoài.

- `session.json`: địa chỉ, timestamp UTC, policy SHA-256, cấu hình, fingerprint TLS.
- `status.json`: trạng thái cập nhật mỗi 0,5 giây; không phải kết quả thực nghiệm.
- `trials/<run_id>.json`: chỉ xuất hiện khi AUTO thực sự bắt đầu, cập nhật atomic,
  giữ cả running/failed/stopped/goal và lượt trước Reset.
- `calibration.json`: lưu khi đã hiệu chuẩn thật. Calibration trong từng trial
  được giữ cùng telemetry của lượt đó.
- `*.stdout.log`, `*.stderr.log`: log dịch vụ. `tls/` chứa khóa riêng, nằm trong
  artifacts được Git ignore; không đưa khóa riêng vào báo cáo/Git.

Chưa có camera/AUTO thì **không có trial đo thật**. Tải JSON trực tiếp bằng
**Tải log JSON** để có thêm bản sao. Không ghi video hoặc ảnh camera thô tự động.
Một ảnh overlay camera thật có thể được lưu riêng trong `diagnostics/` khi cần
chẩn đoán trực tiếp; không dùng ảnh đó làm ground truth sai số định vị.
Khi mất điện/kill tiến trình, có thể mất tối đa khoảng 0,5 giây dữ liệu chưa flush;
hãy dừng theo cách dưới đây khi kết thúc.

Sau các lượt đo thật, tổng hợp riêng thư mục `trials` (không dùng cả thư mục chứa
status/session):

```powershell
$session = (Get-Content artifacts/pa3_active_session.txt -Raw).Trim()
.\.venv\Scripts\python.exe -m maze_robot eval-real --logs "$session/trials" --sim-summary artifacts/thesis_eval/open_vs_closed_summary.json --output "$session/summary"
```

Chỉ so sánh số liệu khi maze, policy/planner, protocol, điều kiện và thao tác push
tương đương. Có log HIL không đồng nghĩa đã có kết quả Sim-to-Real robot thật.
Source của benchmark được giữ tại `artifacts/measurement_source/src`; phiên live
dùng source hiện hành với các sửa log/đánh giá sau benchmark. `verification.json`
của phiên ghi những file khác hash; không sửa hoặc tái sinh bộ số liệu cũ khi demo.

## Khởi động lại khi đã dừng phiên cũ

Chạy từ project root, dùng ba terminal PowerShell. Không chạy trùng cổng phiên
đang hoạt động. Môi trường phải được cài bằng `scripts/setup_env.ps1` trước đó.

Terminal 1 — cửa sổ Arena:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m maze_robot arena --maze artifacts/thesis_eval/control_maze_5.txt --host 127.0.0.1 --port 8765 --robot-marker-pixels 72
```

Terminal 2 — Phone HIL và recorder (IP tự phát hiện, kiểm tra là IP LAN đúng):

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONIOENCODING = 'utf-8'
$lan = .\.venv\Scripts\python.exe -c "from maze_robot.app.phone_hil_server import detect_lan_ip; print(detect_lan_ip())"
$session = Join-Path (Get-Location) ('artifacts/hil_runs/phone-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$session | Set-Content artifacts/pa3_active_session.txt -Encoding utf8
.\.venv\Scripts\python.exe scripts/run_pa3_phone_session.py --lan-ip $lan --output $session
```

Terminal 3 — Dashboard PC, tùy chọn:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m streamlit run src/maze_robot/app/dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

Windows Firewall cần cho phép đúng Python của virtualenv (tiến trình thực tế là
Python gốc của venv) nhận TCP 8443 từ LAN trên profile mạng đang dùng. Không tắt
firewall. Nếu trang không mở: kiểm tra cùng router, đúng IP, không Wi-Fi Guest,
VPN/proxy hoặc client isolation, rồi kiểm tra rule firewall.

## Chuyển sang mê cung 15×15 có policy lưu sẵn

Hai dịch vụ phải cùng map; không dùng policy 5×5 để điều khiển Arena 15×15.
Với cặp file đã có trong repository hiện tại:

```powershell
$env:PYTHONPATH = 'src'
# Terminal Arena
.\.venv\Scripts\python.exe -m maze_robot arena --maze configs/mazes/complex_15x15.txt --cell-pixels 48
# Terminal HIL thủ công, tải log JSON bằng nút trên điện thoại
.\.venv\Scripts\python.exe -m maze_robot hil-server --policy artifacts/policies/complex_15x15.json --https
```

Để giữ ghi log tự động như phiên demo, dùng recorder ở terminal HIL thay cho
`hil-server` và thêm `--policy artifacts/policies/complex_15x15.json` vào lệnh
recorder đã hướng dẫn phía trên. Tạo thư mục phiên mới; giữ các log 5×5 cũ.
Cửa sổ Arena tự co theo màn hình, chừa thanh tiêu đề/taskbar; render ô vẫn 48 px.
Ảnh gốc 1040×1084 được hiển thị khoảng 940×980 trên desktop 1920×1080.
Tải lại trang điện thoại và hiệu chuẩn đủ bốn góc cho lưới 15×15. Không cần Dựng
bản đồ khi dùng đúng map/policy lưu sẵn. AUTO camera thật vẫn cần kiểm thử riêng;
rollout policy offline không chứng minh camera hoặc robot đã đi hết mê cung.

## Khi dễ mất marker lúc xoay

Profile demo 5×5 dùng marker 72 px thay cho 52 px; mặc định renderer của bộ
benchmark vẫn giữ 52 px. Kích thước này chỉ thay hình hiển thị, không đổi robot
radius/động học hoặc kích thước ô. GET `/state` của Arena ghi `robot_marker_px`
và `cell_pixels` để đối chiếu cấu hình. Không ghi đè benchmark cũ khi đổi profile.

Đặt điện thoại trên giá, camera gần vuông góc màn hình, thấy đủ bốn góc nhưng
tránh để mê cung quá nhỏ trong khung. Lấy nét vào mặt màn hình, tránh phản sáng;
không dùng zoom số để thay cho chi tiết camera. HD tăng dữ liệu qua Wi-Fi nên
phải theo dõi FPS thực. Nếu vẫn mất marker khi xoay, bước thử tiếp là giảm tốc
độ quay trong profile điều khiển riêng và ghi rõ thay đổi; không nới timeout hoặc
dùng pose cũ để giả vờ vẫn tracking. Profile lần này giữ nguyên controller.

Kiểm chứng riêng từng profile bằng nhiều lượt cùng góc đặt camera/ánh sáng và
lộ trình, giữ cả failed/stopped. Nhận diện tốt hơn trên ảnh dựng không chứng minh
đã cải thiện tỷ lệ thành công của camera thật.

## Map 30×30 để kiểm thử ROI

File `configs/mazes/complex_30x30.txt` có đúng 30 hàng × 30 cột, tính cả tường
biên. Metadata seed/hash nằm trong `configs/mazes/complex_30x30.json`. Đây là
fixture tổng hợp: tái sử dụng generator 29×29 seed **33**, thêm một cột/tường
cuối rồi nối đích cũ (27,27) qua (27,28) đến G=(28,28); chỉ số bắt đầu từ 0.
S=(1,1), toàn bộ 393 ô trống liên thông; BFS có 90 bước và 22 lần đổi hướng.
Không sửa generator vốn chỉ nhận kích thước lẻ, không thay bộ benchmark 5/7/9.

Sau khi dừng phiên cũ theo hướng dẫn bên dưới, chạy hai terminal từ project root:

```powershell
$env:PYTHONPATH = 'src'
# Terminal 1: Arena, tự co vừa màn 1080p
.\.venv\Scripts\python.exe -m maze_robot arena --maze configs/mazes/complex_30x30.txt --cell-pixels 40 --robot-marker-pixels 72
```

```powershell
$env:PYTHONPATH = 'src'
# Terminal 2: BFS baseline để kiểm tra camera/ROI, không phải policy RL
.\.venv\Scripts\python.exe -m maze_robot hil-server --maze configs/mazes/complex_30x30.txt --planner bfs --eval-config configs/evaluation.json --https --roi-size 320 --roi-full-refresh-ms 0
```

Chưa có policy Q-Learning đã train cho map này; không dùng policy 15×15.
Hai lệnh trên dùng nút **Tải log JSON** trên trang Phone HIL để lưu log từng lượt.
Để ghi tự động, thay terminal HIL bằng recorder dưới đây; `--maze` và `--policy`
loại trừ nhau, log ghi rõ planner BFS/A* hoặc Q-Learning cùng hash nguồn.

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONIOENCODING = 'utf-8'
$lan = .\.venv\Scripts\python.exe -c "from maze_robot.app.phone_hil_server import detect_lan_ip; print(detect_lan_ip())"
$session = Join-Path (Get-Location) ('artifacts/hil_runs/phone-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-30x30-roi')
$session | Set-Content artifacts/pa3_active_session.txt -Encoding utf8
.\.venv\Scripts\python.exe scripts/run_pa3_phone_session.py --maze configs/mazes/complex_30x30.txt --planner bfs --lan-ip $lan --output $session --roi-size 320 --roi-full-refresh-ms 0
```

Không ghi đè log cũ. Giữ cấu hình điều khiển đã có với ngân sách 900 command;
90 bước lưới không đồng nghĩa 90 command. Nếu hết ngân sách, giữ log failed,
không tự tăng ngưỡng hoặc coi đó là hoàn thành.

Điện thoại: chọn Full HD, cố định giá đỡ, thấy đủ bốn góc, hiệu chuẩn lại, kiểm
tra lưới 30×30 rồi AUTO. Map đã nạp từ file nên không cần **Dựng bản đồ**.
Lượt đầu bật ROI; lượt đối chiếu tắt ROI trước AUTO, giữ cùng vị trí camera,
chất lượng và cấu hình điều khiển. Lưu cả hai log, ghi planner=BFS, seed=33,
camera/độ phân giải thực tế, ánh sáng và ROI bật/tắt. Dùng `/monitor` để xem
vùng crop; tránh để camera nhìn cả màn monitor có ảnh marker trùng.
ROI không bù được việc thiếu chi tiết quang học hoặc mất góc khỏi khung camera.

Kiểm tra offline ngày 2026-12-11 trên ảnh dựng/JPEG 88, năm vị trí dọc đường BFS
× tám góc quay: profile ô 40 px/marker 72 px nhận đủ robot, bốn góc và robot
trong ROI ở **40/40 ảnh gốc và 40/40 ảnh co vừa desktop 1920×1080**.
Ảnh gốc có HUD giả lập cao 1564 px, rộng 1520 px; cửa sổ dự kiến 952×980.
Đây là kiểm tra render/detector, chưa chứng minh tracking điện thoại hoặc AUTO.
Marker demo có kích thước lớn hơn ô, không đại diện tỷ lệ robot vật lý.

Bằng chứng và script tái lập:
`artifacts/test_reports/map30x30-cell40-marker72-20261211T162755/`
(`summary.json`, `samples.csv`, `arena_preview.png`, `verify_map.py`). Chạy lại:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe artifacts/test_reports/map30x30-cell40-marker72-20261211T162755/verify_map.py
```

Script đối chiếu map tái sinh từ seed với byte/hash đã lưu và kiểm tra liên thông,
BFS, marker/offset ROI; chỉ ghi lại bằng chứng offline trong thư mục đó, không
kết nối phiên live. Các lần thử profile không đạt được giữ trong các thư mục
`map30x30-20261211T162648`, `map30x30-marker72-20261211T162702` và
`map30x30-marker64-20261211T162715`: ô 32 px/marker 52 px mất robot khi co ảnh;
ô 32 px/marker 64 hoặc 72 px che marker góc ở vị trí đầu/cuối. Vì vậy dùng
**ô 40 px/marker 72 px** cho lần kiểm thử này.

## Dừng phiên

1. Bấm **DỪNG KHẨN CẤP** trên điện thoại.
2. Từ project root, yêu cầu recorder flush và đóng Phone HIL:

   ```powershell
   $session = (Get-Content artifacts/pa3_active_session.txt -Raw).Trim()
   New-Item -ItemType File -Path (Join-Path $session 'stop.request') -Force
   ```

3. Chọn cửa sổ Arena, nhấn **Q**; Dashboard chạy nền có thể giữ lại để xem kết quả.
   Nếu chạy bằng terminal thì dùng Ctrl+C để dừng Dashboard. Không kill Python
   hàng loạt vì có thể ảnh hưởng các công việc khác.
