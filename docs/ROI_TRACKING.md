# Phone HIL — full-frame và Digital ROI Tracking

Trạng thái 11/12/2026: đã triển khai, unit/regression/browser fixture đã kiểm tra.
Camera thật, FPS/Wi-Fi và accuracy sau đổi ROI cần đo lại; không coi ảnh dựng là
thực nghiệm vật lý. Không thay planning/policy, reward, đơn vị hoặc controller.

## Luồng xử lý

```mermaid
flowchart LR
    F[Camera: ảnh toàn khung] --> C[M04: hiệu chuẩn và dựng map]
    C --> H[Homography trong hệ pixel toàn khung]
    R[Camera: crop native ROI] --> D[M05: nhận diện trên ROI]
    D --> O[Cộng offset x,y vào corners và center]
    O --> H
    H --> P[Pose từ camera]
    P --> N[M07: controller hiện có]
    R --> V[Ghép ROI vào nền lưu trước: chỉ để xem]
    V --> M[PC monitor]
```

1. Camera xin Full HD 1920×1080, hoặc HD 1280×720; thiết bị có thể trả độ phân
   giải khác/portrait. Dùng `videoWidth/videoHeight` thực, không giả định kích thước.
2. Trước hiệu chuẩn, khi lái tay và trước nhịp AUTO đầu: gửi ảnh toàn khung.
   Calibration/MazeMap chỉ dùng raw full frame, không dùng ROI hay ảnh nền ghép.
3. AUTO đã có marker: server trả ROI khoảng 320×320 quanh vị trí quan sát vừa rồi.
   ROI tự nới nếu marker lớn, được kẹp vào biên ảnh. Browser dùng `drawImage`
   crop 1:1; không resize/phóng nội suy. Chỉ encode/upload phần crop.
4. M05 nhận diện trực tiếp trên crop, cộng offset về hệ toàn khung rồi mới dùng
   homography. Không cấp pixel nền lưu trước hoặc pose dự đoán vào detector/controller.
5. Không thấy marker: nhịp đó STOP theo navigator hiện có và yêu cầu full frame
   mới ở request kế tiếp. Watchdog và missing-frame limit vẫn có hiệu lực;
   không giữ lệnh chạy bằng pose cũ trong lúc tìm lại.

ROI không tăng góc nhìn hoặc tạo chi tiết quang học mới: camera vẫn phải thấy
trọn mê cung/bốn góc từ đầu và cố định sau hiệu chuẩn. Không có ngưỡng 25–30 px
hay sai số dưới 1 cm bảo đảm cho mọi camera; detector còn phụ thuộc blur, tương
phản, phối cảnh và thông số. Xem [tham số OpenCV ArUco](https://docs.opencv.org/doc/doxygen/html/d1/dcd/structcv_1_1aruco_1_1DetectorParameters.html).

## Cấu hình và thao tác

Camera mặc định yêu cầu Full HD; có HD 720p, HD 4:3 và tiết kiệm Wi-Fi. Chọn
**ROI tự động khi AUTO** trước lượt; lựa chọn khóa khi AUTO. Bỏ chọn để đối chiếu
full-frame sau Reset/hiệu chuẩn với cùng góc máy và điều kiện.

Lệnh Phone HIL/recorder đều nhận:

```powershell
--roi-size 320 --roi-full-refresh-ms 0
```

- `0`: full-frame cho khởi tạo/hiệu chuẩn/lái tay và khi cần bắt lại; AUTO còn lại dùng ROI.
- Mặc định `2000`: thêm full-frame thưa mỗi 2 giây để làm mới toàn cảnh.
- `roi-size` từ 64 đến 2048 px; cửa sổ thực có thể nới theo marker/kẹp theo ảnh.
  Không thay cell size hoặc calibration khi đổi kích thước ROI.

Ví dụ policy 15×15 với recorder:

```powershell
$env:PYTHONPATH = 'src'
$lan = .\.venv\Scripts\python.exe -c "from maze_robot.app.phone_hil_server import detect_lan_ip; print(detect_lan_ip())"
$session = Join-Path (Get-Location) ('artifacts/hil_runs/phone-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-roi')
$session | Set-Content artifacts/pa3_active_session.txt -Encoding utf8
.\.venv\Scripts\python.exe scripts/run_pa3_phone_session.py --lan-ip $lan --policy artifacts/policies/complex_15x15.json --output $session --roi-size 320 --roi-full-refresh-ms 0
```

Đặt điện thoại cố định → tải lại trang điện thoại → Full HD + ROI → bật camera
→ Reset → chờ ảnh toàn khung → hiệu chuẩn bốn góc → AUTO. Dựng Map bằng full-frame
nếu cần; với saved map/policy khớp nhau có thể bỏ bước dựng lại.

Trang `/monitor` vẫn xem toàn cảnh, nhưng nền là ảnh full-frame nhận trước đó,
chỉ ROI có pixel mới giữa các lần full-frame. Viền ROI và tuổi nền được hiển thị;
preview encode tối đa khoảng 3 FPS khi ROI, độc lập với mỗi nhịp điều khiển.
Ảnh preview trên điện thoại tải lại ở frame full để tránh tải ngược toàn ảnh ở
mọi ROI. Không lấy ảnh ghép này làm ảnh đo calibration hoặc ground truth.

Nếu thay góc máy/resolution, STOP và Reset/hiệu chuẩn lại. Chỉ dùng một nguồn
camera; không chạy IP camera và browser camera đồng thời. Nhịp browser hiện 160 ms
(tối đa danh nghĩa 6,25 frame/s), nên tăng tốc detector không đồng nghĩa FPS cả
hệ thống tăng cùng hệ số. Giới hạn tuổi ảnh cộng thời gian Canvas/JPEG trước gửi
và thời gian nhận/decode phía server; chưa phải timestamp exposure của cảm biến.

## Hợp đồng JPEG/metadata (M05–M07–M08)

POST `/api/frame`, body JPEG. Header `X-Frame-Metadata` là JSON tối đa 1024 ký tự:

```json
{"full_width":1920,"full_height":1080,"x":640,"y":300,"context_id":"server-issued-context","frame_id":12,"acquisition_age_ms":8.3}
```

JPEG ROI ví dụ 320×320, `(x,y)` là góc trái-trên trong ảnh toàn khung. Tọa độ phải
là số nguyên, kích thước dương ≤8192, ROI nằm trọn trong ảnh. Crop phải khớp ROI
server vừa yêu cầu (size và origin), context hiệu chuẩn/AUTO và global dimensions
của calibration. Crop resize, context cũ hoặc ROI trước seed full-frame bị từ chối.

Không có header: API cũ vẫn là full-frame. M07 `process_frame` thêm keyword
`frame_geometry=None`, mặc định giữ contract ảnh toàn khung như trước.
Lỗi crop/context cần bắt lại trả HTTP 409 với `request_full_frame:true`, đã STOP
nếu đang AUTO. Lỗi metadata/bounds khác trả 400 và dừng an toàn. Không cập nhật
camera freshness bằng crop bị từ chối; watchdog vẫn chạy độc lập.

Calibration/Reset/chuyển AUTO tạo context mới. Nếu bấm hiệu chuẩn ngay sau Reset
khi ảnh mới chưa tới, UI yêu cầu chờ full frame; không lấy ảnh ghép hoặc raw full
frame cũ để giả làm ảnh mới nhất.

## Log và kiểm chứng

Log schema v2 giữ nguyên telemetry/codes và bổ sung:

- `roi_protocol`: window, chu kỳ full-frame, chu kỳ preview, native-pixel flag.
- `frame_transport`: mỗi packet được chấp nhận trong AUTO, timestamp, frame ID,
  loại full/roi, crop/global size, số byte JPEG thực nhận, decode time, acquisition
  age đã biết và thời gian xử lý đến trước serialize/base64 response.
- Status `tracking`: ROI yêu cầu tiếp theo, context, yêu cầu full, tuổi nền,
  số frame preview đã encode và transport của packet gần nhất.

`payload_bytes` không bao gồm HTTP/TLS, preview tải xuống hoặc request bị từ chối;
nguồn BGR nội bộ không có byte mạng được ghi `null`. Preview ngoài AUTO không
được thêm vào số liệu lượt. Reset giữ telemetry và transport của lượt cũ.

Đã chạy 199 tests + 51 subtests, Ruff, Doctor và browser fixture full→ROI→mất
marker/STOP→fresh global→reacquire; gồm portrait/landscape, perspective, crop resize,
stale context, watchdog và độ mới ảnh. Dọn body HTTP nhỏ chỉ thực hiện **sau**
STOP, có giới hạn kích thước/thời gian, để tránh reset kết nối do body chưa đọc.

Bộ đo tái lập (ảnh dựng; không liên hệ server hoặc robot):

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_roi_tracking.py --output artifacts/roi_benchmark_new --repeats 5
```

1920×1080 native canvas, ROI320, JPEG88, 24 góc ×5 lần/mode. Lần đo ở
`artifacts/test_reports/roi-20261211T090142Z/benchmark/`: hai mode nhận đúng 120/120
marker; median full 53.076 byte / ROI 8.550 byte (giảm 83,89%). Detector
10,133→1,581 ms (6,41×), encode+decode+detector 19,009→2,512 ms (7,57×).
CSV sample, JSON config/package/thread/source hashes được giữ. Timings thay đổi
theo máy/tải; không suy thành Wi-Fi speedup, latency cả pipeline hoặc accuracy
vật lý. Muốn đo camera thật cần các lượt full/ROI cùng setup/calibration/control,
ghi protocol trước lượt và giữ failed/stopped; không sửa số liệu cũ.

## Lượt camera thật PA3 30×30 — 11/12/2026

Run `0f799a9c74ff4738a2a30f42fc82489e`, Android Chrome quan sát Arena trên PC,
BFS seed33, ô40/marker72, ROI320, chu kỳ full0, ảnh thực1080×1920. Log xác nhận
GOAL_REACHED sau392,797 giây, 870/900 command, 18 recovery. Có2290 packet AUTO:
2274 ROI và16 full, thông lượng chấp nhận trung bình5,83 packet/s theo timestamp.
15 frame thiếu ID7 (0,66%, chuỗi dài nhất1); cả15 đều STOP và packet tiếp theo
là full mới. Không có reason pose ngoài ô trong log.

Median JPEG ROI27.367 byte so với full339.731,5 byte; decode0,557/8,779 ms,
process27,151/58,696 ms. Các nhóm lấy tại thời điểm/vị trí khác nhau trong cùng
lượt, không phải đối chứng A/B; không kết luận FPS tăng hoặc accuracy dưới1cm.
Snapshot GET Arena sau khi người dùng báo hoàn thành: đúng ô(28,28), STOP,
cách tâm2,97cm với tolerance3,5cm, counter va tường0. Đây là ground truth mô
phỏng tại một thời điểm sau lượt, không phải ground truth camera đồng bộ.

Bằng chứng: [audit JSON](../artifacts/hil_runs/phone-20261211-163524-30x30-roi/audit-20261211T095511Z/summary.json),
CSV từng packet, snapshot nguyên log kèm SHA256 và snapshot Arena cùng thư mục.
Một lượt BFS đủ chứng minh luồng camera/ROI/fallback đã hoạt động trên map này;
Q-Learning30×30, tính ổn định nhiều lượt, full-only đối chứng, accuracy vật lý
và Sim-to-Real robot vẫn chờ kiểm chứng. Run metadata đang rỗng, không dùng
lượt này để suy ra matched protocol hoặc gán nhãn điều kiện chưa được ghi.
