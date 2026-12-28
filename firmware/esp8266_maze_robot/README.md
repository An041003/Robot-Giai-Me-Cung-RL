# Firmware ESP8266 NodeMCU + Motor Shield L293D

Firmware tương thích trực tiếp với `HttpWifiTransport` (`src/maze_robot/hardware/transports.py`) của đồ án qua Wi-Fi 2.4 GHz.

## 1. Sơ đồ chân trên Shield L293D (cắm thẳng NodeMCU)

- `D1` (`GPIO5`) → `PWMA` (tốc độ Motor A — mặc định bánh trái)
- `D3` (`GPIO0`) → `DA` (chiều quay Motor A)
- `D2` (`GPIO4`) → `PWMB` (tốc độ Motor B — mặc định bánh phải)
- `D4` (`GPIO2`) → `DB` (chiều quay Motor B)

> **Lưu ý nguồn pin:** Dùng **2 pin 18650 (7.4V)** cấp vào chân `VM`/`GND` của shield. Nếu bị sụt áp làm ESP8266 reset khi chạy motor, tháo jumper nối `VIN–VM` trên shield và cấp riêng nguồn 5V vào cổng Micro-USB của NodeMCU.

## 2. Cấu hình Wi-Fi (không commit mật khẩu lên Git)

1. Sao chép `secrets.example.h` thành `secrets.h` trong cùng thư mục `firmware/esp8266_maze_robot/`.
2. Điền tên và mật khẩu mạng **Wi-Fi 2.4 GHz** (chung router với PC và điện thoại; ESP8266 không hỗ trợ 5 GHz).
3. File `secrets.h` đã được `.gitignore` loại trừ tự động.

## 3. Nạp code qua Arduino IDE hoặc `arduino-cli`

- Board: **NodeMCU 1.0 (ESP-12E Module)** (`esp8266:esp8266:nodemcuv2`)
- Cổng: **`COM5`** *(Silicon Labs CP210x)*
- Baud nạp: `115200` (hoặc `921600`)
- Sau khi nạp xong, mở Serial Monitor `115200` baud để xem dòng:
  `[READY] Robot IP: http://192.168.x.x`

## 4. Kiểm tra an toàn trước khi đặt xuống sàn

1. **Nhấc bánh xe lên khỏi bàn (bánh treo).**
2. Gửi `F`, `L`, `R`, `S` trong Serial Monitor (hoặc `curl` tới `POST /cmd`):
   - Nếu 1 bánh quay lùi khi bấm `F` → đổi `INVERT_LEFT` hoặc `INVERT_RIGHT` thành `true` (hoặc đảo 2 dây motor đó trên cầu đấu xanh).
   - Nếu bấm `L` mà xe quay sang phải → đổi `SWAP_LEFT_RIGHT` thành `true`.
3. Xác nhận motor **tự dừng** sau ~250 ms (`pulse_complete`) và dừng ngay lập tức khi gọi `POST /stop`.
4. Kiểm tra trên PC bằng `curl.exe`:
   ```powershell
   curl.exe http://<ROBOT-IP>/health
   curl.exe -X POST http://<ROBOT-IP>/cmd -H "Content-Type: application/json" -d "{\"cmd\":\"FORWARD\",\"speed\":0.45,\"duration_ms\":200,\"seq\":1}"
   curl.exe -X POST http://<ROBOT-IP>/stop
   ```
5. Khi mọi xung an toàn đã đạt, cập nhật bản sao cấu hình hardware (không commit IP riêng tư nếu công khai):
   ```json
   {
     "mode": "wifi",
     "endpoint_url": "http://<ROBOT-IP>",
     "hardware_enabled": true
   }
   ```

## mDNS và cân chỉnh PWM

Firmware đăng ký `http://mazerobot.local` và service HTTP sau khi kết nối Wi-Fi;
`/health` và `/state` có trường `hostname`. Nếu mạng chặn multicast, dùng IP
Serial làm dự phòng. `MDNS.update()` chạy cùng vòng lặp watchdog.

`LEFT_PWM_SCALE` và `RIGHT_PWM_SCALE` mặc định 1.0, áp lên PWM sau ngưỡng
khởi động và kẹp trong `[0, PWM_MAX_SAFE]`. Giữ `INVERT_RIGHT=true` đã xác nhận.
Không đổi `MAX_PULSE_MS=1000`; nạp firmware không cần thử lệnh chuyển động.

```powershell
arduino-cli compile --fqbn esp8266:esp8266:nodemcuv2 --warnings all firmware/esp8266_maze_robot
arduino-cli upload --fqbn esp8266:esp8266:nodemcuv2 --port COM5 firmware/esp8266_maze_robot
curl.exe http://mazerobot.local/health
curl.exe -X POST http://mazerobot.local/stop
```

Vận hành và cân chỉnh trên bạt: [REAL_ROBOT_9X9.md](../../docs/REAL_ROBOT_9X9.md).
