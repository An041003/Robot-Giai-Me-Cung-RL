# Thực nghiệm camera PA3 và chuẩn bị robot vật lý

Tài liệu vận hành kỹ thuật cho PGNV nội dung 4–6. Cập nhật 11/12/2026: điện thoại
Android Chrome đã kết nối LAN/HTTPS, hiệu chuẩn và chạy PA3 đến đích trên 5×5,
15×15 và30×30. Lượt15×15 cố định camera đã giảm lỗi so với lượt cầm tay;
lượt30×30 dùng BFS+ROI đã đến đích392,797 giây, 870/900 lệnh, thiếu marker
15/2290 frame; cả15 STOP và quét full lại. Snapshot Arena sau lượt lệch tâm
2,97cm, tolerance3,5cm, counter va tường0. Xem
[audit30×30](../artifacts/hil_runs/phone-20261211-163524-30x30-roi/audit-20261211T095511Z/summary.json).
Chưa có ground truth đồng bộ theo frame, full-only đối chứng hoặc lặp nhiều lượt
để nghiệm thu accuracy/độ ổn định. Ngân sách30×30 chỉ còn30 lệnh; phải đánh giá
lượt dài trước khi chuyển thông số này lên robot. Không tự tăng safety budget.
Robot vật lý, matched Sim-to-Real, ground-truth accuracy, video và phản hồi người
dùng vẫn chưa được kiểm chứng. Hướng dẫn Phone HIL hiện hành: [PA3 Phone Demo](PA3_PHONE_DEMO.md).

## PA3 trên màn hình PC

1. Cùng project/.venv và `PYTHONPATH=src`, mở Arena và Phone HIL trong hai terminal.
   Điện thoại và PC cùng LAN; `hil-server --https` tạo certificate tự ký bằng
   OpenSSL. Trình duyệt cần chấp nhận certificate cục bộ trước khi cấp camera;
   nếu camera browser không chạy, dùng IP Webcam hoặc webcam USB qua ô nguồn camera.
2. Để dùng chính maze/policy của benchmark 5×5:

   ```powershell
   python -m maze_robot arena --maze artifacts/thesis_eval/control_maze_5.txt
   python -m maze_robot hil-server --policy artifacts/thesis_eval/control_policy_5.json --eval-config configs/evaluation.json --https
   ```

   Có thể thay 5 bằng 7 hoặc 9. Khi dùng generator, cả hai lệnh phải cùng
   `--rows`, `--cols`, `--seed`. Policy phải thuộc đúng map/start/goal.
3. Giữ điện thoại cố định nhìn đủ 4 marker: 0 TL, 1 TR, 2 BR, 3 BL. ID 7 trên robot.
   Marker forward là cạnh ArUco 0→1, phải trùng hướng tiến. Không bật chế độ mirror.
   `board_margin_m` là khoảng từ góc mê cung tới tâm marker theo cả hai trục;
   Arena mặc định 0.75 × cell size, không áp dụng ngầm cho bản in vật lý.
4. Bật camera → **Hiệu chuẩn 4 góc** → **Dựng Map** khi robot không che ô cần đo.
   M04 hiện phân loại vùng giữa ô tối/sáng trên grid đã biết; start/goal cấu hình.
   Đối chiếu toàn bộ map với thực tế. Mê cung tường mỏng dạng segment có thể cần
   adapter perception riêng sau khi có mẫu ảnh, không được mặc định hỗ trợ.
5. Điền **Protocol ID** từ manifest, điều kiện thực tế và seed/mã lượt. Lưu protocol
   trước AUTO. Dùng đúng config; không đổi nhãn chỉ để làm cho log khớp.
6. AUTO → tiêm disturbance theo protocol đã ghi → kiểm tra STOP khi che marker,
   khôi phục pose và xác nhận đích. Camera ngừng gửi frame quá age limit sẽ
   kích hoạt watchdog độc lập; FAILED/E-STOP cần Reset trước lượt mới.
7. **Tải log JSON** và **Tải calibration**. Export trước khi đổi map/calibration.
   Reset lưu lượt cũ vào `archived_runs` trong log phiên, không xóa thất bại.
   Giữ mỗi lượt/mỗi phiên dưới `artifacts/hil_runs/`, kèm hình/video và điều kiện thật.

## Ghép robot qua cùng kiến trúc lõi

Trước khi mở motor, cần xác nhận loại robot/MCU, firmware, kích thước và giới hạn
tốc độ/xung, giao thức, nguồn camera và nút STOP. Không có thông số được đo sẵn.

`configs/hardware.json`:

- `mode: "shadow"`, `hardware_enabled: false`: chạy khô toàn pipeline, không mở cổng.
- `mode: "wifi"`, endpoint do người vận hành điền, `hardware_enabled: true`:
  HTTP `POST /cmd` JSON `{"cmd":"FORWARD","speed":0.45,"duration_ms":250,"seq":1}`;
  `POST /stop` phải dừng ngay. Robot trả JSON object và không trả `ok:false`/error
  khi đã chấp nhận. Chưa có ACK sequence protocol bắt buộc được xác nhận với firmware.
- `mode: "serial"`, COM/baud do người vận hành xác nhận, `hardware_enabled: true`:
  line ASCII `F,0.45,250,1\n`, token qua `command_map`. Write timeout bằng
  `timeout_s`; Serial driver hiện không chờ ACK. Firmware cần hiểu thời hạn xung.

Các giá trị mặc định chỉ phục vụ mô phỏng/adapter, không phải thông số thiết bị.
Nếu firmware khác packet mẫu, sửa/thêm adapter tại M09, giữ nguyên M03/M06/M07.
Firmware phải tự dừng khi hết thời hạn xung, khi link mất hoặc watchdog hết hạn;
PC gửi STOP không thể bảo đảm robot đã dừng nếu đường truyền đã đứt.

Quy trình: shadow → bánh treo/motor chưa cấp nguồn → một xung tốc độ thấp có người
giám sát → STOP tại chỗ → thử mất camera/link → chạy route ngắn → nhiều lượt.
Đặt `--cell-size` và `--board-margin` theo số đo thực; đo pulse speed rồi cập nhật
control estimates trong bản sao config thử nghiệm. Thay đổi đó tạo protocol ID
mới và phải chạy baseline mô phỏng tương ứng để so sánh công bằng.

## Thu số liệu và tính gap

- Cùng map/start/goal, policy, hình học, budgets, mức nhiễu và kịch bản đẩy/che;
  ghi rõ điều kiện thực tế không thể khớp hoàn toàn noise model mô phỏng.
- Lặp nhiều lượt, giữ cả failure/E-STOP. Ghi ground truth độc lập bằng thước/vạch
  tham chiếu ở nhiều điểm và hướng để đo error vị trí/góc; calibration thực cần
  kiểm tra lens distortion, ánh sáng, độ nghiêng và chiều cao marker so với mặt bàn.
- Kiểm tra riêng false goal: khoảng cách thật tới tâm đích có đạt tolerance hay
  chỉ pose camera đạt? Bộ mô phỏng đã cho thấy ca camera báo đích nhưng ground
  truth còn ngoài tolerance; chưa có safety margin đã được nghiệm thu cho robot.

```powershell
python -m maze_robot eval-real --logs artifacts/hil_runs --sim-summary artifacts/thesis_eval/open_vs_closed_summary.json --output artifacts/sim_to_real
```

Tool xuất `measured_runs.csv`, `sim_to_real_gap.csv`, `sim_to_real_summary.json`,
báo log lỗi/thiếu metadata và lượt chưa kết thúc. Dashboard hiển thị bảng gap khi
có dữ liệu khớp. Camera LAN/TLS đã được thử với điện thoại thật; ground-truth error
vật lý, firmware/watchdog/ACK, RTT, manual UI sign-off, video và phản hồi người dùng
vẫn **chờ thực nghiệm**, không được
đánh dấu hoàn tất bằng unit tests hay log render synthetic.
