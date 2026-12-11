# M08 — Trung tâm dự án

> Cập nhật 2026-12-10: giữ các chức năng bên dưới và thêm tab **Thực nghiệm & PA3**.
> Tab đọc bảng/4 biểu đồ từ `artifacts/thesis_eval`, kiểm tra SHA-256, cho chọn
> kích thước, tải dữ liệu và xem protocol ID. Log thật khớp protocol từ
> `artifacts/sim_to_real` mới tạo gap. PA3 có Arena liên tục + Phone HIL qua camera;
> kiểm chứng mới nhất ở `artifacts/test_reports/latest.json`. Các kết quả 2026-10-31
> bên dưới là lịch sử, không thay thế trạng thái hiện tại trong [EXPERIMENTS.md](EXPERIMENTS.md).

## Mục tiêu và phạm vi

Một giao diện để xem kết quả thực tế, theo dõi tiến độ phát triển và chạy thử
mô phỏng. Chỉ sửa M08/app và điểm điều hướng dashboard do integrator quản lý;
giữ API core/RL/control/hardware và các màn module hiện có.

## Mở giao diện

Nhấp đúp `Mo_giao_dien.cmd` ở project root trên Windows. Hoặc:

```powershell
cd Robot-Giai-Me-Cung-RL
.\.venv\Scripts\python.exe -m streamlit run src/maze_robot/app/dashboard.py
```

Truy cập `http://127.0.0.1:8501`. Chỉ bind localhost; không triển khai public.

## Các thao tác chính

1. **Tổng quan:** xem số lần chạy và map, tỷ lệ Q-learning đạt đích trên các
   run đã lưu, kết quả gần nhất và thống kê BFS/A*/RL; tải toàn bộ CSV.
2. **Kết quả đã lưu:** lọc map và đạt/chưa đạt, chọn run theo thời gian/seed.
   Xem số bước, va tường, hiệu quả, thời gian và lý do kết thúc. Replay từng
   bước hoặc bật tự động phát. Cuộn xuống xem curves và tải báo cáo/policy.
3. **Thử lại:** `Đánh giá lại policy` dùng checkpoint của run, không training.
   `Chạy thử controller mock` cho thử budget nhỏ hoặc stale pose. Không gửi
   lệnh thiết bị thật, không ghi đè kết quả gốc.
4. **Thử nghiệm mới:** chọn nguồn maze, cấu hình episodes/horizon và 1–10 seed
   khác nhau. Có thể chỉnh alpha/gamma/epsilon/reward penalty. Nhấn
   `Huấn luyện & lưu kết quả`; mỗi seed tạo run riêng, rồi xem lại ở tab kết quả.
   Maze no-path vẫn lưu đánh giá thất bại, không tạo policy giả.
5. **Tiến độ:** snapshot có ngày ở `configs/project_progress.json`; bảng kiểm
   chứng gần nhất đọc `artifacts/test_reports/latest.json`. Không suy ra
   hardware acceptance từ unit/browser tests.
6. Sidebar **Kiểm thử module** giữ nguyên các tab M00–M09.

## Dữ liệu và kiến trúc

- `workbench.py`: presentation và session state; charts, replay fragment,
  form training và hành động thử lại dùng các API công bố.
- `run_store.py`: discovery report lẻ/batch; validate schema, hash/config,
  route và metrics; bỏ qua báo cáo hỏng có cảnh báo. Chỉ đọc các file tải xuống
  được cho phép bên trong thư mục run.
- Form training gọi `run_experiment`/`write_experiment` cũ. Report/policy là
  nguồn dữ liệu bền vững, không phụ thuộc session UI còn mở.
- `project_progress.json` là tiến độ khai báo được quản lý cùng mã nguồn;
  `latest.json` là snapshot kiểm thử, không tự chạy test mỗi khi mở UI.
- Các run thất bại luôn có trong mẫu số tổng quan; bộ lọc chỉ ảnh hưởng danh
  sách xem. Không có số demo ngẫu nhiên hoặc fake training metrics.

## Kiểm chứng và handoff

Trạng thái: **implemented+unit-tested**, browser automation PASS.
Kiểm chứng 2026-10-31 trên Windows/Python 3.12.10, Streamlit 1.66.1:

| Kiểm tra | Kết quả |
|---|---|
| Full `pytest -q` | **58 passed, 46 subtests passed in 11.73s**, không SKIP |
| `ruff check src tests` | PASS |
| Dependency doctor | PASS |
| AppTest trung tâm dự án | PASS: empty state, nhiều seed, lưu/nạp lại, replay, re-evaluate, stale pose, filter, no-path và input lỗi |
| AppTest module lab cũ | PASS sau khi thêm sidebar điều hướng |
| Browser → xử lý → lưu → hiển thị | PASS, tạo run mới `30e53599c9214b19a2b74ae929005c56`, số run tăng 10 → 11 |
| Browser tự động phát/pause | PASS bằng thao tác chuột CDP; robot chuyển ô, không có lỗi JavaScript |
| Server | Uvicorn/Streamlit lắng nghe `127.0.0.1:8501`; health HTTP 200 |
| Manual sign-off / robot thật | NOT RUN |

Bằng chứng tại máy:

- `artifacts/test_reports/latest.json`: bản ghi 58 test, lint/doctor và browser.
- `artifacts/test_reports/browser_ui.json`: full flow tạo run thật.
- `artifacts/test_reports/browser_replay.json`: kiểm chứng autoplay/pause,
  không training thêm hoặc sửa báo cáo gốc.
- `artifacts/screenshots/project-overview.png`, `saved-result-replay.png`,
  `new-experiment.png`, `project-progress.png`: ảnh từ trình duyệt thực.

Lần chạy browser đầu trong sandbox không mở được cổng DevTools; đã dùng
quyền thực thi browser được cấp, profile riêng và chỉ truy cập localhost.
Server được restart để nhận module UI mới. Nút toggle cần thao tác chuột
CDP thay vì synthetic DOM click trong test harness; không thay logic replay
để vượt qua test. Không còn lỗi ứng dụng được ghi nhận trong browser flow.

Không đánh dấu `ui-tested`/nghiệm thu thủ công từ browser automation. Các
file artifacts là bằng chứng cục bộ, được gitignore; script bên dưới tái tạo
được screenshot và run kiểm chứng.

Lệnh kiểm tra:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m maze_robot doctor
.\.venv\Scripts\python.exe scripts/verify_workbench_browser.py
```

Script browser yêu cầu Chrome/Edge và server đang chạy. Dùng profile tạm
trong artifacts, không dùng profile duyệt web của người dùng; tạo một run
training thật để xác nhận luồng UI → xử lý → lưu → hiển thị. Mỗi lần chạy
script thêm một run mới vào số liệu tổng quan.

Thêm `--replay-only` để chỉ kiểm tra playback/evaluate/progress, không tạo
run training mới. Giao diện chạy được hoàn toàn bằng AppTest khi không có
browser; browser automation là lớp kiểm chứng bổ sung có screenshot.

## Giới hạn

Grid/mock, chưa có dynamics hoặc camera/robot thật. Một Q-table cho từng maze;
benchmark nhiều maze là training riêng, không chứng minh unseen generalization.
Giao diện đọc dữ liệu cục bộ; không có phân quyền/multi-user hay deployment public.
