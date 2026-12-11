# Phiếu phản hồi và kịch bản trình diễn hệ thống robot giải mê cung

**Trạng thái ngày 10/12/2026:** biểu mẫu và kịch bản đã chuẩn bị; chưa thu phản
hồi, chưa quay video vật lý. Quy mô dự kiến 3–5 người, thời lượng video dự kiến
3–5 phút. Các con số này là kế hoạch, không phải kết quả đã thực hiện.

## 1. Thông tin phiên dùng thử

Mỗi người điền một phiếu riêng. Có thể dùng mã thay tên; không cần số điện thoại,
email hoặc thông tin định danh không phục vụ đánh giá.

| Trường | Nội dung do người tổ chức/người dùng điền |
|---|---|
| Mã phiếu / mã người tham gia | [CHƯA THU THẬP] |
| Ngày, địa điểm và người hướng dẫn | [CHƯA THU THẬP] |
| Kinh nghiệm liên quan | [CHƯA THU THẬP] |
| Chế độ thực sự đã thử | [ ] Dashboard mô phỏng; [ ] Phone Camera HIL; [ ] Robot vật lý |
| Thiết bị và phiên bản/source snapshot | [CHƯA THU THẬP] |
| Map / policy / protocol ID / run ID | [CHƯA THU THẬP] |
| Các tác vụ đã làm | [ ] Khởi chạy; [ ] Xem kết quả; [ ] Hiệu chuẩn; [ ] AUTO; [ ] Đẩy lệch; [ ] STOP; [ ] Tải log |
| Mức hỗ trợ nhận được | [ ] Tự thao tác; [ ] Có gợi ý; [ ] Người hướng dẫn làm thay một phần |
| Đồng ý ghi nhận phản hồi cho đồ án | [ ] Có; [ ] Không |
| Đồng ý xuất hiện trong video, nếu có quay | [ ] Có; [ ] Không; [ ] Không áp dụng |

Chỉ thu phản hồi khi người tham gia đồng ý. Không mặc định sự đồng ý về phản hồi
đồng thời là đồng ý ghi hình. Không dùng chế độ mô phỏng làm bằng chứng họ đã
trải nghiệm robot vật lý.

## 2. Năm tiêu chí phản hồi

Với tiêu chí 1–4: **1** rất khó/không rõ/không hài lòng; **2** khó; **3** trung
bình; **4** dễ/rõ/hài lòng; **5** rất dễ/rất rõ/rất hài lòng. Chọn **N/A** khi
chưa được thử hoặc không đủ quan sát. Chỉ chọn một mức cho mỗi tiêu chí.

| Tiêu chí | Câu hỏi | Lựa chọn và ghi chú |
|---|---|---|
| 1. Dễ cài đặt và vận hành | Bạn có hiểu cách mở hệ thống, chọn chế độ và bắt đầu tác vụ không? | [ ] 1 [ ] 2 [ ] 3 [ ] 4 [ ] 5 [ ] N/A. Ghi chú: … |
| 2. Độ trực quan của UI | Bạn có phân biệt được maze, pose, route, trạng thái và kết quả đạt/thất bại không? | [ ] 1 [ ] 2 [ ] 3 [ ] 4 [ ] 5 [ ] N/A. Ghi chú: … |
| 3. Độ ổn định bám đường quan sát được | Trong chế độ đã thử, chuyển động và phản ứng khi lệch có đáp ứng kỳ vọng của bạn không? | [ ] 1 [ ] 2 [ ] 3 [ ] 4 [ ] 5 [ ] N/A. Nêu chế độ/run quan sát: … |
| 4. Khả năng nhận biết và dùng STOP | Bạn có dễ tìm, bấm STOP và nhận biết trạng thái dừng trên UI không? | [ ] 1 [ ] 2 [ ] 3 [ ] 4 [ ] 5 [ ] N/A. Ghi chú: … |
| 5. Góp ý cải thiện | Điều gì gây khó hiểu nhất và bạn muốn sửa điều gì trước? | Câu trả lời mở: [CHƯA THU THẬP] |

Điểm về STOP phản ánh trải nghiệm thao tác/hiển thị, không thay thế phép đo
latency dừng, safety interlock hoặc nghiệm thu watchdog/motor thực.

## 3. Ghi nhận tác vụ và tình huống quan sát

| Tác vụ | Kết quả quan sát | Lỗi/vướng mắc | Bằng chứng liên quan |
|---|---|---|---|
| Mở đúng ứng dụng/chế độ | [CHƯA THU THẬP] | … | Screenshot/run ID: … |
| Đọc được kết quả và phần thất bại | [CHƯA THU THẬP] | … | … |
| Hiệu chuẩn đủ marker, nếu được thử | [CHƯA THU THẬP] hoặc N/A | … | Calibration/frame: … |
| AUTO và quan sát route, nếu được thử | [CHƯA THU THẬP] hoặc N/A | … | Log: … |
| Quan sát disturbance/recovery | [CHƯA THU THẬP] hoặc N/A | … | Event/video time: … |
| STOP và nhận biết trạng thái | [CHƯA THU THẬP] hoặc N/A | … | Log/video time: … |
| Tải log hoặc xem biểu đồ | [CHƯA THU THẬP] | … | … |

Không đánh dấu thành công nếu người hướng dẫn thực hiện thay. Nếu tác vụ không
phù hợp thiết bị có sẵn, ghi N/A và giữ rõ phạm vi thực sự được trải nghiệm.

## 4. Cách tổng hợp sau khảo sát

Mẫu 3–5 người chỉ phục vụ phản hồi ban đầu, chưa đại diện cho quần thể người dùng.
Với mỗi tiêu chí 1–4, báo số câu trả lời hợp lệ, số N/A, phân bố 1–5 và có thể
thêm median/mean với cách tính được nêu. Không coi N/A là 0 hoặc chia theo tổng
số người khi có người không đánh giá tiêu chí đó. Tiêu chí 5 được tổng hợp định
tính, không tự gán điểm số cho ý kiến mở.

| Tiêu chí | n hợp lệ | n N/A | Phân bố điểm 1–5 | Mean/median nếu tính | Vấn đề chính |
|---|---|---|---|---|---|
| Dễ cài đặt/vận hành | [CHỜ SỐ LIỆU THỰC TẾ] | … | … | … | … |
| UI trực quan | [CHỜ SỐ LIỆU THỰC TẾ] | … | … | … | … |
| Ổn định bám đường | [CHỜ SỐ LIỆU THỰC TẾ] | … | … | … | … |
| Trải nghiệm STOP | [CHỜ SỐ LIỆU THỰC TẾ] | … | … | … | … |
| Góp ý mở | [CHỜ SỐ LIỆU THỰC TẾ] | … | Không áp dụng | Không áp dụng | … |

Giữ nội dung phản hồi gốc; khi trích dẫn trong báo cáo dùng đúng ý người trả lời
và mã phiếu. Phân biệt đề xuất, thay đổi đã thực hiện và thay đổi đã kiểm chứng.

## 5. Kịch bản video trình diễn 3–5 phút

Đây là timeline đề xuất cho video khoảng 4 phút 30 giây. Nếu không có camera
điện thoại/robot thật, ghi rõ video chỉ trình diễn mô phỏng; không dùng ảnh render
hoặc HTTP test để thay cảnh robot vật lý.

| Thời gian dự kiến | Cảnh và thao tác | Bằng chứng cần xuất hiện |
|---|---|---|
| 00:00–00:30 | Giới thiệu đề tài, chế độ demo và bố trí PC/camera/robot | Nhãn Simulation, Phone HIL hoặc Real đúng với thiết bị; maze/start/goal |
| 00:30–01:10 | Mở Arena hoặc mê cung vật lý, bật camera, hiệu chuẩn 4 góc | Marker 0/1/2/3, robot ID 7; calibration và world pose hợp lệ |
| 01:10–02:00 | Chọn policy Q-Learning đúng map, bật AUTO | Route/target/pose; policy đã lưu, không đổi sang BFS mà vẫn gọi là RL |
| 02:00–02:50 | Tiêm disturbance hoặc đẩy lệch có kiểm soát, quan sát recovery | Thời điểm/tác động thực; giữ cả đoạn không phục hồi hoặc thất bại |
| 02:50–03:20 | Bấm EMERGENCY STOP | UI báo STOP mới; robot/Arena dừng, log sự kiện tương ứng |
| 03:20–04:05 | Tải log, xem kết quả và biểu đồ | Run ID, success/failure, điều kiện và protocol; không chỉ chiếu lượt tốt |
| 04:05–04:30 | Nêu kết quả đã đo, phần chờ thiết bị và hạn chế | Phân biệt dữ liệu render, camera HIL và robot thật |

### Chuẩn bị trước khi quay

1. Xác nhận đúng map/policy, hình học, calibration và cấu hình an toàn đã được
   kiểm tra. Với robot, thực hiện quy trình shadow/low-speed/STOP theo
   [PHYSICAL_EXPERIMENTS.md](PHYSICAL_EXPERIMENTS.md).
2. Đặt máy quay thấy được thao tác và phản ứng; nếu ghi màn hình, giữ timestamp
   hoặc mốc để đối chiếu log. Chuẩn bị nút STOP và người giám sát cho thiết bị thật.
3. Lưu log gốc trước reset/đổi calibration. Nếu dựng video từ nhiều lượt, ghi rõ
   các run ID và không ghép thành một lượt liên tục giả.
4. Chỉ đưa người dùng vào video nếu họ đã đồng ý. Bản video công khai không để
   lộ thông tin cá nhân hoặc credential thiết bị.

### Hồ sơ sau khi quay

| Trường | Nội dung |
|---|---|
| File video, ngày quay, thời lượng thực | [CHỜ SỐ LIỆU THỰC TẾ] |
| Loại demo và thiết bị thực sự dùng | [CHỜ SỐ LIỆU THỰC TẾ] |
| Map/policy/protocol và run IDs | [CHỜ SỐ LIỆU THỰC TẾ] |
| Log/calibration/ground truth đi kèm | [CHỜ SỐ LIỆU THỰC TẾ] |
| Các lượt lỗi hoặc phần đã cắt, nếu có | [CHỜ SỐ LIỆU THỰC TẾ] |
| Người xác nhận và điểm cần làm lại | [CHỜ SỐ LIỆU THỰC TẾ] |

## 6. Cập nhật vào báo cáo

Bổ sung kết quả thực vào Chương 5.7 và Chương 6 của
[bản thảo ĐATN](../reports/Bao_cao_DATN_draft.md). Mỗi kết luận về robot/camera/
phản hồi phải gắn với log, phép đo hoặc phiếu đã thu; không thay các nhãn chờ
bằng số ước đoán. Chỉ đánh dấu nội dung triển khai thực tế hoàn tất khi có bằng
chứng tương ứng.
