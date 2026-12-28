"""Vietnamese presentation only; machine telemetry/error codes stay unchanged."""
from functools import lru_cache

from PIL import ImageFont

DISPLAY_MESSAGES = {
    "IDLE": "Đang chờ", "NAVIGATING": "Đang di chuyển", "RECOVERING": "Đang phục hồi",
    "GOAL_REACHED": "Đã đến đích", "EMERGENCY_STOPPED": "Đã dừng khẩn cấp",
    "FAILED": "Đã dừng do lỗi", "FORWARD": "Tiến", "BACKWARD": "Lùi", "LEFT": "Rẽ trái",
    "RIGHT": "Rẽ phải", "STOP": "Dừng", "virtual_arena": "Robot ảo",
    "shadow": "Chạy thử", "mock": "Mô phỏng", "wifi": "Robot qua Wi-Fi",
    "serial": "Robot qua Serial",
    "marker_missing_timeout": "Mất marker quá lâu; đã dừng an toàn",
    "pose_missing": "Không thấy marker robot; đang chờ nhận diện lại",
    "pose_stale": "Vị trí robot đã quá cũ; cần ảnh camera mới",
    "pose_missing_or_stale": "Chưa có vị trí mới của robot",
    "invalid_pose": "Vị trí robot không hợp lệ",
    "invalid_pose_or_target": "Vị trí robot hoặc ô đích không hợp lệ",
    "pose_outside_free_cell": "Robot nằm ngoài đường đi hợp lệ",
    "camera_timeout": "Mất hình camera quá lâu; đã dừng an toàn",
    "calibration_frame_mismatch": "Kích thước ảnh đã đổi; hãy Reset và hiệu chuẩn lại",
    "frame_or_transport_error": "Lỗi xử lý ảnh hoặc kết nối robot; đã dừng an toàn",
    "control_or_transport_error": "Lỗi điều khiển hoặc kết nối robot; đã dừng an toàn",
    "no_valid_policy_action": "Không tìm được bước đi hợp lệ; hãy kiểm tra bản đồ và policy",
    "command_budget_exceeded": "Đã vượt giới hạn số lệnh; hãy Reset trước lượt mới",
    "goal_reached": "Đã đến đích", "confirming_goal": "Đang xác nhận đã đến đích",
    "settling_after_pulse": "Đang chờ robot ổn định sau lệnh",
    "rotate_toward_target": "Đang quay về hướng đích", "advance_to_target": "Đang tiến đến ô đích",
    "stuck_backup": "Bị kẹt tường; đang tự lùi",
    "target_reached": "Đã đến ô đích", "within_tolerance": "Đã vào vùng đích",
    "paused": "Đã tạm dừng", "emergency_stop": "Đã dừng khẩn cấp",
    "emergency_stopped": "Đã dừng khẩn cấp", "manual_timed_pulse": "Lệnh lái tay",
    "failed": "Đã dừng do lỗi", "not_calibrated": "Chưa hiệu chuẩn bốn góc",
    "no_frame": "Chưa nhận được ảnh camera; hãy bật camera trước",
    "not_found": "Không tìm thấy chức năng được yêu cầu",
    "no_recording": "Chưa có video nào được ghi",
    "Calibrate 4 corner ArUco markers before enabling AUTO": "Hãy hiệu chuẩn bốn góc ArUco trước khi chạy tự động",
    "Calibrate 4 corner markers before reconstructing maze": "Hãy hiệu chuẩn bốn góc trước khi dựng bản đồ",
    "No camera frame received yet": "Chưa nhận được ảnh camera; hãy bật camera và hướng vào Arena",
    "Reset before starting a new run": "Hãy bấm Reset trước khi bắt đầu lượt mới",
    "Reset before changing planner": "Hãy bấm Reset trước khi đổi thuật toán",
    "Reset before changing the trial protocol": "Hãy bấm Reset trước khi đổi điều kiện thực nghiệm",
    "Export/reset the current run before recalibrating": "Hãy dừng và Reset lượt hiện tại trước khi hiệu chuẩn lại; log cũ vẫn được giữ",
    "Export/reset the current run before reconstructing the maze": "Hãy dừng và Reset lượt hiện tại trước khi dựng lại bản đồ",
    "Reconstructed walls blocked start or goal cell": "Bản đồ nhận diện đang chặn ô xuất phát hoặc ô đích; hãy chỉnh camera và thử lại",
    "Reconstructed maze has no start-to-goal path": "Bản đồ nhận diện không có đường từ xuất phát đến đích",
    "Calibration dimensions must match the selected maze": "Kích thước hiệu chuẩn không khớp với mê cung đã chọn",
    "Invalid JPEG frame": "Ảnh camera bị lỗi; hãy bật lại camera",
    "Invalid camera frame or acquisition age": "Ảnh camera hoặc thời gian chụp không hợp lệ",
    "Invalid input frame": "Ảnh camera không hợp lệ",
    "Full frame required for calibration": "Cần ảnh toàn khung mới để hiệu chuẩn; chờ một nhịp rồi thử lại",
    "Full frame required for reconstruction": "Cần ảnh toàn khung mới để dựng bản đồ; hãy Reset và chờ camera cập nhật",
    "Full frame required for ROI context": "Đang yêu cầu ảnh toàn khung để bắt lại robot",
    "ROI dimensions do not match calibration": "Kích thước ROI không khớp ảnh hiệu chuẩn; hãy Reset và hiệu chuẩn lại",
    "ROI is outside the full frame": "Vùng ảnh gửi lên vượt biên toàn khung; hãy tải lại trang camera",
    "Invalid frame metadata": "Thông tin vùng ảnh không hợp lệ; hãy tải lại trang camera",
    "Unsupported run metadata fields": "Thông tin điều kiện thực nghiệm không hợp lệ",
    "Disturbance button is only available in virtual_arena mode": "Chỉ có thể đẩy lệch trong chế độ Robot ảo",
    "Request body must be a JSON object": "Dữ liệu gửi lên không hợp lệ; hãy tải lại trang",
    "auto must be a JSON boolean": "Giá trị chế độ tự động không hợp lệ; hãy tải lại trang",
}


def display_message(code: str) -> str:
    if code.startswith("preview:"):
        return "Xem trước: " + display_message(code.removeprefix("preview:"))
    if code.startswith("Missing corner ArUco markers:"):
        return "Chưa thấy đủ marker góc; thiếu ID " + code.partition(":")[2].strip()
    for prefix, message in (
        ("Unable to open camera source:", "Không mở được nguồn camera; hãy kiểm tra địa chỉ và kết nối"),
        ("Frame size (", "Kích thước ảnh đã đổi; hãy Reset và hiệu chuẩn lại"),
        ("Unsupported planner:", "Thuật toán được chọn không hợp lệ"),
    ):
        if code.startswith(prefix):
            return message
    return DISPLAY_MESSAGES.get(code, "Không thể thực hiện thao tác; hãy kiểm tra camera, kết nối và cấu hình")


@lru_cache(maxsize=4)
def display_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Use a Unicode font so Vietnamese diacritics do not become question marks."""
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)
