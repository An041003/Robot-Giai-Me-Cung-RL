"""Export the requested concise Vietnamese progress report using existing dependencies."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "artifacts/plot-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.textpath import TextToPath

WIDTH, HEIGHT = 595.276, 841.89
MARGIN = 54
CONTENT = WIDTH - 2 * MARGIN
REPORT_DATE = "01/11/2026"

MODULES = [
    ("M00", "Lõi dữ liệu", (
        "Tiến độ: Đã triển khai.",
        "Đã có biểu diễn mê cung, vị trí bắt đầu/đích và bốn hướng di chuyển.",
        "Đã kiểm tra bản đồ không hợp lệ, va tường và điều kiện kết thúc.")),
    ("M01", "Bộ mô phỏng", (
        "Tiến độ: Đã triển khai.",
        "Đã sinh mê cung theo seed, chạy từng bước và phát lại đường đi.",
        "Cần mở rộng thêm các mê cung và kịch bản mô phỏng.")),
    ("M02", "BFS / A*", (
        "Tiến độ: Đã triển khai.",
        "Đã có BFS/A* tìm đường ngắn nhất để làm đối chứng cho Q-learning.",
        "Đã đối chiếu độ dài đường đi và kiểm tra trường hợp không có đường.")),
    ("M03", "Học tăng cường", (
        "Tiến độ: Đã triển khai.",
        "Đã huấn luyện Q-learning, lưu/nạp chính sách và ghi lịch sử học.",
        "Đã đánh giá chính sách theo từng mê cung; cần mở rộng tập thử.")),
    ("M04", "Nhận dạng mê cung", (
        "Tiến độ: Đang thử nghiệm.",
        "Đã thử tái dựng ma trận tường từ ảnh mê cung tổng hợp.",
        "Cần bổ sung ảnh thực, hiệu chỉnh phối cảnh và kiểm tra bản đồ.")),
    ("M05", "Định vị robot", (
        "Tiến độ: Đang thử nghiệm.",
        "Đã có nhận diện tâm và hướng marker ArUco trên ảnh thử nghiệm.",
        "Cần hiệu chuẩn tọa độ và đánh giá trên ảnh/video thực.")),
    ("M06", "Điều khiển", (
        "Tiến độ: Chưa bắt đầu.",
        "Định hướng: Điều khiển dựa trên sai lệch vị trí và hướng.",
        "Chuẩn bị: Đầu vào vị trí, ô đích và các quy tắc dừng robot.")),
    ("M07", "Tích hợp hệ thống", (
        "Tiến độ: Chưa bắt đầu.",
        "Định hướng: Ghép nhận thức, chính sách, điều khiển và truyền lệnh.",
        "Chuẩn bị: Giao diện dữ liệu và kịch bản kiểm tra tích hợp.")),
    ("M08", "Giao diện & đánh giá", (
        "Tiến độ: Chưa bắt đầu.",
        "Định hướng: Giao diện theo dõi, thử nghiệm và đánh giá kết quả.",
        "Chuẩn bị: Chỉ số đo, bố cục màn hình và mẫu báo cáo.")),
    ("M09", "Kết nối robot", (
        "Tiến độ: Chưa bắt đầu.",
        "Định hướng: Kết nối máy tính và robot qua Serial hoặc Wi-Fi.",
        "Chuẩn bị: Thông số robot và giao thức truyền lệnh.")),
]


class Page:
    def __init__(self, number: int, regular: Path, bold: Path):
        self.figure = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
        self.axes = self.figure.add_axes((0, 0, 1, 1))
        self.axes.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        self.axes.axis("off")
        self.regular = regular
        self.bold = bold
        self.measure = TextToPath()
        self.text(WIDTH / 2, 809, str(number), 10, align="center")

    def font(self, size, bold=False):
        return FontProperties(fname=str(self.bold if bold else self.regular), size=size)

    def wrap(self, text, width, size, bold=False):
        lines = []
        for paragraph in text.split("\n"):
            current = ""
            for word in paragraph.split():
                candidate = f"{current} {word}".strip()
                measured = self.measure.get_text_width_height_descent(
                    candidate, self.font(size, bold), ismath=False)[0]
                if measured > width and current:
                    lines.append(current)
                    current = word
                else:
                    current = candidate
            lines.append(current)
        return lines

    def text(self, x, y, text, size=11.5, bold=False, width=None,
             align="left", leading=None):
        lines = self.wrap(text, width, size, bold) if width else text.split("\n")
        leading = leading or size * 1.4
        for index, line in enumerate(lines):
            self.axes.text(x, y + index * leading, line, fontproperties=self.font(size, bold),
                           color="black", va="top", ha=align)
        return y + len(lines) * leading

    def paragraph(self, y, text):
        return self.text(MARGIN, y, text, width=CONTENT, leading=16) + 9

    def module(self, y, row):
        code, name, lines = row
        if len(lines) != 3:
            raise ValueError(f"Module {code} requires exactly three progress lines")
        y = self.text(MARGIN, y, f"{code} - {name}", 11.5, bold=True, leading=14) + 4
        for line in lines:
            if len(self.wrap(line, CONTENT, 11)) != 1:
                raise ValueError(f"Progress line is too long: {code}")
            y = self.text(MARGIN, y, line, 11, leading=14.5)
        return y + 6

    def architecture(self, top):
        width, height, row_gap = 136, 48, 82
        gap = (CONTENT - 3 * width) / 2
        xs = [MARGIN + index * (width + gap) for index in range(3)]
        nodes = {
            "M04": (xs[0], top, "Thị giác mê cung", "Thử nghiệm"),
            "M00": (xs[1], top, "Lõi dữ liệu", "Đã triển khai"),
            "M01": (xs[0], top+row_gap, "Mô phỏng", "Đã triển khai"),
            "M03": (xs[1], top+row_gap, "Q-learning", "Đã triển khai"),
            "M06": (xs[2], top+row_gap, "Điều khiển", "Chưa bắt đầu"),
            "M05": (xs[0], top+row_gap*2, "Định vị ArUco", "Thử nghiệm"),
            "M07": (xs[1], top+row_gap*2, "Tích hợp", "Chưa bắt đầu"),
            "M09": (xs[2], top+row_gap*2, "Kết nối robot", "Chưa bắt đầu"),
            "M02": (xs[0], top+row_gap*3, "BFS / A*", "Đã triển khai"),
            "M08": (xs[1], top+row_gap*3, "Giao diện/đánh giá", "Chưa bắt đầu"),
            "Robot": (xs[2], top+row_gap*3, "Robot vật lý", "Giai đoạn sau"),
        }

        def edge(source, target, source_side="bottom", target_side="top"):
            def anchor(key, side):
                x, y, _, _ = nodes[key]
                return {"top": (x+width/2, y-2), "bottom": (x+width/2, y+height+2),
                        "left": (x-2, y+height/2), "right": (x+width+2, y+height/2)}[side]
            self.axes.add_patch(FancyArrowPatch(anchor(source, source_side), anchor(target, target_side),
                arrowstyle="-|>", mutation_scale=10, linewidth=0.8, color="black"))

        edge("M04", "M00", "right", "left")
        edge("M00", "M01")
        edge("M00", "M03")
        edge("M01", "M03", "right", "left")
        edge("M03", "M07")
        edge("M05", "M07", "right", "left")
        edge("M07", "M06", "right", "left")
        edge("M06", "M09")
        edge("M07", "M08")
        edge("M02", "M08", "right", "left")
        edge("M09", "Robot")
        # Route the shared-map connection around the left side of the diagram.
        source_x = xs[1] + width/2
        outer_x = MARGIN - 12
        target_y = top + row_gap*3 + height/2
        self.axes.plot([source_x, source_x, outer_x, outer_x],
                       [top-2, top-13, top-13, target_y], color="black", linewidth=0.8)
        self.axes.add_patch(FancyArrowPatch((outer_x, target_y), (MARGIN-2, target_y),
            arrowstyle="-|>", mutation_scale=10, linewidth=0.8, color="black"))
        for code, (x, y, name, status) in nodes.items():
            self.axes.add_patch(Rectangle((x, y), width, height, facecolor="white",
                edgecolor="black", linewidth=0.7,
                linestyle="--" if status in ("Chưa bắt đầu", "Giai đoạn sau") else "-"))
            title = f"{code} - {name}" if code != "Robot" else name
            self.text(x+width/2, y+9, title, 9.5, bold=True, align="center")
            self.text(x+width/2, y+29, status, 9.5, align="center")
        return top + row_gap*3 + height


def export(output: Path):
    font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    regular, bold = font_dir / "times.ttf", font_dir / "timesbd.ttf"
    if not regular.exists() or not bold.exists():
        raise FileNotFoundError("Vietnamese-capable Times New Roman fonts were not found")
    latest = json.loads((ROOT / "artifacts/test_reports/latest.json").read_text(encoding="utf-8"))
    aggregates = sorted((ROOT / "artifacts/experiments").glob("batch-*/aggregate.csv"))
    with aggregates[0].open(encoding="utf-8", newline="") as handle:
        sample = next(row for row in csv.DictReader(handle) if row["algorithm"] == "Q-Learning")
    with aggregates[0].with_name("summary.csv").open(encoding="utf-8", newline="") as handle:
        evaluations = [row for row in csv.DictReader(handle) if row["algorithm"] == "Q-Learning"]
    optimal_count = sum(row["path_efficiency"] == "1.0" for row in evaluations)
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["pdf.compression"] = 9
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(".tmp.pdf")
    with PdfPages(temporary_output, metadata={"Title": "Báo cáo tiến độ dự án robot giải mê cung",
                                   "Subject": "Tóm tắt kiến trúc và tiến độ 10 module",
                                   "Author": "", "Keywords": "Mô phỏng, Q-learning, tiến độ"}) as pdf:
        page = Page(1, regular, bold)
        page.text(WIDTH / 2, 49, "BÁO CÁO TIẾN ĐỘ ĐỒ ÁN", 16, bold=True, align="center")
        y = page.text(MARGIN, 85,
            "Đề tài: Hệ thống điều hướng robot giải mê cung sử dụng học tăng cường "
            "và phản hồi thị giác", 12, width=CONTENT, leading=17) + 10
        y = page.paragraph(y, f"Ngày báo cáo: {REPORT_DATE}.")
        y = page.text(MARGIN, y + 4, "1. Tình hình chung", 12.5, bold=True) + 24
        y = page.paragraph(y,
            "Dự án đã xây dựng được phần cốt lõi cho mô phỏng và học tăng cường. "
            "Hiện ưu tiên hoàn thiện, thử nghiệm trên máy tính; robot thật sẽ được "
            "bổ sung ở giai đoạn cuối.")
        y = page.text(MARGIN, y + 5, "2. Sơ bộ kiến trúc", 12.5, bold=True) + 24
        y = page.paragraph(y,
            "Hệ thống chia thành 10 module. Bản đồ mê cung được đưa vào bộ mô phỏng "
            "và thuật toán Q-learning để lựa chọn hướng đi. Theo thiết kế, bộ điều khiển "
            "sẽ chuyển quyết định thành lệnh cho robot. BFS/A* cung cấp đường đi đối chứng.")
        y = page.paragraph(y,
            "Giao diện dự kiến hỗ trợ theo dõi quá trình học, xem kết quả và chạy thử. "
            "Các module thị giác, điều khiển, tích hợp và kết nối robot được tách riêng "
            "để phát triển và ghép nối ở các giai đoạn tiếp theo.")
        y = page.architecture(y + 22)
        if y > 785:
            raise ValueError("Page 1 content exceeds its safe area")
        pdf.savefig(page.figure)
        plt.close(page.figure)

        page = Page(2, regular, bold)
        y = page.text(MARGIN, 49, "3. Tiến độ các module", 12.5, bold=True) + 26
        for row in MODULES:
            y = page.module(y, row)
        if y > 785:
            raise ValueError("Page 2 content exceeds its safe area")
        pdf.savefig(page.figure)
        plt.close(page.figure)

        page = Page(3, regular, bold)
        y = page.text(MARGIN, 49, "4. Kết quả đạt được", 12.5, bold=True) + 26
        y = page.paragraph(y,
            "Về mô phỏng: Đã xây dựng môi trường mê cung dạng lưới, hỗ trợ sinh "
            "mê cung theo seed, chạy từng bước và phát lại đường đi. Các tình huống "
            "di chuyển hợp lệ, va tường, tới đích và hết giới hạn bước đã được kiểm tra.")
        y = page.paragraph(y,
            "Về thuật toán: Đã triển khai BFS/A* làm đường đi tham chiếu và "
            "Q-learning để học cách chọn hướng đi. Quá trình đánh giá chính sách "
            "được tách khỏi giai đoạn khám phá trong huấn luyện.")
        y = page.paragraph(y,
            "Về lưu trữ quá trình học: Đã lưu/nạp được chính sách gắn với từng bản đồ, "
            "đồng thời ghi nhận phần thưởng, số bước, va tường và kết quả của từng "
            "episode. Chính sách đã lưu có thể nạp lại để đánh giá mà không cần học lại.")
        y = page.paragraph(y,
            f"Về kết quả thử nghiệm: Trên bộ mẫu gồm 3 mê cung và 3 seed huấn luyện, "
            f"Q-learning tới đích {sample['successes']}/{sample['runs']} lượt. Có "
            f"{optimal_count}/{sample['runs']} lượt có độ dài đường đi bằng đường ngắn nhất "
            "tham chiếu. Mỗi mê cung sử dụng một chính sách được huấn luyện riêng.")
        y = page.paragraph(y,
            "Về thị giác: Đã có thử nghiệm tái dựng ma trận tường từ ảnh tổng hợp "
            "và nhận diện marker ArUco. Kết quả này tạo cơ sở để tiếp tục bổ sung "
            "hiệu chuẩn và dữ liệu ảnh/video thực.")
        y = page.paragraph(y,
            f"Về kiểm thử: Bản ghi ngày 31/10/2026 ghi nhận {latest['tests_passed']} trường hợp "
            "kiểm thử đạt. Các kiểm tra bao gồm tính hợp lệ của dữ liệu, hoạt động "
            "mô phỏng, khả năng học và tính lặp lại theo seed.")
        y = page.text(MARGIN, y + 5, "5. Chuẩn bị triển khai các module M06–M09",
                      12.5, bold=True) + 24
        for text in (
            "M06: Xác định đầu vào vị trí, hướng và ô đích; chuẩn bị quy tắc điều khiển "
            "và các trường hợp cần dừng robot.",
            "M07: Thống nhất giao diện giữa các module; chuẩn bị kịch bản tích hợp "
            "từ bản đồ, chính sách đến điều khiển và truyền lệnh.",
            "M08: Xác định chỉ số đánh giá, bố cục giao diện và cách lưu kết quả; "
            "chuẩn bị các tình huống thử nghiệm.",
            "M09: Chuẩn bị thông tin robot, lựa chọn kết nối Serial/Wi-Fi và thống nhất "
            "giao thức truyền lệnh khi có thiết bị."):
            y = page.paragraph(y, text)
        if y > 785:
            raise ValueError("Page 3 content exceeds its safe area")
        pdf.savefig(page.figure)
        plt.close(page.figure)
    temporary_output.replace(output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/Bao_cao_tien_do_du_an_01-11-2026.pdf")
    export(parser.parse_args().output)
