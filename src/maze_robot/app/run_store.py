"""Read-only discovery of experiment artifacts for the project UI."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

from maze_robot.app.experiments import Evaluation, score_route
from maze_robot.core.maze import MazeMap
from maze_robot.rl.checkpoint import ENVIRONMENT_VERSION, maze_id
from maze_robot.rl.qlearning import TrainingConfig

DOWNLOAD_FILES = {"report.json", "evaluation.csv", "training.csv", "policy.json"}


@dataclass(frozen=True)
class SavedRun:
    directory: Path
    run_id: str
    timestamp: datetime
    maze: MazeMap
    config: TrainingConfig
    evaluations: tuple[Evaluation, ...]
    routes: dict[str, list[tuple[int, int]]]

    @property
    def q_learning(self) -> Evaluation:
        return next(row for row in self.evaluations if row.algorithm == "Q-Learning")


def read_run(directory: Path) -> SavedRun:
    """Validate stored routes/metrics before showing them as measured results."""
    try:
        data = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        if (data["schema_version"] != 1 or data["mode"] != "simulation"
                or data["environment_version"] != ENVIRONMENT_VERSION):
            raise ValueError("Report schema/environment không tương thích")
        timestamp = datetime.fromisoformat(data["timestamp"])
        if timestamp.tzinfo is None:
            raise ValueError("Timestamp thiếu múi giờ")
        raw = data["maze"]
        if not all(isinstance(row, list) and all(type(v) is bool for v in row)
                   for row in raw["walls"]):
            raise ValueError("Ma trận tường không hợp lệ")
        for cell in (raw["start"], raw["goal"]):
            if len(cell) != 2 or any(type(v) is not int for v in cell):
                raise ValueError("Start/goal không hợp lệ")
        maze = MazeMap(tuple(tuple(row) for row in raw["walls"]),
                       tuple(raw["start"]), tuple(raw["goal"]))
        if data["map_id"] != maze_id(maze) or data["run_id"] != directory.name:
            raise ValueError("Map ID/run ID không khớp báo cáo")
        config = TrainingConfig(**data["config"])
        routes = {}
        rows = []
        metric_fields = {field.name for field in fields(Evaluation)}
        for raw_row in data["evaluations"]:
            row = Evaluation(**{key: value for key, value in raw_row.items()
                                if key in metric_fields})
            if row.algorithm not in ("BFS", "A*", "Q-Learning") or row.algorithm in routes:
                raise ValueError("Thuật toán thiếu hợp lệ hoặc trùng")
            if row.map_id != maze_id(maze) or row.seed != config.seed or row.max_steps != config.max_steps:
                raise ValueError("Cấu hình đánh giá không khớp")
            if type(row.success) is not bool:
                raise ValueError("Trạng thái thành công không hợp lệ")
            path = data["routes"][row.algorithm]
            if any(len(cell) != 2 or any(type(v) is not int for v in cell) for cell in path):
                raise ValueError("Route không hợp lệ")
            route = [tuple(cell) for cell in path]
            expected = asdict(score_route(maze, route, algorithm=row.algorithm, config=config))
            for key, value in asdict(row).items():
                if key in ("evaluation_seconds", "training_seconds"):
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("Thời gian đo không hợp lệ")
                elif value != expected[key]:
                    raise ValueError(f"Metric {key} không khớp route đã lưu")
            rows.append(row)
            routes[row.algorithm] = route
        if set(routes) != {"BFS", "A*", "Q-Learning"}:
            raise ValueError("Thiếu kết quả BFS/A*/Q-Learning")
        return SavedRun(directory, data["run_id"], timestamp, maze, config, tuple(rows), routes)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Báo cáo không đủ dữ liệu hoặc sai định dạng") from exc


def discover_runs(root: Path) -> tuple[list[SavedRun], list[str]]:
    """Load standalone and batch runs; isolate corrupt/partial reports."""
    root = root.resolve()
    if not root.exists():
        return [], []
    runs = []
    issues = []
    for path in root.rglob("report.json"):
        try:
            if not path.resolve().is_relative_to(root):
                raise ValueError("Report nằm ngoài thư mục kết quả")
            runs.append(read_run(path.parent))
        except (OSError, ValueError) as exc:
            issues.append(f"{path.relative_to(root)}: {exc}")
    runs.sort(key=lambda run: (run.timestamp, run.run_id), reverse=True)
    return runs, issues


def read_download(run: SavedRun, name: str) -> bytes:
    if name not in DOWNLOAD_FILES:
        raise ValueError("Tệp tải xuống không được hỗ trợ")
    path = run.directory / name
    if not path.resolve().is_relative_to(run.directory.resolve()):
        raise ValueError("Tệp nằm ngoài thư mục lần chạy")
    return path.read_bytes()


def parse_seeds(text: str) -> list[int]:
    try:
        seeds = [int(value.strip()) for value in text.split(",")]
    except ValueError as exc:
        raise ValueError("Seed phải là số nguyên, phân cách bằng dấu phẩy") from exc
    if not 1 <= len(seeds) <= 10 or len(set(seeds)) != len(seeds):
        raise ValueError("Nhập 1–10 seed khác nhau cho mỗi lần thử")
    return seeds
