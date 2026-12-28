"""Print a dimensioned 9x9 arena and an A4 robot marker; never connects to hardware."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from maze_robot.core.maze import MazeMap
from maze_robot.vision.calibration import (
    calibrate_from_corner_markers,
    detect_all_aruco,
    pixel_point_to_world,
    reconstruct_walls_from_calibrated_frame,
)


def _px(meters: float, dpi: int) -> int:
    return round(meters * dpi / 0.0254)


def _marker(image: Image.Image, marker_id: int, center: tuple[int, int], size: int) -> None:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    bits = cv2.aruco.generateImageMarker(dictionary, marker_id, 6)
    marker = Image.fromarray(bits).resize((size, size), Image.Resampling.NEAREST).convert('RGB')
    image.paste(marker, (center[0] - size // 2, center[1] - size // 2))


def build_arena(maze: MazeMap, *, mat_size_m: float = 2.6, dpi: int = 100) -> Image.Image:
    if (maze.rows, maze.cols) != (9, 9):
        raise ValueError('Expected a 9x9 maze')
    if type(dpi) is not int or not 100 <= dpi <= 150:
        raise ValueError('Print resolution must be 100-150 DPI')
    # 2.45 m between centers + 0.09 m black + two 0.015 m quiet borders.
    if not math.isfinite(mat_size_m) or mat_size_m < 2.57:
        raise ValueError('Mat must be >= 2.57 m to preserve 9 cm markers and white borders')
    side = _px(mat_size_m, dpi)
    image = Image.new('RGB', (side, side), '#FFFFFF')
    draw = ImageDraw.Draw(image)
    grid_margin = (mat_size_m - 2.25) / 2
    def at(m: float) -> int:
        return _px(m, dpi)
    for i in range(10):
        pos = at(grid_margin + i * .25)
        draw.line((pos, at(grid_margin), pos, at(grid_margin + 2.25)),
                  fill='#CCCCCC', width=max(1, at(.0005)))
        draw.line((at(grid_margin), pos, at(grid_margin + 2.25), pos),
                  fill='#CCCCCC', width=max(1, at(.0005)))
    for mid, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        center = (at(grid_margin - .10 + x * 2.45), at(grid_margin - .10 + y * 2.45))
        _marker(image, mid, center, at(.09))
    font = ImageFont.load_default(size=max(12, at(.012)))
    for label, (r, c) in [('S', maze.start), ('G', maze.goal)]:
        draw.text((at(grid_margin + c * .25 + .012), at(grid_margin + r * .25 + .012)),
                  label, fill='#888888', font=font)
    return image


def build_robot_sheet(*, dpi: int = 150) -> Image.Image:
    image = Image.new('RGB', (_px(.210, dpi), _px(.297, dpi)), 'white')
    draw = ImageDraw.Draw(image)
    center = (_px(.105, dpi), _px(.140, dpi))
    _marker(image, 7, center, _px(.08, dpi))
    font = ImageFont.load_default(size=_px(.005, dpi))
    draw.text((_px(.038, dpi), _px(.055, dpi)), 'ROBOT TOP - ID=7', fill='black', font=font)
    # The 11x11 cm cut line leaves a 1.5 cm white border around the 8 cm black square.
    draw.rectangle((_px(.05, dpi), _px(.085, dpi), _px(.16, dpi), _px(.195, dpi)),
                   outline='#BBBBBB', width=1)
    draw.line((_px(.07, dpi), _px(.22, dpi), _px(.15, dpi), _px(.22, dpi)),
              fill='black', width=_px(.0006, dpi))
    draw.polygon([(_px(.15, dpi), _px(.22, dpi)), (_px(.14, dpi), _px(.216, dpi)),
                  (_px(.14, dpi), _px(.224, dpi))], fill='black')
    draw.text((_px(.061, dpi), _px(.23, dpi)), 'MUI XE (+X)', fill='black', font=font)
    draw.text((_px(.025, dpi), _px(.265, dpi)), 'PRINT 100% / ACTUAL SIZE - BLACK: 80 mm',
              fill='black', font=ImageFont.load_default(size=_px(.0035, dpi)))
    return image


def verify_arena(image_path: Path, *, mat_size_m: float) -> dict:
    image = cv2.imread(str(image_path))
    cfg = calibrate_from_corner_markers(image, rows=9, cols=9, cell_size_m=.25,
                                        board_margin_m=.10)
    margin = (mat_size_m - 2.25) / 2
    # Check all grid intersections against independent design coordinates.
    errors = []
    for r in range(10):
        for c in range(10):
            u = (margin + c * .25) / mat_size_m * image.shape[1]
            v = (margin + r * .25) / mat_size_m * image.shape[0]
            x, y = pixel_point_to_world(u, v, cfg)
            errors.append(math.hypot(x - c * .25, y - (2.25 - r * .25)))
    walls = reconstruct_walls_from_calibrated_frame(image, cfg)
    result = {'kind': 'synthetic print geometry, not physical camera accuracy',
              'detected_ids': sorted(detect_all_aruco(image)),
              'max_grid_error_m': max(errors), 'blank_wall_count': sum(map(sum, walls)),
              'mat_size_m': mat_size_m, 'cell_size_m': .25, 'board_margin_m': .10}
    if result['detected_ids'] != [0, 1, 2, 3] or max(errors) >= .001 or any(map(any, walls)):
        raise ValueError(f'Print validation failed: {result}')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maze', default='configs/mazes/physical_9x9.txt')
    parser.add_argument('--output', type=Path, default=Path('artifacts/print_9x9'))
    parser.add_argument('--mat-size', type=float, default=2.6)
    parser.add_argument('--dpi', type=int, default=100)
    args = parser.parse_args()
    maze = MazeMap.from_ascii(Path(args.maze).read_text(encoding='utf-8'))
    arena = build_arena(maze, mat_size_m=args.mat_size, dpi=args.dpi)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'arena_9x9.png'
    arena.save(path, dpi=(args.dpi, args.dpi))
    arena.resize((1200, 1200)).save(args.output / 'arena_preview.png')
    sheet = build_robot_sheet()
    sheet.save(args.output / 'robot_top_id7_a4.png', dpi=(150, 150))
    sheet.save(args.output / 'robot_top_id7_a4.pdf', resolution=150, quality=100, subsampling=0)
    result = verify_arena(path, mat_size_m=args.mat_size)
    result.update(dpi=args.dpi, image_pixels=arena.size, robot_black_size_m=.08,
                  robot_quiet_border_m=.015, print_scaling='100 percent / actual size')
    (args.output / 'print_validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
