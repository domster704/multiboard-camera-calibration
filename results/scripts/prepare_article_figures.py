import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config import ROOT, load_settings

SETTINGS = load_settings()
DATA = SETTINGS.assets
OUTPUT = Path(__file__).resolve().parent / "assets"
PAPER = ROOT / "multiboard-camera-calibration-article" / "figures"
EXAMPLE = 102
FLOOR = 112
type Image = NDArray[np.uint8]


def rows(path: Path) -> list[dict[str, str]]:
    """Читает таблицу с разделителем в виде точки с запятой."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def draw_boards(photo: Image) -> Image:
    """Отмечает все углы и номера досок, выделяя два разных худших случая."""
    result = photo.copy()
    frame = next(
        row
        for row in rows(SETTINGS.results / "calibration/original/frames.csv")
        if int(row["id"]) == EXAMPLE
    )
    focal_board = int(frame["omitted_delta_f_max_pct"])
    error_board = int(frame["omitted_holdout_rms_px"])

    boards: dict[int, list[tuple[int, int]]] = {}
    for corner in rows(DATA / "corners.csv"):
        if int(corner["id"]) != EXAMPLE:
            continue
        point = round(float(corner["x_px"])), round(float(corner["y_px"]))
        boards.setdefault(int(corner["local_board"]), []).append(point)

    assert len(boards) == 10 and all(len(points) == 49 for points in boards.values())
    for number, points in boards.items():
        color = {focal_board: (30, 55, 215), error_board: (195, 86, 0)}.get(number, (38, 38, 38))
        corners = np.array(points, np.int32)
        center_x = round(corners[:, 0].mean())
        top = int(corners[:, 1].min())
        radius = 72
        label_center = center_x, top - radius - 36

        for point in points:
            cv2.circle(result, point, 10, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(result, point, 7, (0, 245, 255), -1, cv2.LINE_AA)

        cv2.circle(result, label_center, radius + 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(result, label_center, radius, color, -1, cv2.LINE_AA)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (width, height), _ = cv2.getTextSize(str(number), font, 3.1, 8)
        start = center_x - width // 2, label_center[1] + height // 2
        cv2.putText(result, str(number), start, font, 3.1, (255, 255, 255), 8, cv2.LINE_AA)

    return result


def main() -> None:
    """Сохраняет рисунки для печати и обновляет их копии в проекте LaTeX."""
    OUTPUT.mkdir(exist_ok=True, parents=True)
    PAPER.mkdir(exist_ok=True, parents=True)
    manifest = {int(row["id"]): DATA / row["path"] for row in rows(DATA / "S24_manifest.csv")}

    def load(frame_id: int) -> Image:
        content = np.frombuffer(manifest[frame_id].read_bytes(), np.uint8)
        photo = cv2.imdecode(content, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        assert photo.shape == (3000, 4000, 3)
        return photo

    example = load(EXAMPLE)
    pair = np.hstack((load(FLOOR), np.full((3000, 80, 3), 255, np.uint8), example))
    figures = {
        "floor_and_three_planes.jpg": (pair, (2020, 750)),
        "detected_boards_102.jpg": (draw_boards(example), (1800, 1350)),
    }
    for filename, (image, size) in figures.items():
        reduced = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        success, encoded = cv2.imencode(".jpg", reduced, [cv2.IMWRITE_JPEG_QUALITY, 96])
        if not success:
            raise OSError(filename)
        (OUTPUT / filename).write_bytes(encoded.tobytes())
        shutil.copyfile(OUTPUT / filename, PAPER / filename)


if __name__ == "__main__":
    main()
