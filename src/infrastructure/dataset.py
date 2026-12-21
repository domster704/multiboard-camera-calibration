import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from domain.models import SIDE, SIZE, Frame, Grid, Group, PixelPoint

type GrayImage = NDArray[np.uint8]
type CsvRow = dict[str, str]
type GridPosition = tuple[int, int]
type BoardKey = tuple[int, int]
type DropoutPlan = dict[int, list[tuple[int, int]]]


def rows(path: Path) -> list[CsvRow]:
    """Читает таблицу набора с учётом BOM."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def decode_grayscale(content: bytes) -> GrayImage | None:
    """Сохраняет систему координат исходного JPEG независимо от EXIF."""
    if not content:
        return None

    flags = cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION
    return cv2.imdecode(np.frombuffer(content, np.uint8), flags)


def read_grids(path: Path) -> dict[BoardKey, Grid]:
    """Группирует углы по кадру и доске, проверяя каждую позицию сетки."""
    points: defaultdict[BoardKey, dict[GridPosition, PixelPoint]] = defaultdict(dict)
    width, height = SIZE

    for record in rows(path):
        board_key: BoardKey = int(record["id"]), int(record["local_board"])
        row, column = int(record["row"]), int(record["col"])
        x, y = float(record["x_px"]), float(record["y_px"])

        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"Угол за границей снимка {board_key}: {x}, {y}")

        if not (0 <= row < SIDE and 0 <= column < SIDE) or (row, column) in points[board_key]:
            raise ValueError(f"Некорректный индекс угла {board_key}: {row}, {column}")

        points[board_key][row, column] = x, y

    grids: dict[BoardKey, Grid] = {}
    for board_key, corners in points.items():
        if len(corners) != SIDE**2:
            raise ValueError(f"Неполная сетка {board_key}")

        grids[board_key] = tuple(corners[position] for position in sorted(corners))

    return grids


def read_plan(path: Path) -> DropoutPlan:
    """Собирает сценарии исключения каждой доски по кадрам."""
    plan: DropoutPlan = defaultdict(list)

    for record in rows(path):
        frame_id = int(record["id"])
        omitted = int(record["omitted_local_board"])
        remaining = int(record["remaining_boards"])
        plan[frame_id].append((omitted, remaining))

    return plan


def validate_boards(frame: Frame, expected_upper: int) -> None:
    """Проверяет число досок, порядок слева направо и высоту центров."""
    count = len(frame.boards)
    match frame.group:
        case Group.REFERENCE | Group.HOLDOUT:
            valid = count == 1
        case Group.DROPOUT:
            valid = count >= 4
        case Group.SPARSE:
            valid = count in (2, 3)
        case Group.OCCLUSION:
            valid = True

    if not valid:
        raise ValueError(f"Недопустимое число мишеней в кадре {frame.id}")

    centers = [np.mean(grid, axis=0) for grid in frame.boards]
    horizontal = [center[0] for center in centers]
    upper = sum(center[1] < SIZE[1] / 2 for center in centers)

    if horizontal != sorted(horizontal) or upper != expected_upper:
        raise ValueError(f"Центры не совпадают с манифестом {frame.id}")


def build_frame(
    root: Path, record: CsvRow, grids: dict[BoardKey, Grid], plan: DropoutPlan
) -> Frame:
    """Потребляет записи одного кадра, чтобы обнаружить остатки после загрузки."""
    frame_id = int(record["id"])
    group = Group(record["set"])
    image_path = root / record["path"]
    content = image_path.read_bytes()

    if sha256(content).hexdigest() != record["sha256"]:
        raise ValueError(f"Несовпадение SHA-256 у кадра {frame_id}")

    image = decode_grayscale(content)
    if image is None or image.shape != SIZE[::-1]:
        raise ValueError(f"Ошибка чтения или размера {image_path}")

    board_count = int(record["detected_boards"])
    board_numbers = range(1, board_count + 1)
    omitted = tuple(board_numbers) if group == Group.DROPOUT else ()
    expected = [(number, board_count - 1) for number in omitted]

    if sorted(plan.pop(frame_id, [])) != expected or len(omitted) != int(record["dropout_cases"]):
        raise ValueError(f"Неверный план для кадра {frame_id}")

    try:
        boards: tuple[Grid, ...] = tuple(grids.pop((frame_id, number)) for number in board_numbers)
    except KeyError as error:
        raise ValueError(f"Нет координат доски {error}") from error

    frame = Frame(frame_id, group, image_path, boards, omitted)
    validate_boards(frame, int(record["upper_centers"]))
    return frame


def load(root: Path, *, tables: Path | None = None) -> list[Frame]:
    """Проверяет набор перед расчётом.

    Args:
        root: Каталог датасета с группами A–E.
        tables: Временные таблицы для проверки до замены основных CSV.

    Returns:
        Кадры в порядке манифеста.
    """
    tables = tables or root
    manifest = rows(tables / "S24_manifest.csv")
    grids = read_grids(tables / "corners.csv")
    plan = read_plan(tables / "dropout.csv")

    identifiers = {int(record["id"]) for record in manifest}
    hashes = {record["sha256"] for record in manifest}
    if len(identifiers) != len(manifest) or len(hashes) != len(manifest):
        raise ValueError("Повтор идентификатора или изображения в манифесте")

    frames = [build_frame(root, record, grids, plan) for record in manifest]
    if grids or plan or {frame.group for frame in frames} != set(Group):
        raise ValueError("Лишние записи или пропущенные серии")

    return frames
