from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from domain.models import SIDE, SIZE, Grid, Group
from infrastructure.dataset import GrayImage, decode_grayscale
from infrastructure.detection import detect
from infrastructure.report import CornerRow, corner_rows, table

type AnnotationInput = tuple[int, Path, int]
type ManifestRow = dict[str, str | int]


def preview(grayscale_image: GrayImage, boards: list[Grid], path: Path) -> None:
    """Рисует все найденные углы и локальные номера на копии кадра."""
    canvas = cv2.cvtColor(grayscale_image, cv2.COLOR_GRAY2BGR)

    for board_number, grid in enumerate(boards, 1):
        pixel_points = np.rint(grid).astype(np.int32)
        cv2.polylines(canvas, [pixel_points[[0, SIDE - 1, -1, -SIDE]]], True, (0, 220, 255), 3)

        for point in pixel_points:
            cv2.circle(canvas, tuple(point), 4, (0, 60, 255), -1)

        x, y = pixel_points.mean(axis=0).astype(int)
        # Тёмная обводка сохраняет читаемость номера на белых клетках.
        for color, thickness in (((0, 0, 0), 10), ((255, 255, 0), 4)):
            cv2.putText(
                canvas,
                str(board_number),
                (x - 20, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.8,
                color,
                thickness,
            )

    path.write_bytes(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())


def process_image(
    content: bytes, frame_id: int, expected: int, output_dir: Path
) -> tuple[list[Grid], str, str]:
    """Находит доски, сохраняет превью и возвращает статус проверки."""
    grayscale_image = decode_grayscale(content)

    if grayscale_image is None:
        return [], "unreadable", ""
    if grayscale_image.shape != SIZE[::-1]:
        return [], "wrong_size", ""

    boards = detect(grayscale_image)
    overlay = f"previews/{frame_id:04d}.jpg"
    preview(grayscale_image, boards, output_dir / overlay)

    status = "ok" if len(boards) == expected else "count_mismatch"
    return boards, status, overlay


def annotate(
    root: Path,
    files: list[AnnotationInput],
    output_dir: Path,
    *,
    series: dict[int, str] | None = None,
) -> list[ManifestRow]:
    """Размечает кадры, сохраняя проблемные наблюдения для проверки.

    Args:
        root: Каталог исходного набора.
        files: Номер кадра, путь к JPEG и ожидаемое количество досок.
        output_dir: Отдельный каталог результатов.
        series: Серии кадров по идентификаторам из манифеста.

    Returns:
        Строки манифеста с диагностикой по каждому снимку.
    """
    if not files:
        raise ValueError("Нет фотографий для разметки")

    previews = output_dir / "previews"
    previews.mkdir(parents=True, exist_ok=True)

    records: list[ManifestRow] = []
    points: list[CornerRow] = []
    cases: list[dict[str, int]] = []
    seen: set[str] = set()

    for frame_id, path, expected in files:
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        boards, status, overlay = process_image(data, frame_id, expected, output_dir)

        if digest in seen:
            status = "duplicate"
        seen.add(digest)

        board_count = len(boards)
        include_dropout = path.parent.name == Group.DROPOUT and board_count >= 4 and status == "ok"

        for board_number, grid in enumerate(boards, 1):
            points.extend(corner_rows(frame_id, board_number, grid))
            if include_dropout:
                cases.append(
                    dict(
                        id=frame_id,
                        omitted_local_board=board_number,
                        remaining_boards=board_count - 1,
                    )
                )

        relative = path.relative_to(root)
        records.append(
            dict(
                id=frame_id,
                series=(series or {}).get(frame_id, relative.parent.name or "incoming"),
                path=relative.as_posix(),
                expected_boards=expected,
                detected_boards=board_count,
                upper_centers=sum(1 for grid in boards if np.mean(grid, axis=0)[1] < SIZE[1] / 2),
                dropout_cases=board_count if include_dropout else 0,
                status=status,
                preview=overlay,
                sha256=digest,
            )
        )

        print(f"{frame_id}: {path.name} — {board_count}/{expected} ({status})", flush=True)

    table(output_dir / "S24_manifest.csv", records)

    table(output_dir / "corners.csv", points, ["id", "local_board", "row", "col", "x_px", "y_px"])

    table(output_dir / "dropout.csv", cases, ["id", "omitted_local_board", "remaining_boards"])
    return records
