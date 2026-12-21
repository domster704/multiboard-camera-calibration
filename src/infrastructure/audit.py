from dataclasses import replace
from pathlib import Path

from domain.models import SIDE, Frame, Grid
from infrastructure.dataset import decode_grayscale
from infrastructure.report import CornerRow, corner_rows, table
from infrastructure.vision import redetect

type AuditRow = dict[str, str | int | float | bool]


def audit(frames: list[Frame], output: Path) -> list[Frame]:
    """Сравнивает координаты из CSV с независимым уточнением внутри заданных областей."""
    records: list[AuditRow] = []
    updated: list[Frame] = []
    corners: list[CornerRow] = []

    for frame in frames:
        grids: list[Grid] = []
        gray = decode_grayscale(frame.path.read_bytes())
        if gray is None:
            raise ValueError(f"Ошибка чтения {frame.path}")

        for board_number, original_grid in enumerate(frame.boards, 1):
            delta = redetect(gray, original_grid)
            record: AuditRow = dict(
                id=frame.id, group=frame.group, board=board_number, found=delta is not None
            )

            if delta is not None:
                grid, median_distance, maximum, index = delta
                grids.append(grid)
                record.update(
                    median_px=median_distance,
                    max_px=maximum,
                    max_row=index // SIDE,
                    max_col=index % SIDE,
                )
                corners.extend(corner_rows(frame.id, board_number, grid))

            records.append(record)

        if len(grids) == len(frame.boards):
            updated.append(replace(frame, boards=tuple(grids)))

    table(output / "audit.csv", records)
    if len(updated) != len(frames):
        raise ValueError("Повторная разметка неполна, см. audit.csv")

    table(output / "corners_sb.csv", corners)

    return updated
