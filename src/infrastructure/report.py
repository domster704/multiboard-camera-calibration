import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from domain.models import SIDE, Grid, Group
from infrastructure.dataset import CsvRow, rows

type CornerRow = dict[str, int | float]


def table(
    path: Path, records: Sequence[Mapping[str, object]], fields: list[str] | None = None
) -> None:
    """Сохраняет все столбцы, включая поля редких сбоев."""
    fields = fields or list(dict.fromkeys(column for row in records for column in row))

    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), delimiter=";")
        writer.writeheader()
        writer.writerows(records)


def save_json(path: Path, record: Mapping[str, object]) -> None:
    """Записывает сводку без нечисловых значений."""
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def compare(calibration: Path, audit_dir: Path, manifest: list[CsvRow]) -> None:
    """Сопоставляет две разметки в пределах одного и того же кадра."""
    data: list[CsvRow] = []
    sources: dict[str, dict[str, CsvRow]] = {
        name: {record["id"]: record for record in rows(path / "frames.csv")}
        for name, path in (("csv", calibration / "original"), ("sb", calibration / "redetected"))
    }

    for frame in manifest:
        if frame["set"] != Group.DROPOUT:
            continue

        frame_id = frame["id"]
        row = {
            key: frame[key] for key in ("id", "detected_boards", "note", "height_cm", "distance_cm")
        }

        for name, source in sources.items():
            for key in ("worst_delta_f_max_pct", "omitted_delta_f_max_pct", "worst_holdout_rms_px"):
                row[f"{name}_{key}"] = source[frame_id].get(key, "")
        data.append(row)
    table(
        audit_dir / "comparison.csv",
        sorted(data, key=lambda record: int(record["detected_boards"])),
    )


def corner_rows(frame_id: int, board_number: int, grid: Grid) -> list[CornerRow]:
    """Разворачивает координаты одной доски в единый формат CSV."""
    return [
        dict(
            id=frame_id,
            local_board=board_number,
            row=index // SIDE,
            col=index % SIDE,
            x_px=x,
            y_px=y,
        )
        for index, (x, y) in enumerate(grid)
    ]
