from pathlib import Path

import numpy as np

from domain.models import SIDE, Grid
from infrastructure.dataset import read_grids
from infrastructure.report import table
from infrastructure.vision import align_grid

MAX_CENTER_DISTANCE_PX = 10


def nearest_board(reference: Grid, candidates: dict[int, Grid]) -> int | None:
    """Выбирает ближайшую по центру доску из ещё не сопоставленных."""
    if not candidates:
        return None

    center = np.mean(reference, axis=0)

    def center_distance(board_number: int) -> float:
        candidate_center = np.mean(candidates[board_number], axis=0)
        return float(np.linalg.norm(candidate_center - center))

    nearest = min(candidates, key=center_distance)
    if center_distance(nearest) > MAX_CENTER_DISTANCE_PX:
        return None

    return nearest


def compare_corners(original: Path, output_dir: Path) -> None:
    """Сравнивает пары сеток одного кадра с учётом симметрий квадрата."""
    detections: dict[int, dict[int, Grid]] = {}
    for (frame_id, board_number), grid in read_grids(output_dir / "corners.csv").items():
        detections.setdefault(frame_id, {})[board_number] = grid

    records: list[dict[str, int | float | bool]] = []
    for (frame_id, board_number), reference in read_grids(original).items():
        candidates = detections.get(frame_id, {})
        match = nearest_board(reference, candidates)
        record: dict[str, int | float | bool] = dict(
            id=frame_id, local_board=board_number, matched=match is not None
        )
        records.append(record)

        if match is None:
            continue

        candidate = candidates.pop(match)
        _, distances = align_grid(
            np.asarray(reference).reshape(SIDE, SIDE, 2),
            np.asarray(candidate).reshape(SIDE, SIDE, 2),
        )
        record.update(
            detected_number=match,
            median_px=float(np.median(distances)),
            max_px=float(distances.max()),
            rms_px=float(np.sqrt(np.mean(distances**2))),
        )

    table(output_dir / "agreement.csv", records)
