from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from math import inf, isclose, sqrt

import cv2

from application.stability import Record, ranking
from config import load_settings
from domain.models import Camera, Grid, Group
from infrastructure.dataset import CsvRow, load
from infrastructure.report import table
from infrastructure.vision import validate
from stability import indexed

type Batch = tuple[tuple[CsvRow, ...], tuple[Grid, ...], int]


def project(batch: Batch) -> list[tuple[float, ...]]:
    """Разделяет общую ошибку контроля по снимкам без повторной калибровки."""
    cases, controls, threads = batch
    cv2.setNumThreads(threads)
    results = []
    for row in cases:
        errors = []
        if row["status"] == "fit_failed":
            results.append((inf,) * len(controls))
            continue
        camera = Camera(**{field: float(row[field]) for field in Camera.__annotations__})
        for board in controls:
            try:
                errors.append(validate(camera, board))
            except ArithmeticError:
                errors.append(inf)
        results.append(tuple(errors))
    return results


def pooled(errors: tuple[float, ...], skip: int = -1) -> float:
    """Объединяет ошибки снимков с одинаковым числом углов."""
    selected = [value for index, value in enumerate(errors) if index != skip]
    return sqrt(sum(value**2 for value in selected) / len(selected))


def main() -> None:
    """Проверяет зависимость выигрыша от отдельного контрольного снимка."""
    settings = load_settings()
    folder = settings.results / "stability"
    controls = [frame for frame in load(settings.assets) if frame.group == Group.HOLDOUT]
    grids = tuple(frame.boards[0] for frame in controls)
    observations = indexed(settings.results / "robustness" / "observations.csv")
    batches = ((batch, grids, settings.threads) for batch in batched(observations.values(), 64))
    with ProcessPoolExecutor(max_workers=min(61, settings.workers)) as pool:
        errors = dict(
            zip(
                observations,
                (item for chunk in pool.map(project, batches) for item in chunk),
                strict=True,
            )
        )
    for key, row in observations.items():
        expected = float(row["rms"]) if row["status"] == "ok" else inf
        if not isclose(pooled(errors[key]), expected, rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError(f"Контроль расходится с исходным расчётом {key}")

    groups: dict[tuple[int, int], list[Record]] = defaultdict(list)
    for (frame_id, removed), row in indexed(folder / "events.csv").items():
        case = errors[frame_id, removed]
        base = errors[frame_id, ""]
        record: Record = dict(row)
        for index, frame in enumerate(controls):
            record[f"without_{frame.id}"] = pooled(case, index) > pooled(base, index) + 0.25
        groups[frame_id, len(removed.split())].append(record)
    report = []
    for frame in controls:
        report.extend(
            ranking(groups, f"without_{frame.id}", ["geometry", "priority"], settings.seed)
        )
    table(folder / "holdout.csv", report)


if __name__ == "__main__":
    main()
