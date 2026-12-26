from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import batched, combinations
from math import sqrt
from time import perf_counter

import cv2

from config import load_settings
from domain.models import Frame, Grid, Group
from infrastructure.dataset import load
from infrastructure.report import table
from infrastructure.vision import fit, validate

type Batch = tuple[Frame, tuple[Grid, ...], tuple[tuple[int, ...], ...], int]


def evaluate(batch: Batch) -> list[dict[str, object]]:
    """Перекалибрует подмножества и проверяет каждое на одних и тех же снимках."""
    frame, controls, subsets, threads = batch
    cv2.setNumThreads(threads)
    records: list[dict[str, object]] = []
    for removed in subsets:
        remaining = tuple(
            grid for index, grid in enumerate(frame.boards, 1) if index not in removed
        )
        record: dict[str, object] = dict(
            id=frame.id, removed=" ".join(map(str, removed)), k=len(removed)
        )
        records.append(record)
        start = perf_counter()
        try:
            camera = fit(remaining)
        except ArithmeticError:
            record["status"] = "fit_failed"
            continue
        finally:
            record["fit_ms"] = 1000 * (perf_counter() - start)

        record.update(asdict(camera))
        record["slope"] = camera.radial_min_slope()
        try:
            errors = [validate(camera, grid) for grid in controls]
        except ArithmeticError:
            record["status"] = "control_failed"
            continue

        record["rms"] = sqrt(sum(value**2 for value in errors) / len(errors))
        record["status"] = "ok"
    return records


def main() -> None:
    """Создаёт независимую таблицу фактических исходов для проверки прогноза."""
    settings = load_settings()
    frames = load(settings.assets)
    controls = tuple(
        grid for frame in frames if frame.group == Group.HOLDOUT for grid in frame.boards
    )
    batches: list[Batch] = []
    for frame in frames:
        if frame.group != Group.DROPOUT:
            continue
        count = len(frame.boards)
        subsets = (
            subset for k in range(count - 2) for subset in combinations(range(1, count + 1), k)
        )
        batches.extend((frame, controls, chunk, settings.threads) for chunk in batched(subsets, 48))

    output = settings.results / "robustness"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=min(settings.workers, 61)) as pool:
        for index, batch in enumerate(pool.map(evaluate, batches), 1):
            records.extend(batch)
            if index % 50 == 0:
                print(f"{index}/{len(batches)} | {perf_counter() - started:.1f} с", flush=True)
    table(output / "observations.csv", records)
    print(len(records), perf_counter() - started)


if __name__ == "__main__":
    main()
