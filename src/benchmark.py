from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import batched, combinations
from math import sqrt
from time import perf_counter

import cv2

from config import Settings, load_settings
from domain.models import Camera, Frame, Grid, Group
from infrastructure.dataset import load
from infrastructure.report import table
from infrastructure.vision import solve, validate

type Batch = tuple[Frame, tuple[Grid, ...], tuple[tuple[int, ...], ...], int, Camera | None]


def evaluate(batch: Batch) -> list[dict[str, object]]:
    """Перекалибрует подмножества и проверяет каждое на одних и тех же снимках."""
    frame, controls, subsets, threads, initial = batch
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
            camera = solve(remaining, initial)[0]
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


def enumerate_cases(
    frames: list[Frame], settings: Settings, initial: Camera | None = None
) -> list[dict[str, object]]:
    """Создаёт независимую таблицу фактических исходов для проверки прогноза."""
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
        batches.extend(
            (frame, controls, chunk, settings.threads, initial) for chunk in batched(subsets, 48)
        )

    records = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=min(settings.workers, 61)) as pool:
        for index, batch in enumerate(pool.map(evaluate, batches), 1):
            records.extend(batch)
            if index % 50 == 0:
                print(f"{index}/{len(batches)} | {perf_counter() - started:.1f} с", flush=True)
    print(len(records), perf_counter() - started)
    return records


def main() -> None:
    """Сохраняет результаты обычного перебора."""
    settings = load_settings()
    output = settings.results / "robustness"
    output.mkdir(parents=True, exist_ok=True)
    table(output / "observations.csv", enumerate_cases(load(settings.assets), settings))


if __name__ == "__main__":
    main()
