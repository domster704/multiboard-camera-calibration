from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import cv2

from application.swap import select_swaps
from config import load_settings
from domain.influence import Subset, sample_subsets
from domain.models import Camera, Frame, Group
from infrastructure.dataset import load, rows
from infrastructure.report import table
from infrastructure.vision import fit, solve


def check_case(task: tuple[Frame, Subset, Camera, int]) -> list[dict[str, object]]:
    """Повторяет одну и ту же калибровку при двух начальных приближениях."""
    frame, removed, reference, threads = task
    cv2.setNumThreads(threads)
    grids = tuple(grid for index, grid in enumerate(frame.boards, 1) if index not in removed)
    records = []
    for mode, initial in (("auto", None), ("fixed_start", reference)):
        record = dict(id=frame.id, removed=" ".join(map(str, removed)), start=mode)
        try:
            camera = solve(grids, initial, iterations=200)[0]
            record.update(asdict(camera))
            record["status"] = "ok"
        except ArithmeticError:
            record["status"] = "failed"
        records.append(record)
    return records


def main() -> None:
    """Берёт по три сочетания на кадр и число потерь, не отбирая их по результату."""
    settings = load_settings()
    cv2.setNumThreads(settings.threads)
    frames = load(settings.assets)
    reference = fit(
        tuple(grid for frame in frames if frame.group == Group.REFERENCE for grid in frame.boards)
    )
    tasks = []
    for frame in frames:
        count = len(frame.boards)
        if frame.group != Group.DROPOUT or count < 5:
            continue
        tasks.append((frame, (), reference, settings.threads))
        for lost in range(2, count - 2):
            subsets = sample_subsets(count, lost, 3, settings.seed + 1000 * frame.id + lost)
            tasks.extend((frame, subset, reference, settings.threads) for subset in subsets)
    output = settings.results / "stability"
    sources = {frame.id: frame for frame in frames}
    swaps = select_swaps(sources, rows(output / "transfer.csv"), settings.angle_deg)
    table(output / "swaps.csv", swaps)
    known = {(frame.id, subset) for frame, subset, _, _ in tasks}
    for pair in swaps:
        for field in ("removed", "replacement", "control"):
            if not pair[field]:
                continue
            subset = tuple(map(int, pair[field].split()))
            key = (pair["id"], subset)
            if key not in known:
                tasks.append((sources[pair["id"]], subset, reference, settings.threads))
                known.add(key)
    with ProcessPoolExecutor(max_workers=min(61, settings.workers)) as pool:
        records = [item for pair in pool.map(check_case, tasks, chunksize=4) for item in pair]

    table(output / "iterations200.csv", records)


if __name__ == "__main__":
    main()
