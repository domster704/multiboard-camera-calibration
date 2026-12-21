import sys
from itertools import combinations
from pathlib import Path
from statistics import median

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config import load_settings
from domain.models import Frame
from infrastructure.dataset import load, rows
from infrastructure.report import table
from infrastructure.vision import fit

type Case = dict[str, int | float | str]


def compare(frame: Frame, series: str) -> list[Case]:
    """Сравнивает все одиночные и парные исключения с полной конфигурацией."""
    baseline = fit(frame.boards)
    board_ids = range(1, len(frame.boards) + 1)
    records: list[Case] = []

    for count in (1, 2):
        for omitted in combinations(board_ids, count):
            boards = tuple(
                grid for number, grid in enumerate(frame.boards, 1) if number not in omitted
            )
            record: Case = dict(
                id=frame.id,
                series=series,
                removed=count,
                first=omitted[0],
                second=omitted[1] if count == 2 else "",
            )
            try:
                camera = fit(boards)
                record["shift_pct"] = camera.change(baseline)["f_max_pct"]
                record["radial_min_slope"] = camera.radial_min_slope()
            except ArithmeticError as error:
                record["error"] = str(error)
            records.append(record)

    return records


def summarize_series(frames: list[Case]) -> list[Case]:
    """Агрегирует парные наблюдения, давая каждому снимку одинаковый вес."""
    summaries: list[Case] = []
    labels = sorted({str(frame["series"]) for frame in frames})
    for label in ["all", *labels]:
        group = [frame for frame in frames if label == "all" or frame["series"] == label]
        complete = [frame for frame in group if not frame["failures_1"] and not frame["failures_2"]]
        summary: Case = dict(series=label, frames=len(group), complete=len(complete))
        if complete:
            single = [float(frame["median_1_pct"]) for frame in complete]
            pairs = [float(frame["median_2_pct"]) for frame in complete]
            summary.update(
                single_pct=median(single),
                pair_pct=median(pairs),
                increased=sum(pair > one for one, pair in zip(single, pairs, strict=True)),
            )
        summaries.append(summary)
    return summaries


def main() -> None:
    """Считает медианы только для кадров с полным набором оценок."""
    settings = load_settings()
    cv2.setNumThreads(settings.threads)
    output = settings.results / "experiments" / "pair_dropout"
    output.mkdir(exist_ok=True, parents=True)
    series = {
        int(row["id"]): row["series"]
        for row in rows(settings.assets / "S24_manifest.csv")
        if row["series"].startswith(("F1_", "F2_", "F3_", "F4_", "F5_"))
    }
    cases: list[Case] = []
    summaries: list[Case] = []
    for frame in load(settings.assets):
        if frame.id not in series:
            continue
        if len(frame.boards) != 10:
            raise ValueError(f"В кадре {frame.id} ожидалось десять досок")
        records = compare(frame, series[frame.id])
        cases.extend(records)
        summary: Case = dict(id=frame.id, series=series[frame.id])
        for count in (1, 2):
            subset = [row for row in records if row["removed"] == count]
            shifts = [float(row["shift_pct"]) for row in subset if "shift_pct" in row]
            summary[f"failures_{count}"] = len(subset) - len(shifts)
            if len(shifts) == len(subset):
                summary[f"median_{count}_pct"] = median(shifts)
                summary[f"max_{count}_pct"] = max(shifts)
        summaries.append(summary)
        print(frame.id, flush=True)

    table(output / "cases.csv", cases)
    table(output / "frames.csv", summaries)
    table(output / "series.csv", summarize_series(summaries))


if __name__ == "__main__":
    main()
