import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config import load_settings

OUTPUT = Path(__file__).resolve().parent / "assets"
type Row = dict[str, str]


def read_rows(path: Path) -> list[Row]:
    """Читает данные без замены пропущенных измерений нулями."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def summarize(run: Path, series: dict[int, str]) -> list[dict[str, str | int | float]]:
    """Сравнивает исключения внутри кадра, затем объединяет кадры одной серии."""
    groups: defaultdict[str, list[Row]] = defaultdict(list)
    for frame in read_rows(run / "frames.csv"):
        if frame["group"] != "C_dropout":
            continue
        label = series[int(frame["id"])]
        groups["all"].append(frame)
        if label.startswith("F"):
            if not label.startswith("F6"):
                assert int(frame["boards"]) == 10
            groups[label].append(frame)

    rows: list[dict[str, str | int | float]] = []
    for label, frames in groups.items():
        complete = [frame for frame in frames if frame["worst_increase_px"]]
        different = sum(
            frame["omitted_delta_f_max_pct"] != frame["omitted_holdout_rms_px"]
            for frame in complete
        )
        shifts = [float(frame["worst_delta_f_max_pct"]) for frame in frames]
        rows.append(
            {
                "run": run.name,
                "series": label,
                "frames": len(frames),
                "complete": len(complete),
                "different_boards": different,
                "median_full_rms_px": median(
                    float(frame["full_holdout_rms_px"]) for frame in frames
                ),
                "typical_shift_pct": median(
                    float(frame["median_delta_f_max_pct"]) for frame in frames
                ),
                "min_worst_pct": min(shifts),
                "median_worst_pct": median(shifts),
                "max_worst_pct": max(shifts),
                "median_increase_px": median(
                    float(frame["worst_increase_px"]) for frame in complete
                ),
            }
        )
    return rows


def main() -> None:
    """Формирует сводку по двум вариантам координат для таблиц статьи."""
    settings = load_settings()
    manifest = settings.assets / "S24_manifest.csv"
    series = {int(row["id"]): row["series"] for row in read_rows(manifest)}
    results = settings.results / "calibration"
    rows = summarize(results / "original", series) + summarize(results / "redetected", series)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (OUTPUT / "board_exclusions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
