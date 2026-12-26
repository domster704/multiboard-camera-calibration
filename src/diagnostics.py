from collections import defaultdict
from statistics import mean

import cv2
import numpy as np

from application.risk import Row, auc
from config import load_settings
from infrastructure.dataset import CsvRow, read_grids, rows
from infrastructure.report import table


def main() -> None:
    """Сравнивает ранжирование по геометрии, покрытию и сдвигу фокуса."""
    settings = load_settings()
    output = settings.results / "robustness"
    grids = read_grids(settings.assets / "corners.csv")
    hulls = {key: cv2.convexHull(np.array(grid, np.float32)) for key, grid in grids.items()}
    groups: dict[tuple[int, int], list[CsvRow]] = defaultdict(list)
    for row in rows(output / "comparisons.csv"):
        lost = len(row["removed"].split())
        if lost >= 2:
            groups[int(row["id"]), lost].append(row)
    totals: dict[tuple[str, bool, str], dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for (frame_id, _), group in groups.items():
        boards = {
            number: hull for (identifier, number), hull in hulls.items() if identifier == frame_id
        }
        coverage = []
        for row in group:
            removed = set(map(int, row["removed"].split()))
            retained = np.concatenate(
                [points for number, points in boards.items() if number not in removed]
            )
            coverage.append(-cv2.contourArea(cv2.convexHull(retained)))

        scores = {
            method: np.array([float(row[method]) for row in group])
            for method in ("geometry", "hybrid", "additive", "joint")
        }
        scores["coverage"] = np.asarray(coverage)
        events = {
            "focus": np.array([float(row["actual"]) > settings.shift_pct for row in group]),
            "control": np.array([row["control"] == "True" for row in group]),
        }
        valid = np.array([row["failed"] == "False" and row["warning"] == "False" for row in group])
        for clean in (False, True):
            mask = valid if clean else np.ones(len(group), dtype=bool)
            for target, event in events.items():
                for method, score in scores.items():
                    value = auc(score[mask], event[mask])
                    if value is not None:
                        totals[target, clean, method][frame_id].append(value)
    records: list[Row] = []
    for (target, clean, method), values in totals.items():
        baseline = "hybrid" if target == "control" else "geometry"
        reference = totals[target, clean, baseline]
        delta = np.array([mean(points) - mean(reference[key]) for key, points in values.items()])
        draws = (
            np.random.default_rng(settings.seed).choice(delta, size=(5000, len(delta))).mean(axis=1)
        )
        low, high = np.quantile(draws, [0.025, 0.975])
        records.append(
            dict(
                target=target,
                clean=clean,
                method=method,
                frames=len(values),
                groups=sum(map(len, values.values())),
                auc=mean(map(mean, values.values())),
                baseline=baseline,
                delta=float(delta.mean()),
                low=low,
                high=high,
            )
        )
    table(output / "diagnostics.csv", records)


if __name__ == "__main__":
    main()
