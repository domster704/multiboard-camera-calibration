from collections import defaultdict

import cv2
import numpy as np

from application.risk import Row, compare_frame
from config import load_settings
from domain.models import SIZE, Group
from infrastructure.dataset import CsvRow, load, rows
from infrastructure.linearization import linearize
from infrastructure.report import table


def main() -> None:
    """Проверяет прогноз, собирает геометрию и частоты событий."""
    settings = load_settings()
    cv2.setNumThreads(settings.threads)
    output = settings.results / "robustness"
    observations: dict[int, list[CsvRow]] = defaultdict(list)
    forecasts: dict[int, dict[int, float]] = defaultdict(dict)
    for row in rows(output / "observations.csv"):
        observations[int(row["id"])].append(row)
    for row in rows(output / "forecast.csv"):
        parameters = tuple(int(row[key]) for key in ("threshold", "switch_angle", "budget", "seed"))
        if parameters != (settings.shift_pct, settings.angle_deg, settings.budget, settings.seed):
            raise ValueError("Настройки изменились. Повторите запуск predict.py")
        forecasts[int(row["id"])][int(row["k"])] = float(row["risk"])
    manifest = {int(row["id"]): row for row in rows(settings.assets / "S24_manifest.csv")}

    geometry: list[Row] = []
    metrics: list[Row] = []
    cases: list[Row] = []
    for frame in load(settings.assets):
        points = np.asarray(frame.boards, dtype=np.float32)
        hull = cv2.convexHull(points.reshape(-1, 2))
        area = cv2.contourArea(hull) / (SIZE[0] * SIZE[1])
        sizes = [cv2.contourArea(cv2.convexHull(grid)) for grid in points]
        source = manifest[frame.id]
        info = dict(
            id=frame.id,
            series=source["series"],
            group=frame.group,
            boards=len(points),
            height_cm=source["height_cm"],
            coverage=area,
            median_board_px2=float(np.median(sizes)),
        )
        geometry.append(info)
        if frame.group != Group.DROPOUT:
            continue
        model, _ = linearize(frame)
        info["angle"] = model.angle
        values, details = compare_frame(
            model,
            observations[frame.id],
            forecasts[frame.id],
            settings.shift_pct,
            settings.angle_deg,
        )
        metrics.extend({**info, **value} for value in values)
        cases.extend(details)
    table(output / "geometry.csv", geometry)
    table(output / "metrics.csv", metrics)
    table(output / "comparisons.csv", cases)


if __name__ == "__main__":
    main()
