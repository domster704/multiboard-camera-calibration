from collections import defaultdict
from statistics import mean

import numpy as np

from application.risk import ranks
from application.stability import Record, ranking
from config import load_settings
from infrastructure.dataset import rows
from infrastructure.report import table
from stability import indexed
from transfer import run


def main() -> None:
    """Проверяет чувствительность прогноза к составу опоры, порогам и составу серий."""
    settings = load_settings()
    folder = settings.results / "stability"
    old = settings.results / "robustness"
    groups: dict[tuple[int, int], list[Record]] = defaultdict(list)
    observations = indexed(old / "observations.csv")
    events = indexed(folder / "events.csv")
    series = {int(row["id"]): row["series"] for row in rows(settings.assets / "S24_manifest.csv")}

    for split in (0, 1):
        run(True, split=split)
        for key, row in indexed(folder / f"reference_{split}.csv").items():
            if key in events:
                events[key][f"split_{split}"] = row["priority"]

    for key, row in events.items():
        frame_id, removed = key
        case = observations[key]
        base = observations[frame_id, ""]
        failure = case["status"] != "ok"
        record: Record = dict(row)
        record["clean"] = not failure and float(case["slope"]) > 0
        for threshold in (0.1, 0.25, 0.5, 1.0):
            record[f"rms_{threshold}"] = (
                failure or float(case["rms"]) - float(base["rms"]) > threshold
            )
        groups[frame_id, len(removed.split())].append(record)

    # Сравниваем с более простыми вариантами того же правила.
    for group in groups.values():
        diverse = float(group[0]["full_angle"]) >= settings.angle_deg
        geometry = ranks(np.array([float(item["anchor_det"]) for item in group]))
        for field in ("variance", "bias", "transfer"):
            secondary = ranks(np.array([float(item[field]) for item in group]))
            for index, item in enumerate(group):
                combined = geometry[index] + secondary[index]
                if field == "transfer":
                    item["no_switch"] = combined
                else:
                    item[f"with_{field}"] = combined if diverse else geometry[index]

    methods = ["geometry", "anchor_det", "with_variance", "with_bias", "no_switch", "priority"]
    table(folder / "ablations.csv", ranking(groups, "rms_0.25", methods, settings.seed))
    results = []
    methods = ["geometry", "anchor_det", "priority", "split_0", "split_1"]
    for clean in (False, True):
        pool = {
            key: [row for row in group if not clean or row["clean"]]
            for key, group in groups.items()
        }
        for threshold in (0.1, 0.25, 0.5, 1.0):
            results.extend(
                dict(clean=clean, **row)
                for row in ranking(pool, f"rms_{threshold}", methods, settings.seed)
            )
    table(folder / "checks.csv", results)

    # Вклад каждой серии оценивается без повторного выбора параметров метода.
    by_frame = []
    for frame_id in sorted({key[0] for key in groups}):
        pool = {key: group for key, group in groups.items() if key[0] == frame_id}
        measures = ranking(pool, "rms_0.25", ["geometry", "priority"], settings.seed)
        if measures:
            by_frame.append(
                dict(
                    id=frame_id,
                    series=series[frame_id],
                    geometry=measures[0]["auc"],
                    priority=measures[1]["auc"],
                    delta=measures[1]["delta"],
                )
            )
    table(folder / "frame_effects.csv", by_frame)
    summaries = []
    for name in sorted({row["series"] for row in by_frame}):
        included = [float(row["delta"]) for row in by_frame if row["series"] == name]
        remaining = [float(row["delta"]) for row in by_frame if row["series"] != name]
        summaries.append(
            dict(
                series=name,
                frames=len(included),
                mean_delta=mean(included),
                without_series=mean(remaining),
            )
        )
    table(folder / "series_effects.csv", summaries)


if __name__ == "__main__":
    main()
