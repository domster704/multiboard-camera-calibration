from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np

from application.risk import auc
from application.sampling import compare_budgets
from config import load_settings
from infrastructure.dataset import CsvRow, rows
from infrastructure.report import save_json, table

METHODS = ("hybrid", "joint", "geometry", "scalar", "additive", "corrected")


def aggregate(group: list[CsvRow], seed: int) -> dict[str, object]:
    """Усредняет внутри кадра, затем между кадрами с одинаковым весом."""

    def by_frame(key: str, error: bool = False) -> dict[str, float]:
        values: dict[str, list[float]] = defaultdict(list)
        for row in group:
            if row[key]:
                value = float(row[key])
                if error:
                    value = abs(value - float(row["risk"]))
                values[row["id"]].append(value)
        return {key: mean(items) for key, items in values.items()}

    result: dict[str, object] = {"frames": len(by_frame("risk")), "groups": len(group)}
    for key in ("risk", "control_rate", "forecast"):
        result[key] = mean(by_frame(key).values())
    result["sample_mae"] = mean(by_frame("forecast", True).values())
    for method in METHODS:
        for suffix in ("_auc", "_control_auc", "_hit"):
            values = by_frame(method + suffix)
            result[method + suffix] = mean(values.values()) if values else None
        if method != "geometry":
            result[method + "_mae"] = mean(by_frame(method + "_risk", True).values())

    # Парный бутстрэп по фотографиям. Одна фотография может входить с несколькими k.
    hybrid = by_frame("hybrid_auc")
    additive = by_frame("additive_auc")
    result["auc_frames"] = len(hybrid)
    result["auc_groups"] = sum(bool(row["hybrid_auc"]) for row in group)
    if hybrid:
        delta = np.array([value - additive[key] for key, value in hybrid.items()])
        draws = np.random.default_rng(seed).choice(delta, size=(5000, len(delta))).mean(axis=1)
        result["delta"] = float(delta.mean())
        result["low"], result["high"] = np.quantile(draws, [0.025, 0.975]).tolist()
    return result


def main() -> None:
    """Сравнивает методы, пороги и выборочную оценку с полным перебором."""
    settings = load_settings()
    output = settings.results / "robustness"
    metrics = rows(output / "metrics.csv")
    cases = rows(output / "comparisons.csv")
    forecasts = rows(output / "forecast.csv")
    groups: dict[tuple[str, int], list[CsvRow]] = defaultdict(list)
    for row in cases:
        groups[row["id"], len(row["removed"].split())].append(row)
    samples = rows(output / "sample.csv")
    for row in samples:
        key = row["id"], int(row["k"])
        case = next(item for item in groups[key] if item["removed"] == row["removed"])
        if not np.isclose(float(case["hybrid"]), float(row["shift_pct"]), rtol=1e-6):
            raise ValueError(f"Расхождение независимого прогноза для {key}")

    table(
        output / "budgets.csv",
        compare_budgets(groups, settings.shift_pct, settings.seed, settings.budget),
    )
    multiple = [row for row in metrics if int(row["k"]) >= 2]
    sections = {"multiple": multiple}
    for label in ("parallel", "diverse"):
        sections[label] = [
            row
            for row in multiple
            if (float(row["angle"]) < settings.angle_deg) == (label == "parallel")
        ]
    for lost in sorted({int(row["k"]) for row in metrics}):
        section = [row for row in metrics if int(row["k"]) == lost]
        sections[f"k{lost}"] = section
        ten = [row for row in section if row["boards"] == "10"]
        if ten:
            sections[f"ten_k{lost}"] = ten
    table(
        output / "summary.csv",
        [
            dict(section=key, **aggregate(group, settings.seed))
            for key, group in sections.items()
            if group
        ],
    )

    series = []
    for label in sorted({row["series"] for row in metrics}):
        pairs = [row for row in metrics if row["series"] == label and row["k"] == "2"]
        if pairs:
            series.append(
                dict(
                    series=label,
                    coverage=median(float(row["coverage"]) for row in pairs),
                    **aggregate(pairs, settings.seed),
                )
            )
    table(output / "series.csv", series)

    sensitivity = []
    for threshold in sorted({2, 5, 10, settings.shift_pct}):
        for clean in (False, True):
            subset = []
            for row in multiple:
                group = groups[row["id"], int(row["k"])]
                if clean:
                    group = [
                        case
                        for case in group
                        if case["warning"] == "False" and case["failed"] == "False"
                    ]
                event = np.array([float(case["actual"]) > threshold for case in group])
                if not event.any() or event.all():
                    continue
                values = {
                    method + "_auc": str(
                        auc(np.array([float(case[method]) for case in group]), event)
                    )
                    for method in METHODS
                }
                subset.append({**row, **values})
            if subset:
                stats = aggregate(subset, settings.seed)
                sensitivity.append(
                    dict(
                        threshold=threshold,
                        clean=clean,
                        **{
                            key: value
                            for key, value in stats.items()
                            if key.endswith("_auc")
                            and "control" not in key
                            or key in ("frames", "groups", "low", "high", "delta")
                        },
                    )
                )
    table(output / "sensitivity.csv", sensitivity)
    ids = {row["id"]: row for row in forecasts}
    observations = rows(output / "observations.csv")
    save_json(
        output / "counts.json",
        dict(
            frames=len(ids),
            methods=dict(Counter(row["method"] for row in ids.values())),
            fits=len(ids)
            + sum(int(row["boards"]) for row in ids.values() if row["method"] == "additive"),
            samples=len(samples),
            statuses=dict(Counter(row["status"] for row in observations)),
            warnings=sum(int(row["warnings"]) for row in metrics),
            seed=settings.seed,
            budget=settings.budget,
            angle=settings.angle_deg,
            threshold=settings.shift_pct,
        ),
    )


if __name__ == "__main__":
    main()
