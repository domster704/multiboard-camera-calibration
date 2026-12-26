from collections import defaultdict
from math import nan

import numpy as np

from application.risk import auc
from domain.influence import Array
from infrastructure.dataset import CsvRow

type Key = tuple[int, str]
type Cases = dict[Key, CsvRow]
type Record = dict[str, object]


def discrepancy(first: CsvRow, second: CsvRow) -> float:
    """Симметричное расхождение фокуса двух решений в процентах."""
    if any(row["status"] in ("failed", "fit_failed") for row in (first, second)):
        return nan
    return max(
        200 * abs(float(first[key]) - float(second[key])) / (float(first[key]) + float(second[key]))
        for key in ("fx", "fy")
    )


def outcomes(case: CsvRow, base: CsvRow, threshold: int) -> dict[str, bool]:
    """Считает последствия удаления относительно полного кадра при тех же настройках."""
    if base["status"] != "ok":
        raise ValueError(f"Нет контрольной оценки для полного кадра {base['id']}")
    failure = case["status"] != "ok"
    focus = (
        case["status"] == "fit_failed"
        or max(abs(float(case[key]) / float(base[key]) - 1) * 100 for key in ("fx", "fy"))
        > threshold
    )
    control = failure or float(case["rms"]) - float(base["rms"]) > 0.25
    return dict(control=control, focus=focus)


def paired_interval(differences: list[float], seed: int) -> dict[str, float]:
    """Ресемплирует целые кадры, сохраняя пары вариантов."""
    values = np.asarray(differences)
    draws = np.random.default_rng(seed).choice(values, (5000, len(values))).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(delta=float(values.mean()), low=float(low), high=float(high))


def summarize_pairs(pairs: list[Record], fields: list[str], seed: int) -> list[Record]:
    """Каждый кадр получает одинаковый вес независимо от числа возможных обменов."""
    summary = []
    for field in fields:
        matched: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for row in pairs:
            before = float(row[field + "_before"])
            after = float(row[field + "_after"])
            if np.isfinite(before) and np.isfinite(after):
                matched[int(row["id"])].append((before, after))
        if not matched:
            continue
        per_frame = np.array([np.mean(values, axis=0) for values in matched.values()])
        before, after = per_frame.mean(axis=0)
        changes = per_frame[:, 1] - per_frame[:, 0]
        summary.append(
            dict(
                metric=field,
                pairs=sum(map(len, matched.values())),
                frames=len(matched),
                before=before,
                after=after,
                lower=int(sum(changes < 0)),
                higher=int(sum(changes > 0)),
                **paired_interval(changes.tolist(), seed),
            )
        )
    return summary


def ranking(
    groups: dict[tuple[int, int], list[Record]], target: str, methods: list[str], seed: int
) -> list[Record]:
    """Сравнивает ROC AUC и долю опасных среди первых 20% сочетаний при равном k."""
    by_frame = defaultdict(list)
    for (frame_id, _), items in groups.items():
        events = np.array([bool(row[target]) for row in items])
        if not events.any() or events.all():
            continue
        result = []
        for method in methods:
            scores: Array = np.array([float(row[method]) for row in items])
            size = (len(scores) + 4) // 5
            cutoff = np.partition(scores, -size)[-size]
            above = scores > cutoff
            ties = scores == cutoff
            hits = events[above].sum() + (size - int(above.sum())) * events[ties].mean()
            result.append((auc(scores, events), float(hits / size)))
        by_frame[frame_id].append(result)
    if not by_frame:
        return []
    means = np.array([np.mean(values, axis=0) for values in by_frame.values()])
    return [
        dict(
            target=target,
            method=method,
            frames=len(means),
            groups=sum(map(len, by_frame.values())),
            auc=means[:, index, 0].mean(),
            precision20=means[:, index, 1].mean(),
            baseline=methods[0],
            **paired_interval((means[:, index, 0] - means[:, 0, 0]).tolist(), seed),
        )
        for index, method in enumerate(methods)
    ]
