from collections import defaultdict
from math import comb

import numpy as np

from domain.influence import Array, Influence, Subset
from domain.models import SIZE

type Row = dict[str, object]


def ranks(values: Array) -> Array:
    """Присваивает одинаковым значениям средний ранг, начиная с нуля."""
    _, indices, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[indices]


def auc(scores: Array, events: Array) -> float | None:
    """Вероятность поставить опасную потерю выше безопасной в том же кадре."""
    positives = int(events.sum())
    negatives = len(events) - positives
    if not positives or not negatives:
        return None
    return float(
        (ranks(scores)[events].sum() - positives * (positives - 1) / 2) / (positives * negatives)
    )


def shifts(row: dict[str, str], base: dict[str, str]) -> Array:
    """Сохраняет знак сдвига для аддитивного прогноза по осям."""
    if row["status"] == "fit_failed":
        return np.full(2, np.inf)
    return np.array([100 * (float(row[key]) / float(base[key]) - 1) for key in ("fx", "fy")])


def compare_frame(
    model: Influence,
    observations: list[dict[str, str]],
    forecasts: dict[int, float],
    threshold: int,
    angle_deg: int,
) -> tuple[list[Row], list[Row]]:
    """Сопоставляет прогнозы с переоценкой камеры при фиксированных кадре и числе потерь."""
    base = next(row for row in observations if not row["removed"])
    count = len(model.information)
    singles = {int(row["removed"]): shifts(row, base) for row in observations if row["k"] == "1"}
    # Поправка за совместную потерю информации относительно одиночных исключений.
    single_steps = {}
    total = model.information.sum(axis=0)
    for row in observations:
        if row["k"] != "1":
            continue
        index = int(row["removed"])
        if row["status"] == "fit_failed":
            single_steps[index] = np.full(6, np.inf)
            continue
        delta = np.array(
            [float(row[name]) - float(base[name]) for name in ("fx", "fy", "cx", "cy", "k1", "k2")]
        )
        delta /= np.array([float(base["fx"]), float(base["fy"]), *SIZE, 1, 1])
        single_steps[index] = (total - model.information[index - 1]) @ delta
    groups: dict[int, list[Row]] = defaultdict(list)
    for row in observations:
        if not row["removed"]:
            continue
        removed: Subset = tuple(map(int, row["removed"].split()))
        joint, geometry = model.predict(removed)
        matrix = total - model.information[np.array(removed) - 1].sum(axis=0)
        rhs = sum(single_steps[i] for i in removed)
        corrected = (
            100 * float(np.abs(np.linalg.solve(matrix, rhs)[:2]).max())
            if np.isfinite(rhs).all() and np.isfinite(joint)
            else float("inf")
        )
        additive = float(np.abs(sum(singles[i] for i in removed)).max())
        scalar = sum(float(np.abs(singles[i]).max()) for i in removed)
        change = float(np.abs(shifts(row, base)).max())
        failure = row["status"] != "ok"
        control = failure or float(row["rms"]) - float(base["rms"]) > 0.25
        groups[len(removed)].append(
            dict(
                id=base["id"],
                removed=row["removed"],
                actual=change,
                hybrid=joint if model.angle >= angle_deg else additive,
                corrected=corrected,
                joint=joint,
                geometry=geometry,
                additive=additive,
                scalar=scalar,
                control=control,
                failed=failure,
                warning=float(row["slope"] or 0) <= 0,
            )
        )

    metrics: list[Row] = []
    for lost in range(1, count - 2):
        cases = groups[lost]
        if len({case["removed"] for case in cases}) != comb(count, lost) or len(cases) != comb(
            count, lost
        ):
            raise ValueError(f"Неполный перебор для {base['id']}, k={lost}")
        actual = np.array([case["actual"] for case in cases])
        control = np.array([case["control"] for case in cases])
        flags = np.array([case["warning"] for case in cases])
        event = actual > threshold
        result: Row = dict(
            id=base["id"],
            boards=count,
            k=lost,
            cases=len(cases),
            risk=float(event.mean()),
            forecast=forecasts[lost],
            control_rate=float(control.mean()),
            warnings=int(flags.sum()),
            failures=sum(bool(case["failed"]) for case in cases),
        )
        for method in ("hybrid", "corrected", "joint", "geometry", "scalar", "additive"):
            score = np.array([case[method] for case in cases])
            result[method + "_auc"] = auc(score, event)
            result[method + "_control_auc"] = auc(score, control)
            result[method + "_hit"] = int(actual[np.argmax(score)] == actual.max())
            if method != "geometry":
                result[method + "_risk"] = float((score > threshold).mean())
        metrics.append(result)
    return metrics, [case for group in groups.values() for case in group]
