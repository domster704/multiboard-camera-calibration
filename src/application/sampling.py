from collections import defaultdict
from statistics import mean

import numpy as np

from application.risk import Row


def compare_budgets(
    groups: dict[tuple[str, int], list[dict[str, str]]], threshold: int, seed: int, budget: int
) -> list[Row]:
    """Повторяет выборку 100 раз для одинаковых подмножеств у всех методов."""
    results = []
    for limit in sorted({8, 16, 32, 64, budget}):
        rng = np.random.default_rng(seed)
        errors = defaultdict(list)
        for (frame_id, lost), cases in groups.items():
            if lost < 2:
                continue
            count = len(cases)
            selected = np.argsort(rng.random((100, count)), axis=1)[:, :limit]
            exact = np.array([float(case["actual"]) > threshold for case in cases])
            for method in ("actual", "hybrid", "joint", "additive", "scalar", "corrected"):
                events = np.array([float(case[method]) > threshold for case in cases])
                error = np.abs(events[selected].mean(axis=1) - exact.mean())
                errors[method, frame_id].append(error)
        for method in sorted({key[0] for key in errors}):
            matrix = np.stack(
                [np.mean(values, axis=0) for (name, _), values in errors.items() if name == method]
            )
            repeats = matrix.mean(axis=0)
            results.append(
                dict(
                    budget=limit,
                    method=method,
                    mae=mean(repeats),
                    p05=np.quantile(repeats, 0.05),
                    p95=np.quantile(repeats, 0.95),
                )
            )
    return results
