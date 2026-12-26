from collections import defaultdict

import numpy as np

from application.stability import paired_interval
from config import load_settings
from domain.influence import Array
from infrastructure.dataset import CsvRow, rows
from infrastructure.report import table


def stratified(labels: Array, scores: Array, budget: int, rng: np.random.Generator) -> Array:
    """Берёт по одному наблюдению из каждой группы рангов с весом по размеру группы."""
    order = np.argsort(scores, axis=1, kind="stable")
    sorted_labels = np.take_along_axis(labels, order, axis=1)
    estimates = np.zeros(len(labels))
    for block in np.array_split(np.arange(labels.shape[1]), min(budget, labels.shape[1])):
        draws = rng.choice(block, size=len(labels))
        estimates += len(block) * sorted_labels[np.arange(len(labels)), draws]
    return estimates / labels.shape[1]


def errors(
    group: list[CsvRow], limit: int, budget: int, threshold: int, rng: np.random.Generator
) -> dict[str, Array]:
    """Имитирует один бюджет на одинаковых случайных пулах для всех методов."""
    pool = np.argsort(rng.random((200, len(group))), axis=1)[:, :limit]
    population = np.array([row["control_auto"] == "True" for row in group])
    labels = population[pool].astype(float)
    geometry = np.array([float(row["geometry"]) for row in group])[pool]
    anchor = np.array([float(row["anchor_det"]) for row in group])[pool]
    transfer = np.array([float(row["transfer"]) for row in group])[pool]
    priority = anchor
    if float(group[0]["full_angle"]) >= threshold:
        # В группах данного датасета обе оценки непрерывны, учитываем и возможные связи.
        def ranks(values: Array) -> Array:
            left = values[:, :, None]
            right = values[:, None, :]
            return (left > right).sum(axis=2) + 0.5 * (left == right).sum(axis=2)

        priority = ranks(anchor) + ranks(transfer)
    estimates = dict(
        random=labels[:, :budget].mean(axis=1),
        geometry=stratified(labels, geometry, budget, rng),
        priority=stratified(labels, priority, budget, rng),
    )
    return {key: np.abs(value - population.mean()) for key, value in estimates.items()}


def main() -> None:
    """Сравнивает оценку доли опасных сочетаний при равном числе повторных калибровок."""
    settings = load_settings()
    folder = settings.results / "stability"
    groups: dict[tuple[str, int], list[CsvRow]] = defaultdict(list)
    for row in rows(folder / "events.csv"):
        groups[row["id"], len(row["removed"].split())].append(row)
    report = []
    for budget in (2, 4, 8, 16):
        if budget > settings.budget:
            continue
        rng = np.random.default_rng(settings.seed)
        by_frame = defaultdict(list)
        for (frame_id, _), group in groups.items():
            error = errors(group, settings.budget, budget, settings.angle_deg, rng)
            by_frame[frame_id].append(np.stack(list(error.values())))
        trials = np.stack([np.mean(trial, axis=0) for trial in by_frame.values()])
        for index, method in enumerate(("random", "geometry", "priority")):
            difference = (trials[:, index] - trials[:, 0]).mean(axis=1)
            report.append(
                dict(
                    budget=budget,
                    method=method,
                    mae=trials[:, index].mean(),
                    **paired_interval(difference.tolist(), settings.seed),
                )
            )
    table(folder / "budget.csv", report)


if __name__ == "__main__":
    main()
