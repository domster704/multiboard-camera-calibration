from collections.abc import Iterable
from itertools import combinations

import cv2
import numpy as np

from application.risk import ranks
from config import load_settings
from domain.influence import Subset, sample_subsets
from domain.models import Group
from domain.transfer import Transfer
from infrastructure.anchor import anchored, reference_metric
from infrastructure.dataset import read_grids, rows
from infrastructure.report import table
from infrastructure.vision import fit


def rank_choices(
    model: Transfer, frame_id: int, choices: Iterable[Subset], switch: int, *, refined: bool = False
) -> list[dict]:
    """Ранжирует только предоставленные сочетания при фиксированном числе потерь."""
    full_angle = model.angle(())
    constrained = model.fixed_center() if refined else None
    records = []
    for subset in choices:
        records.append(
            dict(
                id=frame_id,
                removed=" ".join(map(str, subset)),
                angle=model.angle(subset),
                full_angle=full_angle,
                **model.scores(subset),
            )
        )
        if constrained is not None:
            estimate = constrained.scores(subset)
            records[-1].update(center_bias=estimate["bias"], center_variance=estimate["variance"])
    if not records:
        return []
    rank_scores(records, switch, refined=refined)
    return records


def rank_scores(records: list[dict], switch: int, *, refined: bool) -> None:
    """Обновляет относительные баллы для одного списка кандидатов."""
    if not records:
        return
    diverse = float(records[0]["full_angle"]) >= switch

    def column(name: str) -> np.ndarray:
        return ranks(np.array([float(row[name]) for row in records]))

    geometry = column("anchor_det")
    methods = {"priority": ("anchor_det", "transfer")}
    if refined:
        methods["refined"] = ("center_bias", "center_variance")
    for method, (first, second) in methods.items():
        values = (column(first) + column(second)) / 2 if diverse else geometry
        for row, score in zip(records, values, strict=True):
            row[method] = float(score) / max(1, len(records) - 1)


def run(exhaustive: bool = False, *, split: int | None = None, refined: bool = False) -> None:
    """Рассчитывает прогноз по A и C, не читая результатов перекалибровок."""
    settings = load_settings()
    cv2.setNumThreads(settings.threads)
    grids = read_grids(settings.assets / "corners.csv")
    manifest = rows(settings.assets / "S24_manifest.csv")
    reference = tuple(grids[int(row["id"]), 1] for row in manifest if row["set"] == Group.REFERENCE)
    if split is not None:
        reference = reference[split::2]
    camera = fit(reference)
    metric = reference_metric(camera, reference)

    records = []
    for row in manifest:
        if row["set"] != Group.DROPOUT:
            continue
        frame_id = int(row["id"])
        numbers = range(1, int(row["detected_boards"]) + 1)
        model = anchored(camera, metric, tuple(grids[frame_id, index] for index in numbers))
        for lost in range(0 if exhaustive else 2, len(numbers) - 2):
            choices = (
                combinations(numbers, lost)
                if exhaustive
                else sample_subsets(
                    len(numbers), lost, settings.budget, settings.seed + frame_id * 1000 + lost
                )
            )
            records.extend(
                rank_choices(model, frame_id, choices, settings.angle_deg, refined=refined)
            )
    output = settings.results / ("refined" if refined else "stability")
    output.mkdir(exist_ok=True, parents=True)
    name = "transfer.csv" if exhaustive else "shortlist.csv"
    if split is not None:
        name = f"reference_{split}.csv"
    table(output / name, records)


if __name__ == "__main__":
    run()
