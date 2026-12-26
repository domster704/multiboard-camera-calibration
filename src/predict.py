from time import perf_counter

import cv2
import numpy as np

from config import load_settings
from domain.influence import sample_subsets
from domain.models import Group
from infrastructure.dataset import load
from infrastructure.linearization import linearize, single_changes
from infrastructure.report import table


def main() -> None:
    """Прогнозирует риск по полной разметке без доступа к результатам перебора."""
    settings = load_settings()
    cv2.setNumThreads(settings.threads)
    output = settings.results / "robustness"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    samples = []
    for frame in load(settings.assets):
        if frame.group != Group.DROPOUT:
            continue
        start = perf_counter()
        model, base = linearize(frame)
        singles = single_changes(frame, base) if model.angle < settings.angle_deg else None
        count = len(frame.boards)
        for lost in range(1, count - 2):
            subsets = sample_subsets(
                count, lost, settings.budget, settings.seed + frame.id * 1000 + lost
            )
            predictions = []
            for subset in subsets:
                shift, geometry = model.predict(subset)
                if singles is not None:
                    shift = float(np.abs(singles[np.asarray(subset) - 1].sum(axis=0)).max())
                predictions.append(shift)
                samples.append(
                    dict(
                        id=frame.id,
                        k=lost,
                        removed=" ".join(map(str, subset)),
                        shift_pct=shift,
                        negative_logdet=geometry,
                    )
                )
            risk = float(np.mean(np.asarray(predictions) > settings.shift_pct))
            records.append(
                dict(
                    id=frame.id,
                    k=lost,
                    boards=count,
                    angle=model.angle,
                    method="joint" if singles is None else "additive",
                    sampled=len(subsets),
                    risk=risk,
                    threshold=settings.shift_pct,
                    switch_angle=settings.angle_deg,
                    budget=settings.budget,
                    seed=settings.seed,
                )
            )
        print(frame.id, round(1000 * (perf_counter() - start), 2), "ms")
    table(output / "forecast.csv", records)
    table(output / "sample.csv", samples)


if __name__ == "__main__":
    main()
