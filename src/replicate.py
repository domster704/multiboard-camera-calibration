from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import cv2

from benchmark import enumerate_cases
from config import load_settings
from domain.models import Frame, Group
from infrastructure.dataset import load, read_grids
from infrastructure.report import save_json, table
from infrastructure.vision import fit


def alternate(frames: list[Frame], path: Path) -> list[Frame]:
    """Заменяет координаты только на исследуемых кадрах, сохраняя опору и контроль."""
    grids = read_grids(path)
    return [
        replace(
            frame, boards=tuple(grids[frame.id, index + 1] for index in range(len(frame.boards)))
        )
        if frame.group == Group.DROPOUT
        else frame
        for frame in frames
    ]


def main() -> None:
    """Изолирует влияние координат углов и начальных параметров оптимизации."""
    settings = load_settings()
    cv2.setNumThreads(settings.threads)
    frames = load(settings.assets)
    output = settings.results / "stability"
    output.mkdir(parents=True, exist_ok=True)
    corners = settings.results / "audit" / "corners_sb.csv"
    default = settings.results / "robustness" / "observations.csv"
    changed = alternate(frames, corners)
    reference = fit(
        tuple(grid for frame in frames if frame.group == Group.REFERENCE for grid in frame.boards)
    )
    inputs = [default, corners, *sorted(settings.assets.glob("*.csv"))]
    save_json(
        output / "inputs.json",
        dict(
            reference=asdict(reference),
            opencv=cv2.__version__,
            hashes={path.name: sha256(path.read_bytes()).hexdigest() for path in inputs},
        ),
    )
    for name, data, initial in (
        ("fixed_start", frames, reference),
        ("sb", changed, None),
        ("sb_fixed_start", changed, reference),
    ):
        print(name, flush=True)
        table(output / f"{name}.csv", enumerate_cases(data, settings, initial))


if __name__ == "__main__":
    main()
