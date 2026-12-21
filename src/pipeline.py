import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from application.analysis import statistics
from application.experiment import run
from config import Settings
from domain.models import Frame, Group
from infrastructure.audit import audit
from infrastructure.chart import plot
from infrastructure.dataset import load, rows
from infrastructure.report import compare, save_json, table
from infrastructure.vision import fit, validate


def execute(frames: list[Frame], root: Path, output_dir: Path, source: str) -> None:
    """Записывает одну полную серию расчётов для выбранных координат углов."""
    output_dir.mkdir(exist_ok=True, parents=True)
    study = run(frames, fit, validate)

    table(output_dir / "cases.csv", study.cases)
    table(output_dir / "holdout.csv", study.scores)
    table(output_dir / "frames.csv", study.frames)
    plot(output_dir / "sensitivity.svg", study.frames)

    summary = dict(
        statistics=statistics(study),
        source=source,
        python=sys.version.split()[0],
        opencv=cv2.__version__,
        numpy=np.__version__,
        inputs={
            csv_path.name: sha256(csv_path.read_bytes()).hexdigest()
            for csv_path in sorted(root.glob("*.csv"))
        },
        reference=asdict(study.reference),
        reference_holdout_px=study.cases[0].get("holdout_rms_px"),
        counts={group: sum(frame.group == group for frame in frames) for group in Group},
        exclusions=sum(len(frame.omitted) for frame in frames),
    )

    save_json(output_dir / "summary.json", summary)


def run_study(settings: Settings) -> None:
    """Проводит основной эксперимент и при необходимости проверку разметки."""
    root, output_dir = settings.assets, settings.results
    cv2.setNumThreads(settings.threads)

    frames = load(root)
    calibration = output_dir / "calibration"
    execute(frames, root, calibration / "original", "corners.csv")

    if settings.audit:
        audit_dir = output_dir / "audit"
        audit_dir.mkdir(exist_ok=True)
        updated = audit(frames, audit_dir)
        execute(updated, root, calibration / "redetected", "corners_sb.csv")
        compare(calibration, audit_dir, rows(root / "S24_manifest.csv"))
