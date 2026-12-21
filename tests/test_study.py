from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from application.analysis import describe
from application.experiment import run
from domain.models import Camera, Frame, Grid, Group
from infrastructure.dataset import load, rows
from infrastructure.vision import BOARD_POINTS, fit, validate

DATASET = Path("multiboard-camera-calibration-dataset")
MODEL = Camera(2700.0, 2680.0, 1980.0, 1490.0, 0.04, -0.01, 0.0)


def project(index: int) -> Grid:
    """Создаёт проекции без шума с известными параметрами."""
    camera_matrix = np.array([[MODEL.fx, 0, MODEL.cx], [0, MODEL.fy, MODEL.cy], [0, 0, 1.0]])
    distortion = np.array([MODEL.k1, MODEL.k2, 0.0, 0.0, 0.0])

    image_points = cv2.projectPoints(
        BOARD_POINTS.astype(float),
        np.array([0.12 * index - 0.4, 0.3 * np.cos(index), 0.15 * index]),
        np.array([index - 6.0, index % 3 - 4.0, 10.0 + index % 2]),
        camera_matrix,
        distortion,
    )[0]

    return tuple((float(x), float(y)) for x, y in image_points.reshape(-1, 2))


def test_known_camera() -> None:
    """Восстанавливает параметры из нескольких непараллельных плоскостей."""
    camera = fit(tuple(project(index) for index in range(7)))
    assert camera.change(MODEL)["f_max_pct"] < 0.001
    assert validate(camera, project(7)) < 0.001


def test_cross_validation() -> None:
    """Проверяет, что ошибка учитывает возмущённый угол обеих чётностей."""
    grid = project(3)
    assert validate(MODEL, grid) < 1e-5

    for index in (0, 1):
        noisy = list(grid)
        x, y = noisy[index]
        noisy[index] = (x + 7, y)
        assert validate(MODEL, tuple(noisy)) >= 0.999


def test_radial() -> None:
    """Обнаруживает убывание радиуса в середине диапазона и на краю."""
    assert MODEL.radial_min_slope() > 0
    assert replace(MODEL, k2=-2).radial_min_slope() < 0
    assert replace(MODEL, k1=-3, k2=3).radial_min_slope() < 0


def test_no_leakage_and_failure() -> None:
    """Исключает B и E из оценки камеры и не маскирует сбой исключения."""
    grids = tuple(project(index) for index in range(7))
    frames = [
        Frame(1, Group.REFERENCE, Path(), grids[:1]),
        Frame(2, Group.HOLDOUT, Path(), grids[1:2]),
        Frame(3, Group.DROPOUT, Path(), grids[2:6], (1, 2, 3, 4)),
        Frame(4, Group.OCCLUSION, Path(), grids[6:]),
    ]
    calls = []

    def estimate(boards: tuple[Grid, ...]) -> Camera:
        calls.append(boards)
        if boards == grids[3:6]:
            raise ArithmeticError("Сбой")
        return MODEL

    def score(camera: Camera, board: Grid) -> float:
        assert board == grids[1]
        return 1.0

    result = run(frames, estimate, score)

    assert calls == [
        grids[:1],
        grids[2:6],
        *(grids[2:index] + grids[index + 1 : 6] for index in range(2, 6)),
    ]
    assert result.frames[0]["failed_fits"] == 1
    assert "worst_delta_f_max_pct" not in result.frames[0]


def test_invalid_fit() -> None:
    """Отклоняет одну плоскость."""
    with pytest.raises(ArithmeticError):
        fit((project(1),))


def test_summary_counts_only_available_values() -> None:
    """Сохраняет знаменатель n и исключает отсутствующие измерения."""
    measurements = [{"error": 2.0}, {}, {"error": 4.0}]

    assert describe(measurements, "error") == {"n": 2, "median": 3.0, "maximum": 4.0}
    assert describe(measurements, "missing") == {"n": 0}


@pytest.mark.skipif(not (DATASET / "S24_manifest.csv").exists(), reason="Нужен набор S24")
def test_s24() -> None:
    """Проверяет целостность набора и воспроизводимость опорной модели."""
    frames = load(DATASET)
    assert len(frames) == 117
    assert sum(len(frame.boards) for frame in frames) == 624
    assert sum(len(frame.omitted) for frame in frames) == 532

    extra = [frame for frame in frames if frame.id > 80]
    assert len(extra) == 37
    for frame in extra:
        assert frame.group == Group.DROPOUT
        assert len(frame.boards) == (11 if frame.id in {82, 85, 87} else 10)

    for row in rows(DATASET / "S24_manifest.csv"):
        geometry = ("60", "160") if row["series"] == "60_sm_160sm" else ("100", "200")
        assert (row["height_cm"], row["distance_cm"]) == geometry
        assert Path(row["path"]).parent == Path(row["set"])

    reference = fit(tuple(frame.boards[0] for frame in frames if frame.group == Group.REFERENCE))
    assert reference.train_rms_px == pytest.approx(0.435, abs=0.0005)
