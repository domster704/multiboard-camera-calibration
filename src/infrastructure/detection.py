from collections.abc import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray

from domain.models import SIDE, Grid
from infrastructure.dataset import GrayImage

type CornerPoints = NDArray[np.float32]

REFINEMENT_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
type Region = tuple[int, int, int, int]

_BASIS = np.vander(np.arange(SIDE), 4)
_RESIDUAL = np.eye(SIDE) - _BASIS @ np.linalg.pinv(_BASIS)


def grid_residuals(points: CornerPoints) -> NDArray[np.float64]:
    """Оценивает локальные выбросы относительно плавных строк и столбцов сетки."""
    grid = points.reshape(SIDE, SIDE, 2)
    rows: NDArray[np.float64] = np.einsum("ij,kjl->kil", _RESIDUAL, grid)
    columns: NDArray[np.float64] = np.einsum("ij,jkl->ikl", _RESIDUAL, grid)

    return np.maximum(np.linalg.norm(rows, axis=2), np.linalg.norm(columns, axis=2)).ravel()


def refine_outliers(gray: GrayImage, points: CornerPoints, pitch: float) -> CornerPoints:
    """Повторно локализует выбросы по яркости, не подменяя углы значениями полинома."""
    residuals = grid_residuals(points)
    outlier_mask: NDArray[np.bool_] = residuals > 3
    window = min(11, int(pitch / 3))

    if not outlier_mask.any() or window <= 5:
        return points

    candidate = points.copy()
    candidate[outlier_mask] = cv2.cornerSubPix(
        gray,
        points[outlier_mask].copy(),
        (window, window),
        (-1, -1),
        REFINEMENT_CRITERIA,
    )

    if (
        np.linalg.norm(candidate - points, axis=1).max() <= window
        and grid_residuals(candidate).max() < residuals.max()
    ):
        return candidate

    return points


def regions(small: GrayImage, kernel: int = 5) -> Iterator[Region]:
    """Выделяет группы тёмных клеток, окружающих светлые области."""
    dark = cv2.threshold(small, 112, 255, cv2.THRESH_BINARY_INV)[1]
    mask: GrayImage = cv2.dilate(dark, np.ones((kernel, kernel), np.uint8))
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    if hierarchy is None:
        return

    holes = np.zeros(len(contours), int)
    for outline, parent in zip(contours, hierarchy[0, :, 3], strict=True):
        if parent < 0 or cv2.contourArea(outline) < 16:
            continue

        x, y, width, height = cv2.boundingRect(outline)
        if small[y + height // 2, x + width // 2] > 180:
            holes[parent] += 1

    for contour_index in np.flatnonzero(holes >= 6):
        yield cv2.boundingRect(contours[contour_index])


def contains_center(region: Region, board: CornerPoints) -> bool:
    """Сравнивает центр доски с границами области на уменьшенном изображении."""
    left, top, width, height = region
    center_x, center_y = board.mean(axis=0) / 2
    return left <= center_x < left + width and top <= center_y < top + height


def find_candidates(gray: GrayImage, small: GrayImage, region: Region) -> Iterator[CornerPoints]:
    """Возвращает найденные сетки в координатах исходного кадра."""
    x, y, width, height = region
    padding = max(10, round(0.12 * max(width, height)))
    left, top = max(x - padding, 0), max(y - padding, 0)
    right, bottom = x + width + padding, y + height + padding

    attempts: tuple[tuple[GrayImage, int, int], ...] = (
        (small, 2, cv2.CALIB_CB_NORMALIZE_IMAGE),
        (gray, 1, cv2.CALIB_CB_NORMALIZE_IMAGE),
        (small, 2, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY),
    )
    for image, scale, flags in attempts:
        step = 2 // scale
        crop = image[top * step : bottom * step, left * step : right * step]
        found, corners = cv2.findChessboardCornersSB(crop, (SIDE, SIDE), flags=flags)
        if not found:
            continue

        # При изменении масштаба учитываем смещение центров пикселей.
        corners = (corners.reshape(-1, 2) + 0.5) * scale - 0.5
        corners[:, 0] += 2 * left
        corners[:, 1] += 2 * top
        if contains_center(region, corners):
            yield corners


def refine_region(
    gray: GrayImage, small: GrayImage, region: Region, boards: list[CornerPoints]
) -> CornerPoints | None:
    """Уточняет первую подходящую сетку, исключая повторные обнаружения."""
    for corners in find_candidates(gray, small, region):
        grid = corners.reshape(SIDE, SIDE, 2)
        spacing = min(
            float(np.linalg.norm(np.diff(grid, axis=axis), axis=2).min()) for axis in (0, 1)
        )

        # Ограничиваем окно уточнения, чтобы не захватить соседний угол.
        window = max(2, min(5, int(spacing / 4)))
        refined: CornerPoints = cv2.cornerSubPix(
            gray, corners.copy(), (window, window), (-1, -1), REFINEMENT_CRITERIA
        )
        if (
            not np.isfinite(refined).all()
            or np.linalg.norm(refined - corners, axis=1).max() > window
        ):
            continue

        center = refined.mean(axis=0)
        if any(np.linalg.norm(board.mean(axis=0) - center) < spacing for board in boards):
            return None

        return refine_outliers(gray, refined, spacing)

    return None


def detect(gray: GrayImage) -> list[Grid]:
    """Ищет все полные сетки в кадре без подсказок из манифеста.

    Args:
        gray: Исходный монохромный кадр без поворота по EXIF.

    Returns:
        Сетки в пикселях исходного снимка, отсортированные по центру слева направо.
    """
    small: GrayImage = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    boards: list[CornerPoints] = []

    # Меньшее ядро разделяет близкие мишени, склеенные расширением.
    for kernel in (5, 3):
        for region in regions(small, kernel):
            if kernel == 3 and any(contains_center(region, board) for board in boards):
                continue

            board = refine_region(gray, small, region, boards)
            if board is not None:
                boards.append(board)

    boards.sort(key=lambda board: float(board[:, 0].mean()))
    return [tuple((float(x), float(y)) for x, y in board) for board in boards]
