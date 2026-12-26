import cv2
import numpy as np
from numpy.typing import NDArray

from domain.models import SIDE, SIZE, Camera, Grid
from infrastructure.dataset import GrayImage

type FloatArray = NDArray[np.float64]

BOARD_POINTS: NDArray[np.float32] = np.array(
    [(x, y, 0) for y in range(SIDE) for x in range(SIDE)], np.float32
)
CALIBRATION_FLAGS = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3


def fit(boards: tuple[Grid, ...]) -> Camera:
    """Оценивает общие параметры камеры при независимых позах досок.

    Args:
        boards: Полные сетки в порядке строк. Сторона клетки равна единице.

    Returns:
        Параметры камеры и среднеквадратичная ошибка на исходных углах.

    Raises:
        ArithmeticError: Если решение некорректно или мишень за камерой.
    """
    return solve(boards)[0]


def solve(
    boards: tuple[Grid, ...],
    initial: Camera | None = None,
    iterations: int = 30,
) -> tuple[Camera, tuple[FloatArray, ...], tuple[FloatArray, ...]]:
    """Возвращает и позы досок в том же оптимуме, что и параметры камеры."""
    if len(boards) < 2:
        raise ArithmeticError("Недостаточно плоскостей")

    try:
        camera_matrix: FloatArray
        distortion: FloatArray
        rotations: tuple[FloatArray, ...]
        translations: tuple[FloatArray, ...]
        flags = CALIBRATION_FLAGS
        matrix = coefficients = None
        if initial is not None:
            flags |= cv2.CALIB_USE_INTRINSIC_GUESS
            matrix = np.array(
                [[initial.fx, 0, initial.cx], [0, initial.fy, initial.cy], [0, 0, 1.0]]
            )
            coefficients = np.array([initial.k1, initial.k2, 0.0, 0.0, 0.0])

        rms, camera_matrix, distortion, rotations, translations = cv2.calibrateCamera(
            [BOARD_POINTS] * len(boards),
            [np.asarray(grid, np.float32) for grid in boards],
            SIZE,
            matrix,
            coefficients,
            flags=flags,
            criteria=(
                cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                iterations,
                float(np.finfo(float).eps),
            ),
        )

        if not (
            np.isfinite(camera_matrix).all()
            and np.isfinite(distortion).all()
            and np.isfinite(rms)
            and min(camera_matrix[0, 0], camera_matrix[1, 1]) > 0
        ):
            raise ArithmeticError("Некорректные параметры")

        for rotation, translation in zip(rotations, translations, strict=True):
            check_depth(rotation, translation)

        camera = Camera(
            fx=float(camera_matrix[0, 0]),
            fy=float(camera_matrix[1, 1]),
            cx=float(camera_matrix[0, 2]),
            cy=float(camera_matrix[1, 2]),
            k1=float(distortion.flat[0]),
            k2=float(distortion.flat[1]),
            train_rms_px=float(rms),
        )
        return camera, rotations, translations
    except cv2.error as exc:
        raise ArithmeticError(exc.err) from exc


def check_depth(rotation: FloatArray, translation: FloatArray) -> None:
    """Проверяет положительность глубины всех углов мишени."""
    depth: FloatArray = BOARD_POINTS @ cv2.Rodrigues(rotation)[0][2] + translation[2, 0]

    if not (np.isfinite(depth) & (depth > 0)).all():
        raise ArithmeticError("Недопустимая глубина")


def validate(camera: Camera, board: Grid) -> float:
    """Проверяет перенос калибровки на контрольный кадр.

    Args:
        camera: Модель с фиксированными внутренними параметрами.
        board: Измеренные углы одной доски.

    Returns:
        RMS по 49 углам, каждый предсказан по противоположной половине сетки.
    """
    camera_matrix: FloatArray = np.array(
        [[camera.fx, 0.0, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0]]
    )
    distortion: FloatArray = np.array([camera.k1, camera.k2, 0.0, 0.0, 0.0])
    image_points = np.asarray(board, np.float64)
    object_points = BOARD_POINTS.astype(np.float64)
    squared_errors: list[np.float64] = []

    try:
        for parity in (0, 1):
            pose_mask: NDArray[np.bool_] = (object_points[:, 0] + object_points[:, 1]) % 2 == parity

            success, rotation, translation = cv2.solvePnP(
                object_points[pose_mask],
                image_points[pose_mask],
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )

            if not success:
                raise ArithmeticError("Не удалось оценить позу")

            check_depth(rotation, translation)

            projected: FloatArray = cv2.projectPoints(
                object_points[~pose_mask], rotation, translation, camera_matrix, distortion
            )[0].reshape(-1, 2)
            squared_errors.extend(np.sum((projected - image_points[~pose_mask]) ** 2, axis=1))
    except cv2.error as exc:
        raise ArithmeticError(exc.err) from exc

    rms = float(np.sqrt(np.mean(squared_errors)))
    if not np.isfinite(rms):
        raise ArithmeticError("Ошибка проекции не определена")

    return rms


def redetect(gray: GrayImage, grid: Grid) -> tuple[Grid, float, float, int] | None:
    """Повторно находит сетку в области из разметки с учётом симметрий квадрата."""
    original: FloatArray = np.asarray(grid).reshape(SIDE, SIDE, 2)
    minimum, maximum = np.min(original, axis=(0, 1)), np.max(original, axis=(0, 1))
    padding = (maximum - minimum) * 0.32
    x, y = np.maximum(0, minimum - padding).astype(int)
    right, bottom = np.ceil(maximum + padding).astype(int)

    success, found = cv2.findChessboardCornersSB(
        gray[y:bottom, x:right], (SIDE, SIDE), flags=cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if not success:
        # Повторяем поиск на уменьшенной области и возвращаем координаты центров пикселей.
        region = gray[y:bottom, x:right]
        small = cv2.resize(region, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

        success, found = cv2.findChessboardCornersSB(
            small, (SIDE, SIDE), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        )

        if not success:
            return None
        found = (found + 0.5) * 2 - 0.5

    candidate: FloatArray = found.reshape(SIDE, SIDE, 2) + [x, y]
    aligned, distances = align_grid(original, candidate)
    points: Grid = tuple((float(x), float(y)) for x, y in aligned.reshape(-1, 2))

    return points, float(np.median(distances)), float(distances.max()), int(distances.argmax())


def align_grid(original: FloatArray, candidate: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Выбирает ближайшую из восьми ориентаций квадратной сетки."""
    variants = (
        np.rot90(orientation, turns)
        for orientation in (candidate, candidate[::-1])
        for turns in range(4)
    )

    def mean_distance(grid: FloatArray) -> float:
        return float(np.linalg.norm(grid - original, axis=2).mean())

    aligned = min(variants, key=mean_distance)
    return aligned, np.linalg.norm(aligned - original, axis=2)
