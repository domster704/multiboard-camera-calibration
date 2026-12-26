import cv2
import numpy as np

from domain.influence import Influence, reduce_pose
from domain.models import SIZE, Camera, Frame
from infrastructure.vision import BOARD_POINTS, fit, solve


def linearize(frame: Frame) -> tuple[Influence, Camera]:
    """Строит вклады мишеней из одной калибровки исходного снимка."""
    camera, rotations, translations = solve(frame.boards)
    matrix = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1.0]])
    distortion = np.array([camera.k1, camera.k2, 0.0, 0.0, 0.0])
    scales = np.array([camera.fx, camera.fy, *SIZE, 1.0, 1.0])
    information = []
    gradients = []
    for grid, rotation, translation in zip(frame.boards, rotations, translations, strict=True):
        projected, jacobian = cv2.projectPoints(
            BOARD_POINTS.astype(float), rotation, translation, matrix, distortion
        )
        residual = projected.ravel() - np.asarray(grid, dtype=np.float32).ravel()
        # Первые шесть столбцов задают позу, следующие шесть — fx, fy, cx, cy, k1, k2.
        block, gradient = reduce_pose(jacobian[:, :6], jacobian[:, 6:12] * scales, residual)
        information.append(block)
        gradients.append(gradient)
    normals = np.array([cv2.Rodrigues(rotation)[0][:, 2] for rotation in rotations])
    angle = float(np.degrees(np.arccos(np.clip(abs(normals @ normals.T).min(), 0, 1))))
    return Influence(np.stack(information), np.stack(gradients), angle), camera


def single_changes(frame: Frame, base: Camera) -> np.ndarray:
    """Измеряет подписанные сдвиги по обеим осям для почти параллельных досок."""
    shifts = []
    for index in range(len(frame.boards)):
        try:
            camera = fit(frame.boards[:index] + frame.boards[index + 1 :])
            shifts.append([100 * (camera.fx / base.fx - 1), 100 * (camera.fy / base.fy - 1)])
        except ArithmeticError:
            shifts.append([np.inf, np.inf])
    return np.asarray(shifts)
