from collections.abc import Iterator

import cv2
import numpy as np

from domain.influence import Array, reduce_pose
from domain.models import SIZE, Camera, Grid
from domain.transfer import Transfer, test_jacobian
from infrastructure.vision import BOARD_POINTS, check_depth


def derivatives(
    camera: Camera, boards: tuple[Grid, ...]
) -> Iterator[tuple[Array, Array, Array, Array]]:
    """Линеаризует сетки при одной опорной камере. Для каждой доски уточняет только позу."""
    matrix = np.array([[camera.fx, 0.0, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0]])
    distortion = np.array([camera.k1, camera.k2, 0.0, 0.0, 0.0])
    scales = np.array([camera.fx, camera.fy, *SIZE, 1.0, 1.0])
    points = BOARD_POINTS.astype(float)
    for grid in boards:
        measured = np.array(grid, dtype=float)
        ok, rotation, translation = cv2.solvePnP(
            points, measured, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            raise ArithmeticError("Не определена поза доски")
        check_depth(rotation, translation)
        projected, jacobian = cv2.projectPoints(points, rotation, translation, matrix, distortion)
        yield (
            jacobian[:, :6],
            jacobian[:, 6:12] * scales,
            projected.ravel() - measured.ravel(),
            cv2.Rodrigues(rotation)[0][:, 2],
        )


def reference_metric(camera: Camera, boards: tuple[Grid, ...]) -> Array:
    """Формирует метрику по 23 опорным позам, без доступа к контрольным кадрам."""
    parity = np.repeat((BOARD_POINTS[:, 0] + BOARD_POINTS[:, 1]) % 2 == 0, 2)
    metric = np.zeros((6, 6))
    for pose, intrinsics, _, _ in derivatives(camera, boards):
        for training in (parity, ~parity):
            design = test_jacobian(pose, intrinsics, training)
            metric += design.T @ design
    return metric / (len(boards) * len(BOARD_POINTS))


def anchored(camera: Camera, metric: Array, boards: tuple[Grid, ...]) -> Transfer:
    """Сохраняет локальные уравнения досок в общей точке линеаризации."""
    information = []
    gradients = []
    normals = []
    for pose, intrinsics, residual, normal in derivatives(camera, boards):
        block, gradient = reduce_pose(pose, intrinsics, residual)
        information.append(block)
        gradients.append(gradient)
        normals.append(normal)
    return Transfer(
        np.stack(information),
        np.stack(gradients),
        metric,
        camera.train_rms_px**2 / 2,
        np.stack(normals),
    )
