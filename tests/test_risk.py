from itertools import combinations

import numpy as np
import pytest

from application.risk import auc
from domain.influence import Influence, reduce_pose, sample_subsets


@pytest.mark.parametrize("count", range(4, 12))
def test_sampling(count: int) -> None:
    """Сверяет выборку по рангам с полным перечислением, включая границы."""
    for lost in range(1, count - 2):
        expected = list(combinations(range(1, count + 1), lost))
        result = sample_subsets(count, lost, 1000, 123)
        assert sorted(result) == expected
        short = sample_subsets(count, lost, 7, 123)
        assert len(set(short)) == min(7, len(expected))
        assert short == sample_subsets(count, lost, 7, 123)


def test_auc() -> None:
    """Правильно обрабатывает равенство оценок и единственный класс."""
    events = np.array([True, False])
    assert auc(np.array([1.0, 0.0]), events) == 1
    assert auc(np.ones(2), events) == 0.5
    assert auc(np.ones(2), np.ones(2, dtype=bool)) is None


def test_projection() -> None:
    """Сверяет исключение позы с решением полной линейной задачи."""
    rng = np.random.default_rng(42)
    pose = rng.normal(size=(98, 6))
    intrinsics = rng.normal(size=(98, 6))
    residual = rng.normal(size=98)
    matrix, gradient = reduce_pose(pose, intrinsics, residual)
    full = np.linalg.lstsq(np.column_stack((pose, intrinsics)), residual, rcond=None)[0]
    np.testing.assert_allclose(np.linalg.solve(matrix, gradient), full[6:])


def test_joint_change() -> None:
    """Исключение пары меняет и градиент, и матрицу оставшихся досок."""
    blocks = np.tile(np.eye(6), (5, 1, 1))
    gradients = np.zeros((5, 6))
    gradients[:, 0] = [0.03, 0.03, -0.02, -0.02, -0.02]
    model = Influence(blocks, gradients, 80.0)
    assert model.predict((1, 2))[0] == pytest.approx(2)
    assert model.predict((1,))[0] == pytest.approx(0.75)
    for invalid in [(0,), (6,), (2, 2), (1, 2, 3)]:
        with pytest.raises(ValueError):
            model.predict(invalid)
    blocks[:, :, 5] = 0
    assert np.isinf(model.predict((1,))[0])
