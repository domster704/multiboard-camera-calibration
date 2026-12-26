import numpy as np
import pytest

from check_refined import compare_pairs, neighbors
from domain.transfer import Transfer
from transfer import rank_scores


def test_center_is_fixed_before_inversion() -> None:
    information = np.eye(6)
    information[0, 2] = information[2, 0] = 0.8
    gradient = np.array([1.0, 0.0, 100.0, 200.0, 2.0, 0.0])
    model = Transfer(
        np.stack([information] * 3), np.stack([gradient] * 3), np.eye(6), 1.0, np.eye(3)
    )
    scores = model.fixed_center().scores(())
    assert scores["bias"] == pytest.approx(5.0)
    assert scores["variance"] == pytest.approx(4 / 3)
    assert model.scores(())["bias"] > 100


def test_swap_ties_and_direction() -> None:
    first = dict(
        id=1, full_angle=60, anchor_det=1, transfer=2, center_bias=1, center_variance=3, bad=True
    )
    second = dict(first, anchor_det=0, transfer=1, center_bias=2, center_variance=1, bad=False)
    rank_scores([first, second], 30, refined=True)
    result = compare_pairs([(second, first), (first, first)], "bad", ["priority", "refined"], 42)
    assert result[0]["correct"] == 1
    assert result[1]["ties"] == 1
    assert result[1]["pair_mean"] == 0.5
    first["full_angle"] = second["full_angle"] = 0
    rank_scores([first, second], 30, refined=True)
    assert first["refined"] == 1
    assert second["refined"] == 0


def test_neighbors_only_one_swap() -> None:
    group = [dict(removed=removed, regime="parallel") for removed in ("1 2", "1 3", "4 5")]
    group.append(dict(removed="1 4", regime="collapse"))
    assert list(neighbors({(7, 2): group})) == [(group[0], group[1])]
