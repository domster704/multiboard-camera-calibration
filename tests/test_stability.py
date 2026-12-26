from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from application.stability import outcomes, ranking, summarize_pairs
from application.swap import select_swaps
from budget_check import stratified
from check_holdout import pooled
from domain.models import Frame, Group
from domain.transfer import Transfer
from domain.transfer import test_jacobian as adjusted_jacobian
from stability import ambiguity
from transfer import rank_choices


def test_symmetric_focus_change_and_failure() -> None:
    first = dict(fx="2000", fy="2000", status="ok", train_rms_px="0.301", rms="0.5")
    second = dict(first, fy="2200", train_rms_px="0.305", status="control_failed", rms="")
    assert ambiguity(first, second, 5) == ambiguity(second, first, 5)
    assert ambiguity(first, second, 5) == dict(divergent=True, hidden=True, strict=False)
    assert outcomes(second, first, 5) == dict(control=True, focus=True)
    assert not outcomes(dict(first, rms="0.75"), first, 5)["control"]
    assert np.isnan(ambiguity(first, dict(status="fit_failed"), 5)["hidden"])


def test_equal_frame_weights() -> None:
    rows = [dict(id=1, risk_before=1, risk_after=0)] * 5 + [dict(id=2, risk_before=0, risk_after=1)]
    report = summarize_pairs(rows, ["risk"], 10)[0]
    assert report["delta"] == 0
    assert report["frames"] == 2


def test_tied_scores_and_single_class() -> None:
    group = [dict(event=i < 2, score=0) for i in range(5)]
    report = ranking({(1, 2): group, (2, 2): group[:2]}, "event", ["score"], 10)[0]
    assert report["auc"] == 0.5
    assert report["precision20"] == 0.4
    assert report["groups"] == 1


def test_pose_compensation() -> None:
    pose = np.arange(8, dtype=float).reshape(4, 2)
    intrinsics = pose @ np.array([[2.0], [-1.0]])
    mask = np.array([True, False, True, False])
    np.testing.assert_allclose(adjusted_jacobian(pose, intrinsics, mask), 0, atol=1e-12)


def test_linearized_transfer() -> None:
    normals = np.array([[0, 0, 1], [0, 0, -1], [0, 0, 1], [1, 0, 0]])
    model = Transfer(np.stack([np.eye(6)] * 4), np.ones((4, 6)), np.eye(6), 0.5, normals)
    assert model.angle((4,)) == 0
    assert model.angle(()) == 90
    assert model.scores((4,))["transfer"] == pytest.approx(7)
    assert [row["priority"] for row in rank_choices(model, 1, [(1,), (4,)], 30)] == [0.5, 0.5]
    for invalid in [(0,), (5,), (1, 1), (1, 2)]:
        with pytest.raises(ValueError):
            model.scores(invalid)


def test_swap_preserves_count_and_core() -> None:
    grid = ((1.0, 1.0), (2.0, 2.0), (2.0, 1.0), (1.0, 2.0))
    frame = Frame(17, Group.DROPOUT, Path("unused"), (grid,) * 5)
    scores = [
        dict(id="17", removed=f"{left} {right}", angle="0" if right == 5 else "90", full_angle="90")
        for left, right in combinations(range(1, 6), 2)
    ]
    pairs = select_swaps({17: frame}, scores, 30)
    assert len(pairs) == 4
    for pair in pairs:
        replacement = set(pair["replacement"].split())
        control = set(pair["control"].split())
        assert len(replacement) == len(control) == 2
        assert len(replacement & control) == 1
        assert "5" in control and "5" not in replacement
        assert pair["difference"] == 0


def test_full_budget_and_invalid_control() -> None:
    labels = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        stratified(labels, labels, 4, np.random.default_rng(42)), labels.mean(axis=1)
    )
    assert pooled((3.0, float("inf"), 4.0), 1) == pytest.approx(np.sqrt(12.5))
