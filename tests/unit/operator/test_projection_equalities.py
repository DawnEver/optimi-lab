"""A projection removes dependent hard rows only if their right-hand sides agree."""

import numpy as np
import pytest

from optimi_lab.core.errors import Refusal
from optimi_lab.operator import active_set_qp, projection_equalities


def test_redundant_held_rows_preserve_the_affine_solution_set() -> None:
    rows, rhs = projection_equalities(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([0.25, 0.5]), atol=1e-10)
    assert rows.shape == (1, 2)
    np.testing.assert_allclose(rows @ np.array([1.25, -1.0]), rhs, atol=1e-10)
    np.testing.assert_allclose(rows @ np.array([1.0, -1.0]), [0.0], atol=1e-10)
    assert np.linalg.norm(rows[0]) == pytest.approx(1.0)


def test_contradictory_held_rows_are_not_silently_dropped() -> None:
    with pytest.raises(Refusal, match='hard QP equalities are inconsistent'):
        projection_equalities(np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([1.0, -1.0]), atol=1e-10)


def test_strong_objective_does_not_trade_a_redundant_winding_equality() -> None:
    original = np.array([[1.0, 1.0], [2.0, 2.0]])
    rows, rhs = projection_equalities(original, np.zeros(2), atol=1e-10)
    step = active_set_qp(
        np.eye(2), np.array([-1e6, 0.0]), a_eq=rows, b_eq=rhs, a_in=np.vstack([np.eye(2), -np.eye(2)]), b_in=np.ones(4)
    )
    assert step.feasible
    np.testing.assert_allclose(step.x, [1.0, -1.0], atol=1e-10, rtol=0)
    np.testing.assert_allclose(original @ step.x, [0.0, 0.0], atol=1e-10, rtol=0)


def test_independent_row_directions_survive_separate_changes_of_units() -> None:
    original = np.diag([2.0**80, 2.0**-80])
    target = np.array([0.0, 0.25])
    rows, rhs = projection_equalities(original, original @ target, atol=1e-10)
    assert rows.shape == (2, 2)
    np.testing.assert_allclose(rows.T @ rhs, target, atol=1e-12, rtol=0)
