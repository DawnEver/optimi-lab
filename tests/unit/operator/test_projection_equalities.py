"""A projection removes dependent hard rows only if their right-hand sides agree."""

import numpy as np
import pytest

from optimi_lab.core.errors import Refusal
from optimi_lab.operator import projection_equalities


def test_redundant_held_rows_preserve_the_affine_solution_set() -> None:
    rows, rhs = projection_equalities(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([0.25, 0.5]), atol=1e-10)
    assert rows.shape == (1, 2)
    np.testing.assert_allclose(rows @ np.array([1.25, -1.0]), rhs, atol=1e-10)
    np.testing.assert_allclose(rows @ np.array([1.0, -1.0]), [0.0], atol=1e-10)
    assert np.linalg.norm(rows[0]) == pytest.approx(1.0)


def test_contradictory_held_rows_are_not_silently_dropped() -> None:
    with pytest.raises(Refusal, match='hard QP equalities are inconsistent'):
        projection_equalities(np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([1.0, -1.0]), atol=1e-10)
