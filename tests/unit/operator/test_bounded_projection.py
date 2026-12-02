"""Exact rows take priority; only their declared bands may relax an unavailable exact step."""

import numpy as np
import pytest

from optimi_lab import operator


def test_a_bound_forces_original_bands_without_changing_the_objective() -> None:
    # First row allows [0.25, 0.75], second [0.4, 0.6]; the box excludes their exact target 0.5.
    answer = operator.bounded_projection(
        np.eye(1),
        np.array([1.0]),
        rows=np.array([[1.0], [10.0]]),
        rhs=np.array([0.5, 5.0]),
        tolerance=np.array([0.25, 1.0]),
        lower=np.array([0.0]),
        upper=np.array([0.45]),
    )
    assert answer.feasible
    assert answer.x[0] == pytest.approx(0.4)


def test_a_feasible_exact_target_precedes_a_cheaper_band_edge() -> None:
    answer = operator.bounded_projection(
        np.eye(1),
        np.array([1.0]),
        rows=np.array([[1.0], [10.0]]),
        rhs=np.array([0.5, 5.0]),
        tolerance=np.array([0.25, 1.0]),
        lower=np.array([0.0]),
        upper=np.array([1.0]),
    )
    assert answer.feasible
    assert answer.x[0] == pytest.approx(0.5)


def test_nearby_incompatible_targets_do_not_skip_the_band_objective() -> None:
    # The phase-one solver may stop inside its own feasibility allowance, not the requested exact tolerance.
    answer = operator.bounded_projection(
        np.eye(1),
        np.array([1.0]),
        rows=np.ones((2, 1)),
        rhs=np.array([0.5, 0.500002]),
        tolerance=np.array([0.1, 0.1]),
        lower=np.zeros(1),
        upper=np.ones(1),
    )
    assert answer.feasible
    assert answer.x[0] == pytest.approx(0.400002, abs=1e-10)


@pytest.mark.parametrize(('slope', 'expected'), [(1.5, 1 / 1.5), (3.0, None)])
def test_affine_halfspace_stays_hard_when_targets_relax(slope: float, expected: float | None) -> None:
    answer = operator.bounded_projection(
        np.eye(1),
        np.array([-4.0]),
        rows=np.ones((2, 1)),
        rhs=np.array([0.0, 1.5]),
        tolerance=np.ones(2),
        lower=np.array([-2.0]),
        upper=np.array([2.0]),
        a_in=np.array([[slope]]),
        b_in=np.ones(1),
    )
    if expected is None:
        assert not answer.feasible
    else:
        assert answer.feasible
        assert answer.x[0] == pytest.approx(expected)
