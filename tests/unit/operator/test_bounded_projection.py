"""Exact rows take priority; only their declared bands may relax an unavailable exact step."""

import numpy as np
import pytest

from optimi_lab import operator
from optimi_lab.core import Refusal
from optimi_lab.operator import projection
from optimi_lab.operator.qp import QPSolution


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


def test_failed_soft_lift_does_not_make_a_witnessed_exact_target_infeasible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def failed_lift(h, _g, *, a_in, b_in, x0, tolerance):
        # The exact rows are met and the slack is nonnegative and sufficient.
        assert h.shape == (2, 2)
        assert np.all(a_in @ x0 - b_in <= tolerance)
        calls.append(x0.copy())
        return QPSolution(x0, np.empty(0), np.zeros(len(b_in)), False, 0)

    monkeypatch.setattr(projection, 'active_set_qp', failed_lift)
    with pytest.raises(Refusal, match='soft.*feasible start.*atol='):
        operator.bounded_projection(
            np.eye(1),
            np.ones(1),
            rows=np.ones((1, 1)),
            rhs=np.zeros(1),
            tolerance=np.ones(1),
            lower=-np.ones(1),
            upper=np.ones(1),
            soft_a_in=np.ones((1, 1)),
            soft_b_in=-np.ones(1),
            soft_weights=np.ones(1),
        )
    assert len(calls) == 1


def test_soft_lift_cannot_relax_an_exact_target_after_losing_its_witness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def inaccurate_lift(h, _g, *, a_in, b_in, x0, tolerance):
        assert h.shape == (2, 2)
        assert np.all(a_in @ x0 - b_in <= tolerance)
        calls.append(x0.copy())
        # The slack is valid, but the alleged solution lost the exact x = 0 row.
        return QPSolution(np.array([0.5, 1.5]), np.empty(0), np.zeros(len(b_in)), True, 0)

    monkeypatch.setattr(projection, 'active_set_qp', inaccurate_lift)
    with pytest.raises(Refusal, match='soft.*original.*witness'):
        operator.bounded_projection(
            np.eye(1),
            np.ones(1),
            rows=np.ones((1, 1)),
            rhs=np.zeros(1),
            tolerance=np.ones(1),
            lower=-np.ones(1),
            upper=np.ones(1),
            soft_a_in=np.ones((1, 1)),
            soft_b_in=-np.ones(1),
            soft_weights=np.ones(1),
        )
    assert len(calls) == 1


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


def test_nonfinite_phase_one_witness_cannot_reach_soft_lift_or_band_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def bad_witness(h, _g, *, b_in, **_):
        calls.append(h.shape)
        return QPSolution(np.full(h.shape[0], np.nan), np.empty(0), np.zeros(len(b_in)), True, 0)

    monkeypatch.setattr(projection, 'active_set_qp', bad_witness)
    with pytest.raises(Refusal, match='phase-one witness.*finite.*inspect'):
        operator.bounded_projection(
            np.eye(1),
            np.zeros(1),
            rows=np.ones((1, 1)),
            rhs=np.array([0.75]),
            tolerance=np.array([0.25]),
            lower=np.zeros(1),
            upper=np.ones(1),
            soft_a_in=np.ones((1, 1)),
            soft_b_in=np.zeros(1),
            soft_weights=np.ones(1),
        )
    assert calls == [(1, 1)]


def test_real_phase_one_midpoint_is_not_an_original_band_witness() -> None:
    # Best possible residual is 1e-6, below Phase I's sqrt(atol) but not below atol.
    with pytest.raises(Refusal, match='original residual bands.*residual.*atol=1e-10'):
        operator.bounded_projection(
            np.eye(1),
            np.array([1.0]),
            rows=np.ones((2, 1)),
            rhs=np.array([0.5, 0.500002]),
            tolerance=np.zeros(2),
            lower=np.zeros(1),
            upper=np.ones(1),
            soft_a_in=np.ones((1, 1)),
            soft_b_in=np.zeros(1),
            soft_weights=np.ones(1),
        )


@pytest.mark.parametrize('slack', [-0.25, 0.25])
def test_soft_lift_refuses_an_allegedly_optimal_slack_that_prices_a_satisfied_row(
    monkeypatch: pytest.MonkeyPatch, slack: float
) -> None:
    def inaccurate_lift(h, _g, *, a_in, b_in, x0, tolerance):
        assert h.shape == (2, 2)
        x = np.array([0.0, slack])
        assert np.all(a_in @ x - b_in <= tolerance)
        assert np.array_equal(x0, [0.0, 0.0])
        return QPSolution(x, np.empty(0), np.zeros(len(b_in)), True, 0)

    monkeypatch.setattr(projection, 'active_set_qp', inaccurate_lift)
    with pytest.raises(Refusal, match='soft hinge slack.*price only the violation'):
        operator.bounded_projection(
            np.eye(1),
            np.zeros(1),
            rows=np.ones((1, 1)),
            rhs=np.zeros(1),
            tolerance=np.ones(1),
            lower=-np.ones(1),
            upper=np.ones(1),
            soft_a_in=np.ones((1, 1)),
            soft_b_in=np.ones(1),
            soft_weights=np.ones(1),
        )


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


def test_a_bar_qualified_step_retains_the_analytic_soft_hinge_tradeoff() -> None:
    # Predecessor EU-140: 2*x_scale lies outside the box as an exact target, but inside the original bar.
    x_scale = 2.0**-80
    bar = 1e-10
    answer = operator.bounded_projection(
        np.eye(2),
        np.array([-1.0, 0.0]),
        rows=np.array([[x_scale, 0.0]]),
        rhs=np.array([2 * x_scale]),
        tolerance=np.array([bar]),
        lower=np.array([-1.0, -1.0]),
        upper=np.array([1.0, 1.0]),
        soft_a_in=np.array([[1.0, 0.0]]),
        soft_b_in=np.zeros(1),
        soft_weights=np.array([1000.0]),
    )
    assert answer.feasible
    # On x > 0 the derivative is x - 1 + 1000*x. The optimum must not be 0 (a hard row) or 1 (no pricing).
    np.testing.assert_allclose(answer.x, [1.0 / 1001.0, 0.0], atol=1e-12, rtol=0.0)
    assert abs(x_scale * answer.x[0] - 2 * x_scale) <= bar
    assert answer.multipliers_in.shape == (6,)


@pytest.mark.parametrize(('hard_upper', 'expected'), [(0.6, 0.6), (0.4, None)])
def test_a_soft_hinge_cannot_buy_a_hard_halfspace_when_exact_targets_are_infeasible(
    hard_upper: float, expected: float | None
) -> None:
    # The target bands intersect at [0.5, 1]. Without the hard row, the hinge-priced optimum is 7.5/11 > 0.6.
    answer = operator.bounded_projection(
        np.eye(1),
        np.array([-2.0]),
        rows=np.ones((2, 1)),
        rhs=np.array([0.0, 1.5]),
        tolerance=np.ones(2),
        lower=np.array([-2.0]),
        upper=np.array([2.0]),
        a_in=np.ones((1, 1)),
        b_in=np.array([hard_upper]),
        soft_a_in=np.ones((1, 1)),
        soft_b_in=np.array([0.55]),
        soft_weights=np.array([10.0]),
    )
    if expected is None:
        assert not answer.feasible
    else:
        assert answer.feasible
        assert answer.x[0] == pytest.approx(expected, abs=1e-10)
        assert answer.multipliers_in.shape == (7,)
        assert answer.multipliers_in[2] > 0.0  # the original hard row still has its multiplier


def test_satisfied_and_zero_weight_soft_rows_do_not_price_the_step() -> None:
    answer = operator.bounded_projection(
        np.eye(1),
        np.array([0.75]),
        rows=np.empty((0, 1)),
        rhs=np.empty(0),
        tolerance=np.empty(0),
        lower=np.array([-1.0]),
        upper=np.array([1.0]),
        soft_a_in=np.array([[1.0], [-1.0]]),
        soft_b_in=np.zeros(2),
        soft_weights=np.array([1000.0, 0.0]),
    )
    assert answer.feasible
    assert answer.x[0] == pytest.approx(-0.75, abs=1e-10)


def test_a_constant_soft_penalty_cannot_change_or_refuse_the_minimizer() -> None:
    answer = operator.bounded_projection(
        np.eye(1),
        np.array([-0.25]),
        rows=np.empty((0, 1)),
        rhs=np.empty(0),
        tolerance=np.empty(0),
        lower=np.array([-1.0]),
        upper=np.array([1.0]),
        soft_a_in=np.zeros((1, 1)),
        soft_b_in=np.array([-1e200]),
        soft_weights=np.array([1.0]),
    )
    assert answer.feasible
    assert answer.x[0] == pytest.approx(0.25)


@pytest.mark.parametrize(('pull', 'expected'), [(0.0, 0.36), (-4.0, 0.46)])
@pytest.mark.parametrize('row_scale', [1.0, 8.0])
def test_a_soft_equality_prices_either_sign_without_moving_a_held_row(
    pull: float, expected: float, row_scale: float
) -> None:
    # Along y = 1 - x, the proximal derivative is 4*x + pull and the soft residual is 3*x - 1.2.
    # Price either sign with weight 4: the total derivative is 40*x + pull - 14.4.
    answer = operator.bounded_projection(
        np.array([[4.0, 1.0], [1.0, 2.0]]),
        np.array([pull, -1.0]),
        rows=np.ones((1, 2)),
        rhs=np.ones(1),
        tolerance=np.zeros(1),
        lower=np.zeros(2),
        upper=np.ones(2),
        soft_a_in=row_scale * np.array([[2.0, -1.0], [-2.0, 1.0]]),
        soft_b_in=row_scale * np.array([0.2, -0.2]),
        soft_weights=np.full(2, 4.0 / row_scale**2),
    )
    assert answer.feasible
    np.testing.assert_allclose(answer.x, [expected, 1.0 - expected], rtol=0.0, atol=1e-10)
    assert answer.multipliers_in.shape == (6,)


def test_a_large_soft_slack_cannot_make_a_feasible_hard_target_infeasible() -> None:
    # Feasibility requires x = 0.75 and slack = 7500. The slack size is not a physical violation.
    answer = operator.bounded_projection(
        np.eye(1),
        np.zeros(1),
        rows=np.ones((1, 1)),
        rhs=np.array([0.75]),
        tolerance=np.zeros(1),
        lower=np.zeros(1),
        upper=np.ones(1),
        soft_a_in=np.array([[1e4]]),
        soft_b_in=np.zeros(1),
        soft_weights=np.ones(1),
    )
    assert answer.feasible
    assert answer.x[0] == pytest.approx(0.75, abs=1e-10)


@pytest.mark.parametrize('scale', [1e-150, 1e7, 1e155])
def test_scaled_soft_row_keeps_a_nonbinary_analytic_optimum(scale: float) -> None:
    answer = operator.bounded_projection(
        np.eye(1),
        np.array([-1.0]),
        rows=np.empty((0, 1)),
        rhs=np.empty(0),
        tolerance=np.empty(0),
        lower=np.zeros(1),
        upper=np.ones(1),
        soft_a_in=np.array([[scale]]),
        soft_b_in=np.zeros(1),
        # Divide successively: scale**2 can overflow even though the weight and normalized price fit.
        soft_weights=np.array([(2.0 / scale) / scale]),
    )
    # With the hinge active the derivative is 3*x - 1, independently of the row units.
    assert answer.feasible
    assert answer.x[0] == pytest.approx(1.0 / 3.0, abs=1e-10)


def test_a_negative_soft_weight_is_refused_by_name() -> None:
    with pytest.raises(Refusal, match='soft weights must be finite and nonnegative'):
        operator.bounded_projection(
            np.eye(1),
            np.zeros(1),
            rows=np.empty((0, 1)),
            rhs=np.empty(0),
            tolerance=np.empty(0),
            lower=np.array([-1.0]),
            upper=np.array([1.0]),
            soft_a_in=np.ones((1, 1)),
            soft_b_in=np.zeros(1),
            soft_weights=np.array([-1.0]),
        )
