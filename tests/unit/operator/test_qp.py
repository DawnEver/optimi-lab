"""D31: the active-set QP and the bound QP, judged against scipy.optimize (a REFERENCE ORACLE, tests only).

Every comparison goes through :func:`agrees`, and the planted control calls the same function on a
displaced answer: a check that cannot fail on a wrong point is no evidence about a right one.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from optimi_lab.core.errors import Refusal
from optimi_lab.operator import active_set_qp, bound_qp, qp

#: Agreement in the variables' own (dimensionless, unit-cube-like) scale.
TOLERANCE = 1e-6


def agrees(found: np.ndarray, reference: np.ndarray, tolerance: float = TOLERANCE) -> bool:
    """Pointwise agreement within *tolerance* -- the one check every comparison here uses."""
    return bool(np.max(np.abs(np.asarray(found) - np.asarray(reference))) <= tolerance)


def _convex(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    m = rng.normal(size=(n, n))
    return m @ m.T + n * np.eye(n), rng.normal(size=n)


def _reference(h, g, *, a_eq=None, b_eq=None, a_in=None, b_in=None, lo=None, hi=None) -> np.ndarray:
    constraints = []
    if a_eq is not None and len(a_eq):
        constraints.append({'type': 'eq', 'fun': lambda x: a_eq @ x - b_eq, 'jac': lambda _: a_eq})
    if a_in is not None and len(a_in):
        constraints.append({'type': 'ineq', 'fun': lambda x: b_in - a_in @ x, 'jac': lambda _: -a_in})
    bounds = None if lo is None else list(zip(lo, hi, strict=True))
    found = minimize(
        lambda x: 0.5 * x @ h @ x + g @ x,
        np.zeros(g.size) if lo is None else 0.5 * (lo + hi),
        jac=lambda x: h @ x + g,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'ftol': 1e-14, 'maxiter': 500},
    )
    assert found.success, found.message
    return found.x


@pytest.mark.parametrize('seed', range(8))
def test_d31_active_set_qp_agrees_with_slsqp_on_random_convex_qps(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 5
    h, g = _convex(rng, n)
    a_eq, b_eq = rng.normal(size=(1, n)), rng.normal(size=1)
    a_in, b_in = rng.normal(size=(4, n)), rng.uniform(0.1, 1.0, size=4)
    found = active_set_qp(h, g, a_eq=a_eq, b_eq=b_eq, a_in=a_in, b_in=b_in)
    assert found.feasible
    assert agrees(found.x, _reference(h, g, a_eq=a_eq, b_eq=b_eq, a_in=a_in, b_in=b_in))
    stationarity = h @ found.x + g + a_eq.T @ found.multipliers_eq + a_in.T @ found.multipliers_in
    assert np.max(np.abs(stationarity)) <= 1e-9
    assert np.all(found.multipliers_in >= -1e-12)
    assert np.max(np.abs(found.multipliers_in * (a_in @ found.x - b_in))) <= 1e-9


def test_d31_active_set_qp_starts_from_an_infeasible_point() -> None:
    h, g = np.eye(2), np.zeros(2)
    a_in, b_in = np.array([[-1.0, 0.0], [0.0, -1.0]]), np.array([-1.0, -2.0])  # x >= 1, y >= 2
    found = active_set_qp(h, g, a_in=a_in, b_in=b_in, x0=np.zeros(2))
    assert found.feasible and agrees(found.x, np.array([1.0, 2.0]))
    assert agrees(found.multipliers_in, np.array([1.0, 2.0]))


def test_d31_an_infeasible_qp_reports_its_least_violating_point_not_a_solution() -> None:
    a_in, b_in = np.array([[1.0], [-1.0]]), np.array([0.0, -1.0])  # x <= 0 and x >= 1
    found = active_set_qp(np.eye(1), np.zeros(1), a_in=a_in, b_in=b_in)
    assert not found.feasible
    assert 0.0 <= found.x[0] <= 1.0


def test_phase_one_does_not_certify_residuals_between_tolerance_and_its_square_root() -> None:
    a_in, b_in = np.array([[1.0], [-1.0]]), np.array([0.0, -1e-6])
    found = active_set_qp(np.eye(1), np.zeros(1), a_in=a_in, b_in=b_in, tolerance=1e-10)
    assert not found.feasible
    assert 0.0 <= found.x[0] <= 1e-6


@pytest.mark.parametrize('tolerance', [np.nan, np.inf, -1.0])
def test_active_set_qp_refuses_an_invalid_residual_tolerance(tolerance: float) -> None:
    with pytest.raises(Refusal, match='tolerance must be finite and nonnegative'):
        active_set_qp(np.eye(1), np.array([-1.0]), tolerance=tolerance)


def test_active_set_qp_refuses_a_nonfinite_start_instead_of_reporting_no_witness() -> None:
    with pytest.raises(Refusal, match='initial point must be a finite vector'):
        active_set_qp(np.eye(1), np.zeros(1), x0=np.array([np.nan]))


def test_active_set_qp_refuses_a_nonfinite_rhs_instead_of_reporting_no_witness() -> None:
    with pytest.raises(Refusal, match='inequality right-hand side must be finite'):
        active_set_qp(np.eye(1), np.zeros(1), a_in=np.eye(1), b_in=np.array([np.inf]))


def test_phase_one_does_not_prefer_slack_to_reaching_a_far_feasible_bound() -> None:
    found = active_set_qp(np.eye(1), np.zeros(1), a_in=np.array([[-1.0]]), b_in=np.array([-2e6]), x0=np.zeros(1))
    assert found.feasible
    np.testing.assert_array_equal(found.x, [2e6])


def test_phase_one_recovers_a_boundary_one_float_below_the_feasible_side(monkeypatch: pytest.MonkeyPatch) -> None:
    working_set = qp._working_set
    bound = 2e6

    def rounded(*args, **kwargs):
        point, dual_eq, dual_in, iterations = working_set(*args, **kwargs)
        if point.size == 2:  # Phase I includes the slack variable; phase II remains unmodified.
            point[0] = np.nextafter(bound, -np.inf)
        return point, dual_eq, dual_in, iterations

    monkeypatch.setattr(qp, '_working_set', rounded)
    found = active_set_qp(np.eye(1), np.zeros(1), a_in=np.array([[-1.0]]), b_in=np.array([-bound]))
    assert found.feasible
    np.testing.assert_array_equal(found.x, [bound])


def test_d31_a_rank_deficient_equality_set_is_refused() -> None:
    with pytest.raises(Refusal, match='rank'):
        active_set_qp(np.eye(2), np.zeros(2), a_eq=np.ones((2, 2)), b_eq=np.ones(2))


@pytest.mark.parametrize('seed', range(8))
def test_d31_bound_qp_agrees_with_slsqp(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    n = 6
    h, g = _convex(rng, n)
    g = 5 * g  # push the unconstrained minimizer outside the box so bounds bind
    lo, hi = -np.ones(n), np.ones(n)
    found = bound_qp(h, g, lo, hi)
    assert agrees(found.x, _reference(h, g, lo=lo, hi=hi))
    assert np.all(found.x >= lo) and np.all(found.x <= hi)


def test_bound_qp_default_seed_supports_unbounded_and_one_sided_coordinates() -> None:
    lo = np.array([-np.inf, 1.0, -np.inf, -3.0])
    hi = np.array([np.inf, np.inf, -1.0, 3.0])
    g = np.array([-2.0, 1.0, -1.0, 1.0])
    expected = [2.0, 1.0, -1.0, -1.0]
    explicit = bound_qp(np.eye(4), g, lo, hi, x0=np.array([0.0, 1.0, -1.0, 0.0]))
    np.testing.assert_allclose(explicit.x, expected)
    found = bound_qp(np.eye(4), g, lo, hi)
    assert found.feasible
    np.testing.assert_allclose(found.x, expected)
    np.testing.assert_allclose(found.multipliers_in, explicit.multipliers_in)


def test_d31_bound_qp_refuses_an_indefinite_model() -> None:
    with pytest.raises(Refusal, match='positive definite'):
        bound_qp(np.diag([1.0, -1.0]), np.ones(2), -np.ones(2), np.ones(2))


def test_d31_planted_control_a_displaced_answer_disagrees() -> None:
    h, g = _convex(np.random.default_rng(0), 3)
    reference = _reference(h, g, lo=-np.ones(3), hi=np.ones(3))
    assert agrees(bound_qp(h, g, -np.ones(3), np.ones(3)).x, reference)
    assert not agrees(reference + 10 * TOLERANCE, reference)


# A degenerate vertex: a box bound and a linearized constraint with a (near-)parallel gradient are active
# together at the start -- the shape an SQP refine meets when its start sits on a box bound where a
# manufacturing floor on the same quantity is also active. The optimum is the target clipped to the box.
_TARGET = np.array([-1.0, 0.7, 0.3, -0.5])
_BOX = np.vstack([-np.eye(4), np.eye(4)])
_BOX_B = np.concatenate([np.zeros(4), np.ones(4)])


@pytest.mark.parametrize(
    'extra',
    [
        np.array([[-1.0, 0.0, 0.0, 0.0]]),
        np.array([[-1.0, 1e-9, 0.0, 0.0]]),
        np.array([[-1.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]]),
        np.array([[-1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0]]),
        np.array([[-1.0, -1e-9, 0.0, 0.0], [-1.0, 1e-9, 0.0, 0.0], [-3.0, 0.0, 1e-9, 1e-9]]),
    ],
    ids=['parallel', 'near-parallel', 'scaled-duplicates', 'duplicates-and-a-second-bound', 'near-duplicates'],
)
def test_d31_a_degenerate_vertex_settles_on_the_optimum(extra: np.ndarray) -> None:
    a_in = np.vstack([_BOX, extra])
    b_in = np.concatenate([_BOX_B, np.zeros(extra.shape[0])])
    h, g = 2.0 * np.eye(4), -2.0 * _TARGET
    found = active_set_qp(h, g, a_in=a_in, b_in=b_in, x0=np.zeros(4))
    assert found.feasible
    assert agrees(found.x, np.clip(_TARGET, 0.0, 1.0))
    assert np.max(a_in @ found.x - b_in) <= 1e-10
    assert float(np.min(found.multipliers_in)) >= 0.0
    assert agrees(h @ found.x + g + a_in.T @ found.multipliers_in, np.zeros(4))


def test_d31_planted_control_a_non_degenerate_vertex_settles_unchanged() -> None:
    h, g = 2.0 * np.eye(4), -2.0 * _TARGET
    found = active_set_qp(h, g, a_in=_BOX, b_in=_BOX_B, x0=np.zeros(4))
    assert agrees(found.x, np.clip(_TARGET, 0.0, 1.0))
    assert not agrees(found.x + 1e-3, np.clip(_TARGET, 0.0, 1.0))
