"""Ordered restoration trials are accepted against actual named bounds."""

import numpy as np
import pytest

from optimi_lab.core.errors import Refusal
from optimi_lab.operator.restoration import ProjectionStop, RestorationRows, staged_projection


def test_restoration_advances_from_a_blocked_subset_to_the_wider_stage():
    def rows(x):
        return RestorationRows((('repair',), ('held',)), np.array([0.5 - x[1], x.sum()]), np.array([[0, -1], [1, 1]]))

    found = staged_projection(rows, np.zeros(2), -np.ones(2), np.ones(2), stages=((1,), (0, 1)))
    assert found.stop is ProjectionStop.FEASIBLE
    np.testing.assert_allclose(found.x, [-0.5, 0.5], atol=1e-10)


def test_actual_nonlinear_trial_can_lose_a_soft_row_but_not_a_physical_hard_row():
    # The immutable baseline lies outside the move box and grants B a shortfall of 0.04.
    # From zero, the linear model holds B at zero; its actual residual is quadratic.
    def rows(x, hard=False):
        return RestorationRows(
            (('a',), ('b',)),
            np.array([0.5 - x[0], 0.04 * x[0] ** 2]),
            np.array([[-1.0], [0.08 * x[0]]]),
            hard=np.array([False, hard]),
        )

    limits = (np.zeros(1), np.ones(1))
    baseline = np.array([-1.0])
    soft = staged_projection(rows, np.zeros(1), *limits, stages=((0,),), baseline=baseline, max_steps=1)
    assert soft.stop is ProjectionStop.CAPPED
    np.testing.assert_allclose(soft.x, [0.5], atol=1e-10)
    hard = staged_projection(
        lambda x: rows(x, hard=True),
        np.zeros(1),
        *limits,
        stages=((0,),),
        baseline=baseline,
        max_steps=1,
        max_backtracks=2,
    )
    assert hard.stop is ProjectionStop.STALLED
    np.testing.assert_array_equal(hard.x, [0.0])


def test_deadline_is_not_feasibility_or_the_iteration_cap():
    def never_rows(_x):
        pytest.fail('an expired deadline must not evaluate constraints')

    found = staged_projection(never_rows, np.zeros(1), -np.ones(1), np.ones(1), stages=((0,),), seconds=0)
    assert found.stop is ProjectionStop.DEADLINE
    assert found.steps == 0


def test_objective_only_sees_feasible_points_and_held_affine_rows_do_not_move():
    seen = []

    def rows(x):
        return RestorationRows((('min-x',),), np.array([0.25 - x[0]]), np.array([[-1.0, 0.0]]))

    def objective(x):
        assert x[0] >= 0.25 - 1e-10
        assert abs(x.sum()) <= 1e-10
        seen.append(x.copy())
        target = np.array([0.75, -0.75])
        delta = x - target
        return float(delta @ delta), 2 * delta, 2 * np.eye(2)

    found = staged_projection(
        rows,
        np.zeros(2),
        -np.ones(2),
        np.ones(2),
        stages=(
            (0,),
            (0, 1),
        ),
        equalities=(np.ones((1, 2)), np.zeros(1)),
        objective=objective,
    )
    assert found.stop is ProjectionStop.STATIONARY
    assert seen
    np.testing.assert_allclose(seen[0], [0.25, -0.25], atol=1e-10)
    np.testing.assert_allclose(found.x, [0.75, -0.75], atol=1e-10)


@pytest.mark.parametrize('curvature', [1e-200, 1.0, 1e200])
def test_an_indefinite_objective_model_is_refused_without_a_second_optimizer(curvature):
    def rows(_x):
        return RestorationRows((), np.empty(0), np.empty((0, 1)))

    def objective(_x):
        return 0.0, np.zeros(1), -curvature * np.eye(1)

    with pytest.raises(Refusal, match='positive semidefinite'):
        staged_projection(rows, np.zeros(1), -np.ones(1), np.ones(1), stages=((0,),), objective=objective)


def test_finite_positive_definite_curvature_needs_no_overflowing_ridge():
    curvature = np.finfo(float).max

    def rows(_x):
        return RestorationRows((), np.empty(0), np.empty((0, 1)))

    def objective(x):
        distance = x - 0.25
        return curvature * (0.5 * distance[0] ** 2), curvature * distance, np.array([[curvature]])

    with np.errstate(over='raise'):
        found = staged_projection(rows, np.zeros(1), -np.ones(1), np.ones(1), stages=((0,),), objective=objective)
    assert found.stop is ProjectionStop.STATIONARY
    np.testing.assert_allclose(found.x, [0.25], atol=1e-12)


def test_second_order_correction_accepts_a_curved_boundary_trial_before_objective_evaluation():
    def rows(x):
        return RestorationRows((('circle',),), np.array([x @ x - 1.0]), np.array([2.0 * x]), hard=np.array([True]))

    def objective(x):
        assert x @ x <= 1.0 + 1e-10
        return -float(x[1]), np.array([0.0, -1.0]), np.eye(2)

    bounds = (-2 * np.ones(2), 2 * np.ones(2))
    start = np.array([1.0, 0.0])
    options = {'stages': ((0, 1),), 'radius': 1 / 32, 'objective': objective, 'max_steps': 1, 'max_backtracks': 0}
    uncorrected = staged_projection(rows, start, *bounds, **options, max_corrections=0)
    assert uncorrected.stop is ProjectionStop.STALLED
    np.testing.assert_array_equal(uncorrected.x, start)
    corrected = staged_projection(rows, start, *bounds, **options)
    assert corrected.stop is ProjectionStop.CAPPED
    assert corrected.x[0] < start[0]
    assert corrected.x[1] > start[1]
    assert corrected.x @ corrected.x <= 1.0 + 1e-10


def test_a_later_subset_move_invalidates_stationarity_of_earlier_coordinates():
    def rows(_x):
        return RestorationRows((), np.empty(0), np.empty((0, 2)))

    def objective(x):
        delta, y = x[0] - x[1], x[1] - 1.0
        return delta**2 + y**2, np.array([2 * delta, 2 * (y - delta)]), np.array([[2.0, -2.0], [-2.0, 4.0]])

    bounds = (-2 * np.ones(2), 2 * np.ones(2))
    partial = staged_projection(rows, np.zeros(2), *bounds, stages=((0,), (1,)), objective=objective)
    assert partial.stop is ProjectionStop.STALLED
    np.testing.assert_allclose(partial.x, [0.0, 0.5], atol=1e-10)
    joint = staged_projection(rows, np.zeros(2), *bounds, stages=((0,), (1,), (0, 1)), objective=objective)
    assert joint.stop is ProjectionStop.STATIONARY
    np.testing.assert_allclose(joint.x, [1.0, 1.0], atol=1e-10)


def test_normalization_is_measured_and_cannot_write_an_inactive_coordinate():
    seen = []

    def rows(x):
        seen.append(x.copy())
        return RestorationRows((('min-x',),), np.array([0.5 - x[0]]), np.array([[-1.0, 0.0]]))

    def admit_normalized_x(x):
        x[0] += 0.1
        return x

    start = np.zeros(2)
    bounds = (-np.ones(2), np.ones(2))
    found = staged_projection(rows, start, *bounds, stages=((0,),), normalize=admit_normalized_x)
    assert found.stop is ProjectionStop.FEASIBLE
    np.testing.assert_allclose(found.x, [0.6, 0.0], atol=1e-10)
    np.testing.assert_array_equal(start, [0.0, 0.0])

    seen.clear()
    inactive_move = np.array([0.0, 0.1])
    rejected = staged_projection(
        rows, start, *bounds, stages=((0,),), normalize=lambda x: x + inactive_move, max_backtracks=0
    )
    assert rejected.stop is ProjectionStop.STALLED
    np.testing.assert_array_equal(seen, [[0.0, 0.0]])


def test_objective_with_explicit_shortfall_is_opt_in_and_never_marks_the_result_feasible():
    seen = []

    def rows(x):
        return RestorationRows((('unreachable',), ('held',)), np.array([0.5, x[0] - 0.25]), np.array([[0.0], [1.0]]))

    def objective(x):
        seen.append(float(x[0]))
        assert x[0] <= 0.25 + 1e-10
        delta = x[0] - 0.75
        return float(delta**2), np.array([2 * delta]), np.array([[2.0]])

    args = (rows, np.zeros(1), -np.ones(1), np.ones(1))
    ordinary = staged_projection(*args, stages=((0,),), objective=objective)
    assert ordinary.stop is ProjectionStop.STALLED
    assert not seen
    compromise = staged_projection(*args, stages=((0,),), objective=objective, objective_on_shortfall=True)
    assert compromise.stop is ProjectionStop.SHORTFALL_STATIONARY
    assert seen
    np.testing.assert_allclose(compromise.x, [0.25], atol=1e-10)
