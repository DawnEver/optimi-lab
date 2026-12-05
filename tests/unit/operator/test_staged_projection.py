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


def test_an_indefinite_objective_model_is_refused_without_a_second_optimizer():
    def rows(_x):
        return RestorationRows((), np.empty(0), np.empty((0, 1)))

    def objective(_x):
        return 0.0, np.zeros(1), -np.eye(1)

    with pytest.raises(Refusal, match='positive semidefinite'):
        staged_projection(rows, np.zeros(1), -np.ones(1), np.ones(1), stages=((0,),), objective=objective)
