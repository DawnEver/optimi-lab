"""Ordered restoration trials are accepted against actual named bounds."""

import numpy as np
import pytest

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
