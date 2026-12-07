"""Stable original member identities control staged-restoration allowances."""

import numpy as np
import pytest

from optimi_lab.core.errors import Refusal
from optimi_lab.operator.restoration import RestorationRows, _baseline_allowances, _restore_direction, _row_allowances


def test_original_shortfalls_follow_members_not_positions_or_a_group_representative():
    buffer = np.array([0.2, -0.1, 0.3])
    baseline = RestorationRows((('a',), ('b',), ('c',)), buffer, np.eye(3))
    held = _baseline_allowances(baseline)
    buffer[:] = 9.0
    trial = RestorationRows((('c',), ('a', 'b'), ('new',)), np.zeros(3), np.eye(3))
    np.testing.assert_array_equal(_row_allowances(trial, held), [0.3, 0.0, 0.0])
    reversed_group = RestorationRows((('b', 'a'), ('c',)), np.zeros(2), np.ones((2, 3)))
    np.testing.assert_array_equal(_row_allowances(reversed_group, held), [0.0, 0.3])


def test_a_physical_hard_row_never_inherits_nonzero_allowance():
    baseline = RestorationRows((('a',),), np.array([0.2]), np.ones((1, 1)))
    hard = RestorationRows((('a',),), np.array([0.1]), np.ones((1, 1)), hard=np.array([True]))
    np.testing.assert_array_equal(_row_allowances(hard, _baseline_allowances(baseline)), [0.0])


def test_restoration_rows_refuse_ambiguous_member_ownership_and_nonfinite_derivatives():
    with pytest.raises(Refusal, match='member.*once'):
        RestorationRows((('a',), ('a', 'b')), np.zeros(2), np.eye(2))
    with pytest.raises(Refusal, match='finite'):
        RestorationRows((('a',),), np.zeros(1), np.array([[np.nan]]))


def test_shared_qp_preserves_a_held_row_while_restoring_only_the_free_coordinate():
    # At (0,0), the held row x+y <= 0 and x fixed prevent the y >= 0.5 repair.
    rows = RestorationRows((('repair',), ('held',)), np.array([0.5, 0.0]), np.array([[0.0, -1.0], [1.0, 1.0]]))
    first = _restore_direction(rows, np.array([0.5, 0.0]), np.array([0.0, -1.0]), np.array([0.0, 1.0]))
    assert first is not None
    np.testing.assert_allclose(first, [0.0, 0.0], atol=1e-10)
    second = _restore_direction(rows, np.array([0.5, 0.0]), -np.ones(2), np.ones(2))
    assert second is not None
    np.testing.assert_allclose(second, [-0.5, 0.5], atol=1e-10)


def test_shared_qp_refuses_inconsistent_held_affine_equalities():
    rows = RestorationRows((('repair',),), np.array([0.5]), np.array([[-1.0]]))
    with pytest.raises(Refusal, match='hard QP equality witness'):
        _restore_direction(
            rows,
            np.array([0.5]),
            -np.ones(1),
            np.ones(1),
            equalities=(np.array([[1.0], [1.0]]), np.array([0.0, 0.1])),
        )
