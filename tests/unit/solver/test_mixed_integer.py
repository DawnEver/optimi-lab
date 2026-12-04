"""D128 mixed-integer linear programs: branch and bound with Gomory mixed-integer cuts.

Closed form: ``max y s.t. -x + y <= 1, 3x + 2y <= 12, 2x + 3y <= 12, x, y >= 0`` has its LP
vertex at ``(1.8, 2.8)`` and, over the integers, the value 2 (enumerated below on ``0..6``).
Random instances are checked against ``scipy.optimize.milp`` (HiGHS), TEST-ONLY.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint
from scipy.optimize import milp as highs_milp

from optimi_lab.solver import Halt, LinearProgram, branch_and_bound, milp
from optimi_lab.solver.linear_program import StandardForm
from optimi_lab.solver.simplex import Vertex, simplex

#: Agreement of the optimal value with enumeration / HiGHS, relative to ``1 + |value|`` (dimensionless).
VALUE_TOLERANCE = 1e-7

SMALL = LinearProgram([0.0, -1.0], a_ub=[[-1.0, 1.0], [3.0, 2.0], [2.0, 3.0]], b_ub=[1.0, 12.0, 12.0])


def enumerated_optimum(problem: LinearProgram, top: int) -> float:
    points = (np.array(p, dtype=float) for p in itertools.product(range(top + 1), repeat=problem.width))
    return min(float(problem.c @ p) for p in points if np.all(problem.a_ub @ p <= problem.b_ub + 1e-12))


@pytest.mark.parametrize('cut_rounds', [0, 5])
def test_d128_the_small_instance_matches_enumeration_with_or_without_cuts(cut_rounds: int) -> None:
    found = milp(SMALL, [True, True], cut_rounds=cut_rounds)
    assert found.halt is Halt.CONVERGED
    assert abs(found.value - enumerated_optimum(SMALL, 6)) <= VALUE_TOLERANCE
    assert found.bound == found.value
    assert np.allclose(found.x, np.round(found.x))


def test_d128_gomory_cuts_are_added_and_shrink_the_tree() -> None:
    with_cuts, without = milp(SMALL, [True, True]), milp(SMALL, [True, True], cut_rounds=0)
    assert 'cuts:gomory_mixed_integer:0' in without.evidence
    assert 'cuts:gomory_mixed_integer:0' not in with_cuts.evidence
    assert with_cuts.iterations <= without.iterations


@pytest.mark.parametrize('seed', range(8))
def test_d128_gate_random_mixed_integer_programs_agree_with_highs(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m = 6, 4
    a = rng.integers(-3, 6, size=(m, n)).astype(float)
    integrality = np.array([1, 1, 1, 1, 0, 0], dtype=bool)
    problem = LinearProgram(-rng.uniform(1, 5, n), a_ub=a, b_ub=rng.uniform(5, 20, m), hi=np.full(n, 4.0))
    reference = highs_milp(
        problem.c,
        integrality=integrality.astype(int),
        bounds=Bounds(problem.lo, problem.hi),
        constraints=LinearConstraint(a, -np.inf, problem.b_ub),
    )
    found = milp(problem, integrality)
    assert found.halt is Halt.CONVERGED
    assert abs(found.value - reference.fun) <= VALUE_TOLERANCE * (1 + abs(reference.fun))
    assert np.max(a @ found.x - problem.b_ub) <= 1e-7


def test_d128_an_integer_infeasible_program_is_named() -> None:
    # 2x = 1 with x integer: the LP relaxation is feasible, no integer point is.
    found = milp(LinearProgram([1.0], a_eq=[[2.0]], b_eq=[1.0], hi=[5.0]), [True])
    assert found.halt is Halt.INFEASIBLE


@pytest.mark.parametrize(('rhs', 'halt'), [(1.0, Halt.INFEASIBLE), (2.0, Halt.UNBOUNDED)])
def test_unbounded_relaxation_needs_integer_feasibility(rhs: float, halt: Halt) -> None:
    problem = LinearProgram([0.0, -1.0], a_eq=[[2.0, 0.0]], b_eq=[rhs], hi=[1.0, np.inf])
    found = milp(problem, [True, False], cut_rounds=0)
    assert found.halt is halt
    if halt is Halt.UNBOUNDED:
        assert np.array_equal(found.x, [1.0, 0.0])


def test_unbounded_relaxation_with_fractional_vertex_keeps_the_node_open_at_limit() -> None:
    problem = LinearProgram([0.0, -1.0], a_eq=[[2.0, 0.0]], b_eq=[1.0], hi=[1.0, np.inf])
    found = milp(problem, [True, False], cut_rounds=0, node_limit=1)
    assert found.halt is Halt.ITERATION_LIMIT
    assert found.bound == -np.inf


def test_integer_recession_direction_preserves_unboundedness() -> None:
    assert milp(LinearProgram([-1.0]), [True], cut_rounds=0).halt is Halt.UNBOUNDED


def test_nearly_integer_relaxation_cannot_round_into_an_infeasible_incumbent() -> None:
    problem = LinearProgram([-1.0], a_eq=[[2.0]], b_eq=[1.999999], hi=[1.0])
    assert milp(problem, [True], cut_rounds=0).halt is Halt.INFEASIBLE


def test_nearly_integer_witness_reoptimizes_the_continuous_variables() -> None:
    # y=x, x <= 0.9999995; the only feasible integer x is zero, which also requires y=0.
    problem = LinearProgram([0.0, -1.0], a_eq=[[1.0, -1.0]], b_eq=[0.0], a_ub=[[1.0, 0.0]], b_ub=[0.9999995])
    found = milp(problem, [True, False], cut_rounds=0)
    assert found.halt is Halt.CONVERGED
    np.testing.assert_array_equal(found.x, [0.0, 0.0])


@pytest.mark.parametrize(('cost', 'lo', 'hi', 'want'), [(-1, 0, 0.9999995, 0), (1, 0.0000005, 1, 1)])
def test_integrality_tolerance_does_not_expand_the_declared_bounds(cost: int, lo: float, hi: float, want: int) -> None:
    found = milp(LinearProgram([cost], lo=[lo], hi=[hi]), [True], cut_rounds=0)
    assert found.halt is Halt.CONVERGED
    np.testing.assert_array_equal(found.x, [want])


def test_unfinished_relaxation_is_not_an_infeasibility_certificate(monkeypatch: pytest.MonkeyPatch) -> None:
    def limited(form: StandardForm) -> Vertex:
        return simplex(form, max_iterations=0)

    monkeypatch.setattr(branch_and_bound, 'simplex', limited)
    problem = LinearProgram([0.0, -1.0], a_eq=[[1.0, 0.0]], b_eq=[1.0], hi=[1.0, np.inf])
    found = milp(problem, [True, False], cut_rounds=0)
    assert found.halt is Halt.ITERATION_LIMIT
    assert found.bound == -np.inf


def test_d128_a_node_limit_reports_the_open_bound_below_the_incumbent() -> None:
    rng = np.random.default_rng(5)
    a = rng.integers(1, 9, size=(1, 12)).astype(float)
    problem = LinearProgram(-rng.integers(1, 9, 12).astype(float), a_ub=a, b_ub=[float(a.sum()) / 2], hi=np.ones(12))
    found = milp(problem, np.ones(12, dtype=bool), cut_rounds=0, node_limit=10)
    assert found.halt is Halt.ITERATION_LIMIT
    assert found.bound < found.value
    assert milp(problem, np.ones(12, dtype=bool), cut_rounds=0).value == found.value  # closed: 25 nodes


def test_d128_planted_control_dropping_integrality_returns_the_fractional_lp_vertex() -> None:
    found = milp(SMALL, [False, False])
    assert abs(found.value + 2.8) <= VALUE_TOLERANCE


def test_gap_terminated_search_keeps_the_relaxation_bound() -> None:
    # The fixed witness is x=1, but the root LP allows x=1.0000005.
    problem = LinearProgram([-1.0], a_ub=[[1.0]], b_ub=[1.0000005], hi=[2.0])
    approximate = milp(problem, [True], cut_rounds=0, gap=1e-6)
    assert approximate.halt is Halt.CONVERGED
    assert approximate.iterations == 1
    assert approximate.value == -1.0
    assert approximate.bound == pytest.approx(-1.0000005, abs=1e-12, rel=0)
    exact = milp(problem, [True], cut_rounds=0, gap=0.0)
    assert exact.halt is Halt.CONVERGED
    assert exact.value == exact.bound == -1.0
