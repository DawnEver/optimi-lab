"""A solver halt that certifies no value carries ``None``, never a NaN (AGENTS: a point that did not compute is never a number)."""

from __future__ import annotations

import numpy as np
import pytest

from optimi_lab.core import Refusal
from optimi_lab.solver import Halt, LinearProgram, Solution, StructuredSolution, lp, qp


def test_a_structured_solution_refuses_a_nan_value_or_bound() -> None:
    with pytest.raises(Refusal, match='None'):
        StructuredSolution(Halt.INFEASIBLE, np.zeros(1), float('nan'), 0)
    with pytest.raises(Refusal, match='None'):
        StructuredSolution(Halt.CONVERGED, np.zeros(1), 0.0, 0, bound=float('nan'))


def test_a_solution_refuses_a_nan_residual() -> None:
    with pytest.raises(Refusal, match='None'):
        Solution(Halt.UNEVALUABLE, np.zeros(1), None, 0, float('nan'))


def test_an_uncertified_halt_carries_none() -> None:
    found = qp(LinearProgram([0.0], a_ub=[[1.0], [-1.0]], b_ub=[1.0, -2.0], lo=[-np.inf]), np.eye(1))
    assert found.halt is Halt.INFEASIBLE and found.value is None and found.bound is None
    unbounded = lp(LinearProgram([-1.0], lo=[0.0]))
    assert unbounded.halt is Halt.UNBOUNDED and unbounded.value is None
