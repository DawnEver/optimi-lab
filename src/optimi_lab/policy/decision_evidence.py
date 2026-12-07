"""The evidence a model strategy reads: solved rows as append-only text blocks, and the problem's goals.

Shared by :mod:`~optimi_lab.policy.decision` (route) and :mod:`~optimi_lab.policy.decision_variation`.
"""

from __future__ import annotations

from collections.abc import Sequence

from lab_commons.outcomes import Status

from optimi_lab.oracle import Result
from optimi_lab.problem import BlackBox, Problem

__all__ = ['CHUNK', 'EvidenceLog', 'evidence', 'goals', 'number']

#: The evidence is APPEND-ONLY so a request's head is a reusable prefix (a vendor's prompt cache bills a
#: repeated prefix at a fraction of the fresh rate). Bounded in ANCHORED chunks: past two chunks the window
#: drops whole chunks from its head, so the text before the newest row changes at most once per ``CHUNK``
#: rows. MEASURED 2026-10-14: a sliding last-40 window changed the text ~200 tokens in, on every call.
CHUNK = 128


def number(value: float) -> str:
    return f'{value:.6g}'


def _solved(results: Sequence[Result]) -> list[Result]:
    return [r for r in results if r.cell.status is Status.OK and r.cell.values]


def _window_start(solved: int, chunk: int) -> int:
    return max(0, (solved - 1) // chunk - 1) * chunk


def _header(start: int) -> str:
    return f'Solved design points from #{start + 1}, oldest first:' if start else 'Solved design points, oldest first:'


def _feasibility(problem: Problem, row: Result) -> str:
    """`` -- feasible`` or `` -- INFEASIBLE (violation, each broken bound)``; empty when unconstrained."""
    if not problem.constraints:
        return ''
    violation = row.violation(problem)
    if violation <= 0.0:
        return ' -- feasible'
    broken = ', '.join(
        f'{c.name} read {number(row.cell.values[c.output])}'
        for c in problem.constraints
        if isinstance(c, BlackBox) and c.violation(row.cell.values[c.output]) > 0.0
    )
    return f' -- INFEASIBLE (violation {violation:.3g}: {broken})'


def _line(problem: Problem, row: Result) -> str:
    point = ', '.join(
        f'{name}={number(float(row.action.design[name]))}' for name in problem.space.names if name in row.action.design
    )
    values = ', '.join(
        f'{o.name}={number(row.cell.values[o.name])}' if o.name in row.cell.values else f'{o.name}=n/a'
        for o in problem.objectives
    )
    leg = f' [{row.action.fidelity}]' if row.action.fidelity is not None else ''
    return f'- {point} -> {values}{leg}{_feasibility(problem, row)}'


def evidence(problem: Problem, results: Sequence[Result], *, chunk: int = CHUNK) -> str:
    """The solved rows as text, oldest first and append-only (:data:`CHUNK`): coordinates, each objective,
    the fidelity a row was solved at, and under constraints whether it is feasible and which bound it broke.
    """
    solved = _solved(results)
    if not solved:
        return 'No design point has been solved yet.'
    start = _window_start(len(solved), chunk)
    return '\n'.join([_header(start), *(_line(problem, row) for row in solved[start:])])


class EvidenceLog:
    """The evidence as context BLOCKS that only append across one run's calls.

    MEASURED 2026-10-16 (Haiku, anthropic wire): ``cached_tokens`` was 0 on ~100 calls -- a prompt cache
    matches a BLOCK-ALIGNED byte-identical prefix, and the evidence was one block rewritten every call. Each
    call's newly solved rows become one block, written once and resent verbatim; the window snaps DOWN to a
    block edge, so it rewrites the head at most once per :data:`CHUNK` rows.
    """

    def __init__(self, problem: Problem, chunk: int = CHUNK) -> None:
        self._problem, self._chunk = problem, chunk
        self._blocks: list[tuple[int, str]] = []
        self._covered = 0

    def __call__(self, results: Sequence[Result]) -> tuple[str, ...]:
        solved = _solved(results)
        if not solved:
            return ('No design point has been solved yet.',)
        if len(solved) > self._covered:
            fresh = solved[self._covered :]
            self._blocks.append((self._covered, '\n'.join(_line(self._problem, row) for row in fresh)))
            self._covered = len(solved)
        start = _window_start(len(solved), self._chunk)
        first = max(i for i, (begin, _) in enumerate(self._blocks) if begin <= start)
        return (_header(self._blocks[first][0]), *(text for _, text in self._blocks[first:]))


def goals(problem: Problem) -> str:
    goals = 'Objectives: ' + ', '.join(f'{o.name} ({o.sense.value})' for o in problem.objectives) + '.'
    if problem.constraints:
        bounds = ', '.join(c.name for c in problem.constraints)
        goals += f' Constraints: {bounds} (SI units); any feasible design beats every infeasible one.'
    return goals
