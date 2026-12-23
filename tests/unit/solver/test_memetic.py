"""A global search hands its best designs to a gradient method: ``memetic`` (population -> local refinement).

The function has two basins; the shallow one holds the center of the box, where a gradient method started
at the default ``0.5`` settles. The global stage finds the deep basin, the refinement lands on its minimum
to the method's tolerance -- which neither stage reaches alone within the same budget.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest
from lab_commons.outcomes import Cell, Record, Status

from optimi_lab.core import SampleSpec
from optimi_lab.core.errors import Refusal
from optimi_lab.oracle import Action, Capability, Information, Result, from_function
from optimi_lab.problem import Objective, Problem, Real, Space
from optimi_lab.run import Budget, run
from optimi_lab.solver import GradientSolver, build_solver, ga, memetic

SPACE = Space((Real('x', -2.0, 2.0),))
PROBLEM = Problem(SPACE, (Objective('f'),))
DEEP = -1.5  # the global minimizer: f = (x + 1.5)^2 (x - 1)^2 - 0.5 exp(-(x + 1.5)^2)


def _f(x: float) -> float:
    return (x - DEEP) ** 2 * (x - 1.0) ** 2 - 0.5 * np.exp(-((x - DEEP) ** 2))


def _df(x: float) -> float:
    return 2 * (x - DEEP) * (x - 1.0) ** 2 + 2 * (x - 1.0) * (x - DEEP) ** 2 + (x - DEEP) * np.exp(-((x - DEEP) ** 2))


def _oracle():
    def evaluate(action: Action) -> Result:
        x = float(action.design['x'])
        cell = Cell(Status.OK, values={'f': _f(x)})
        if Information.VJP not in action.want:
            return Result(action, cell)
        return Result(action, cell, gradient={'f': np.array([4.0 * _df(x)])})  # d x / d unit = 4

    return from_function(
        evaluate, Capability(outputs=('f',), provides=frozenset({Information.VALUES, Information.VJP}))
    )


def test_the_refinement_starts_from_the_global_stage_best_and_lands_on_the_deep_minimum(tmp_path):
    oracle = _oracle()
    explore = ga(PROBLEM, oracle.capability, spec=SampleSpec(n_samples=8, seed=3))
    solver = memetic(
        PROBLEM,
        oracle.capability,
        explore=explore,
        evaluations=24,
        refine=lambda p, c, start: GradientSolver(p, c, 'lbfgsb', start=start),
    )
    outcome = run(PROBLEM, oracle, solver, Record(tmp_path / 'r.jsonl'), Budget(evaluations=200))
    assert solver.done
    (local,) = solver.finished[1:]
    assert abs(local.design()['x'] - DEEP) < 1e-4
    assert outcome.ledger.evaluations < 200


def test_polish_refines_that_many_of_the_best_designs_one_after_another(tmp_path):
    oracle = _oracle()
    solver = memetic(
        PROBLEM,
        oracle.capability,
        explore=ga(PROBLEM, oracle.capability, spec=SampleSpec(n_samples=8, seed=3)),
        evaluations=16,
        refine=lambda p, c, start: GradientSolver(p, c, 'lbfgsb', start=start),
        polish=3,
    )
    run(PROBLEM, oracle, solver, Record(tmp_path / 'r.jsonl'), Budget(evaluations=400))
    assert len(solver.finished) == 1 + 3


def test_an_exploration_with_no_complete_design_is_refused_rather_than_refining_from_nothing(tmp_path):
    def broken(action: Action) -> Result:
        return Result(action, Cell(Status.ERROR))

    oracle = from_function(
        broken, Capability(outputs=('f',), provides=frozenset({Information.VALUES, Information.VJP}))
    )
    solver = memetic(
        PROBLEM,
        oracle.capability,
        explore=ga(PROBLEM, oracle.capability, spec=SampleSpec(n_samples=4, seed=0)),
        evaluations=4,
        refine=lambda p, c, start: GradientSolver(p, c, 'lbfgsb', start=start),
    )
    with pytest.raises(Refusal, match='no complete design'):
        run(PROBLEM, oracle, solver, Record(tmp_path / 'r.jsonl'), Budget(evaluations=50))


class _Batches:
    def __init__(self, batches) -> None:
        self._batches = deque(batches)
        self.told = []

    def ask(self, capacity):
        batch = self._batches.popleft()
        assert len(batch) <= capacity
        return batch

    def tell(self, results):
        self.told.append([row.action.identity.key for row in results])

    @property
    def done(self):
        return not self._batches


@pytest.mark.parametrize('distinct_exploration', [False, True])
def test_memetic_stage_can_spend_its_cap_on_distinct_proposals(tmp_path, distinct_exploration):
    oracle = _oracle()
    first = Action.of(PROBLEM, oracle.capability, {'x': 0.0})
    best = Action.of(PROBLEM, oracle.capability, {'x': DEEP})
    explore = _Batches([[first, first], [first], [best]])
    starts = []

    def refine(_problem, _capability, start):
        starts.append(start['x'])
        return _Batches([])

    solver = memetic(
        PROBLEM,
        oracle.capability,
        explore=explore,
        evaluations=2,
        refine=refine,
        polish=2,
        distinct_exploration=distinct_exploration,
    )
    outcome = run(PROBLEM, oracle, solver, Record(tmp_path / 'r.jsonl'), Budget(evaluations=5))
    assert explore.told[0] == [first.identity.key, first.identity.key]
    if distinct_exploration:
        assert explore.told[1:] == [[first.identity.key], [best.identity.key]]
        assert starts == [DEEP, 0.0]
        assert outcome.ledger.evaluations == 2
    else:
        assert len(explore.told) == 1
        assert starts == [0.0, 0.0]
        assert outcome.ledger.evaluations == 1


@pytest.mark.parametrize(('repeat_limit', 'expected_asks'), [(2, 3), (None, 8)])
def test_distinct_exploration_cuts_off_decided_repeats_only_when_requested(tmp_path, repeat_limit, expected_asks):
    oracle = _oracle()
    action = Action.of(PROBLEM, oracle.capability, {'x': 0.0})
    explore = _Batches([[action]] * 8)
    solver = memetic(
        PROBLEM,
        oracle.capability,
        explore=explore,
        evaluations=2,
        refine=lambda _p, _c, _start: _Batches([]),
        distinct_exploration=True,
        repeat_limit=repeat_limit,
    )
    outcome = run(PROBLEM, oracle, solver, Record(tmp_path / 'r.jsonl'), Budget(evaluations=5))
    assert len(explore.told) == expected_asks
    assert outcome.ledger.evaluations == 1
    assert solver.done


@pytest.mark.parametrize('limit', [True, np.bool_(True), 1.5, float('nan'), 0])
def test_repeat_cutoff_refuses_values_that_are_not_positive_counts(limit):
    oracle = _oracle()
    with pytest.raises(Refusal, match='repeat_limit must be a positive integer'):
        memetic(
            PROBLEM,
            oracle.capability,
            explore=_Batches([]),
            evaluations=2,
            refine=lambda _p, _c, _start: _Batches([]),
            distinct_exploration=True,
            repeat_limit=limit,
        )


@pytest.mark.parametrize(
    ('distinct', 'other_score', 'expected_starts'),
    [(False, -3.0, [DEEP, DEEP]), (True, -3.0, [DEEP, 0.0]), (True, -4.5, [DEEP, 0.0])],
)
def test_refinement_distinguishes_design_seeds_from_evaluated_replicates(
    tmp_path, distinct, other_score, expected_starts
):
    capability = Capability(outputs=('f',))
    first = Action.of(PROBLEM, capability, {'x': DEEP}, replicate=1)
    second = Action.of(PROBLEM, capability, {'x': DEEP}, replicate=2)
    other = Action.of(PROBLEM, capability, {'x': 0.0})
    explore = _Batches([[first, second, other]])
    values = {first.identity.key: -5.0, second.identity.key: -4.0, other.identity.key: other_score}
    starts = []

    def refine(_problem, _capability, start):
        starts.append(start['x'])
        return _Batches([])

    solver = memetic(
        PROBLEM,
        capability,
        explore=explore,
        evaluations=3,
        refine=refine,
        polish=2,
        distinct_exploration=distinct,
    )
    oracle = from_function(lambda action: {'f': values[action.identity.key]}, capability)
    result = run(PROBLEM, oracle, solver, Record(tmp_path / 'replicates.jsonl'), Budget(evaluations=5))
    assert result.ledger.evaluations == 3
    assert starts == expected_starts


@pytest.mark.parametrize('reverse', [False, True])
def test_a_replicate_in_the_global_front_represents_its_design(tmp_path, reverse):
    problem = Problem(SPACE, (Objective('f'), Objective('g')))
    capability = Capability(outputs=('f', 'g'))
    dominated = Action.of(problem, capability, {'x': DEEP}, replicate=1)
    tradeoff = Action.of(problem, capability, {'x': DEEP}, replicate=2)
    other = Action.of(problem, capability, {'x': 0.0})
    replicates = [tradeoff, dominated] if reverse else [dominated, tradeoff]
    values = {
        dominated.identity.key: {'f': 2.0, 'g': 2.0},
        tradeoff.identity.key: {'f': 5.0, 'g': 0.0},
        other.identity.key: {'f': 1.0, 'g': 1.0},
    }
    starts = []

    def refine(_problem, _capability, start):
        starts.append(start['x'])
        return _Batches([])

    solver = memetic(
        problem,
        capability,
        explore=_Batches([[*replicates, other]]),
        evaluations=3,
        polish=2,
        refine=refine,
        distinct_exploration=True,
    )
    oracle = from_function(lambda action: values[action.identity.key], capability)
    result = run(problem, oracle, solver, Record(tmp_path / 'pareto-replicates.jsonl'), Budget(evaluations=5))
    assert result.ledger.evaluations == 3
    # DEEP and 0.0 share the first front through the trade-off observation. In that tied front the
    # first design encountered is DEEP; choosing its dominated observation would send 0.0 first.
    assert starts == [DEEP, 0.0]


def test_distinct_starts_keep_global_crowding_when_one_design_owns_both_extremes(tmp_path):
    problem = Problem(SPACE, (Objective('f'), Objective('g')))
    capability = Capability(outputs=('f', 'g'))
    observations = [(DEEP, 0, 0), (DEEP, 1, 10), (-1.0, 0, 1), (0.0, 0, 2), (1.0, 0, 6), (2.0, 0, 9)]
    actions = [Action.of(problem, capability, {'x': x}, replicate=i) for x, i, _ in observations]
    scores = {action.identity.key: s for action, (_, _, s) in zip(actions, observations, strict=True)}
    starts = []

    def refine(_problem, _capability, start):
        starts.append(start['x'])
        return _Batches([])

    def evaluate(action):
        score = scores[action.identity.key]
        return {'f': score, 'g': 10 - score}

    solver = memetic(
        problem,
        capability,
        explore=_Batches([actions]),
        evaluations=len(actions),
        polish=2,
        refine=refine,
        distinct_exploration=True,
    )
    outcome = run(
        problem, from_function(evaluate, capability), solver, Record(tmp_path / 'global.jsonl'), Budget(evaluations=8)
    )
    assert outcome.ledger.evaluations == len(actions)
    assert starts == [DEEP, 1.0]  # The widest interior neighborhood is (2, 9), around score 6.


def test_a_retryable_result_is_not_a_decided_repeat(tmp_path):
    capability = Capability(outputs=('f',))
    first = Action.of(PROBLEM, capability, {'x': 0.0})
    best = Action.of(PROBLEM, capability, {'x': DEEP})
    explore = _Batches([[first], [first], [first], [best]])
    evaluated = []

    def evaluate(action):
        evaluated.append(action.identity.key)
        if len(evaluated) <= 2:
            return Result(action, Cell(Status.TIMEOUT))
        return {'f': _f(float(action.design['x']))}

    solver = memetic(
        PROBLEM,
        capability,
        explore=explore,
        evaluations=2,
        refine=lambda _p, _c, _start: _Batches([]),
        distinct_exploration=True,
    )
    oracle = from_function(evaluate, capability)
    outcome = run(PROBLEM, oracle, solver, Record(tmp_path / 'r.jsonl'), Budget(evaluations=5))
    assert evaluated == [first.identity.key, first.identity.key, first.identity.key, best.identity.key]
    assert outcome.ledger.evaluations == 4


@pytest.mark.parametrize('polish', [2, 3])
def test_distinct_starts_keep_the_same_crowding_prefix_when_polishing_the_full_front(tmp_path, polish):
    problem = Problem(SPACE, (Objective('f'), Objective('g')))
    capability = Capability(outputs=('f', 'g'))
    values = {0.0: (2.0, 2.0), -1.0: (0.0, 4.0), 1.0: (4.0, 0.0)}
    actions = [Action.of(problem, capability, {'x': x}) for x in values]
    starts = []

    def refine(_problem, _capability, start):
        starts.append(start['x'])
        return _Batches([])

    def evaluate(action):
        f, g = values[action.design['x']]
        return {'f': f, 'g': g}

    solver = memetic(
        problem,
        capability,
        explore=_Batches([actions]),
        evaluations=len(actions),
        polish=polish,
        refine=refine,
        distinct_exploration=True,
    )
    result = run(
        problem, from_function(evaluate, capability), solver, Record(tmp_path / 'prefix.jsonl'), Budget(evaluations=5)
    )
    assert result.ledger.evaluations == len(actions)
    assert starts == [-1.0, 1.0, 0.0][:polish]


def test_memetic_is_built_by_name_exploring_then_landing_a_walk_from_its_best_design(tmp_path):
    oracle = _oracle()
    solver = build_solver(
        'memetic',
        PROBLEM,
        oracle.capability,
        seed=3,
        population=8,
        initial=None,
        generations=2,
        settings={'refine': 'lbfgsb', 'refine_evaluations': 40, 'land': False},
    )
    outcome = run(PROBLEM, oracle, solver, Record(tmp_path / 'r.jsonl'), Budget(evaluations=400))
    (capped,) = solver.finished[1:]
    assert abs(capped.solver.design()['x'] - DEEP) < 1e-4
    assert outcome.ledger.evaluations <= 8 * 3 + 40


def test_named_memetic_refuses_a_refine_that_is_not_a_local_search_and_landing_a_gradient_method():
    capability = _oracle().capability
    common = {'seed': 0, 'population': 4, 'initial': None, 'generations': 1}
    with pytest.raises(Refusal, match='settings.refine_evaluations'):
        build_solver('memetic', PROBLEM, capability, settings={}, **common)
    with pytest.raises(Refusal, match='local search'):
        build_solver('memetic', PROBLEM, capability, settings={'refine': 'ga', 'refine_evaluations': 4}, **common)
    with pytest.raises(Refusal, match='landing'):
        build_solver(
            'memetic', PROBLEM, capability, settings={'refine': 'sqp', 'refine_evaluations': 4, 'land': True}, **common
        )
    with pytest.raises(Refusal, match='unknown memetic settings'):
        build_solver('memetic', PROBLEM, capability, settings={'refine_evaluations': 4, 'bogus': 1}, **common)
