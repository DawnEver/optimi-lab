"""L8 policy: the batch budget, steered variation, routing with screening, and the decided-only replay."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from lab_commons.outcomes import SUBMITTED, Cell, Event, Reason, Record, Status

from optimi_lab.archive import Archive
from optimi_lab.core.errors import Refusal, refuse
from optimi_lab.oracle import Action, Capability, Result
from optimi_lab.policy import Batches, DecidedReplay, RouteChoice, RoutingPolicy, ScreeningOracle, VariationPolicy
from optimi_lab.policy.routing import INACTIVE, natural
from optimi_lab.policy.screening import FittedScreen, ScreeningRule
from optimi_lab.problem import Categorical, Integer, Objective, Problem, Real, Space, When

PROBLEM = Problem(Space((Real('x', 0.0, 1.0), Real('y', 0.0, 1.0))), (Objective('f'), Objective('g')))


class Toy:
    """A one-evaluator screening oracle: f = x + y, g = 1 - x y."""

    capability = Capability(outputs=('f', 'g'), version='toy')
    evaluators = 1

    def __init__(self) -> None:
        self.published: list[int] = []

    def answer(self, action: Action) -> Result:
        x, y = action.design['x'], action.design['y']
        return Result(action, Cell(Status.OK, values={'f': x + y, 'g': 1 - x * y}))

    async def __call__(self, action: Action) -> Result:
        return self.answer(action)

    def screened(self, action: Action) -> Result:
        return Result(action, Cell(Status.SCREENED, reason=Reason('screened', 'the policy spent no solve')))

    def routed(self, action: Action, index: int) -> Action:
        return action

    def publish_batch(self, actions, on_result) -> None:
        self.published.append(len(actions))
        for action in actions:
            on_result(self.answer(action))


def _action(x: float, y: float) -> Action:
    return Action.of(PROBLEM, Toy.capability, {'x': x, 'y': y})


class Scripted:
    """Asks the scripted batches in order and keeps what it was told."""

    def __init__(self, batches: Sequence[Sequence[Action]]) -> None:
        self.batches = [list(b) for b in batches]
        self.told: list[list[Result]] = []

    def ask(self, capacity: int) -> list[Action]:
        return self.batches.pop(0) if self.batches else []

    def tell(self, results) -> None:
        self.told.append(list(results))

    @property
    def done(self) -> bool:
        return not self.batches


def test_the_screened_choice_is_minus_one_and_the_toy_is_a_screening_oracle() -> None:
    assert RouteChoice.SCREENED == -1
    assert isinstance(Toy(), ScreeningOracle)


def test_without_a_router_categorical_designs_never_enter_numeric_projection(tmp_path: Path) -> None:
    problem = Problem(Space((Categorical('winding', ('bar', 'round')),)), (Objective('f'),))
    action = Action.of(problem, Toy.capability, {'winding': 'round'})
    inner = Scripted([[action]])
    policy = RoutingPolicy(inner, Toy(), problem, Record(tmp_path / 'r.jsonl'), None)
    assert policy.ask(1) == [action]
    policy.tell([Result(action, Cell(Status.OK, values={'f': 3.0}))])
    assert inner.told[0][0].action.design == {'winding': 'round'}


def test_fitted_screen_routes_through_the_existing_policy_and_forces_the_best_survivor(tmp_path: Path) -> None:
    screen = FittedScreen((2,), [0.0], [1.0], [1.0], 0.0, 1.0)
    router = ScreeningRule(PROBLEM, screen)
    empty = np.empty((0, 2))
    assert router(empty, ()).size == 0
    np.testing.assert_equal(router(np.zeros((2, 2)), ()), [0, 0])
    first = _action(0.0, 0.0)
    near, far = _action(0.01, 0.02), _action(0.8, 0.9)
    toy = Toy()
    policy = RoutingPolicy(Scripted([[first], [near, far]]), toy, PROBLEM, Record(tmp_path / 'r.jsonl'), router)
    policy.tell([toy.answer(a) for a in policy.ask(2)])
    kept = policy.ask(2)
    assert [a.identity.key for a in kept] == [far.identity.key]
    policy.tell([toy.answer(kept[0])])
    assert (router.asked, router.forced) == (2, 1)
    assert router.routed == {0: 3, RouteChoice.SCREENED: 1}


def test_the_batch_budget_counts_tells_not_fresh_evaluations() -> None:
    inner = Scripted([[_action(0.1, 0.1)]] * 5)
    bounded = Batches(inner, 2)
    assert not bounded.done and bounded.last_batch_complete is None
    bounded.tell([Toy().screened(_action(0.1, 0.1))])
    assert bounded.last_batch_complete is False and not bounded.done
    bounded.tell([Toy().answer(_action(0.1, 0.1))])
    assert bounded.last_batch_complete is True and bounded.done


def test_steered_variation_updates_its_rates_for_the_declared_generations_only() -> None:
    seen: list[int] = []

    def rates(results):
        seen.append(len(results))
        return {'mutation_rate': 0.0, 'crossover_rate': 0.0}

    policy = VariationPolicy(lambda: (1, 2, 3), rates, 2, {'eta_mutation': 15.0})
    population = np.array([[0.2, 0.3], [0.6, 0.7]])
    rng = np.random.default_rng(0)
    for _ in range(3):
        children = policy(population, 2, rng, values=np.zeros((2, 2)), violation=np.zeros(2))
    assert seen == [3, 3]
    assert policy.settings == {'eta_mutation': 15.0, 'mutation_rate': 0.0, 'crossover_rate': 0.0}
    np.testing.assert_allclose(np.sort(children, axis=0), np.sort(population, axis=0))


def test_the_router_sees_observed_told_order_and_a_screened_action_is_never_dispatched(tmp_path: Path) -> None:
    record = Record(tmp_path / 'r.jsonl')
    first = [_action(0.1, 0.2), _action(0.3, 0.4)]
    second = [_action(0.5, 0.6), _action(0.7, 0.8), _action(0.5, 0.6)]
    inner = Scripted([first, second])
    calls: list[tuple[np.ndarray, tuple[float, ...]]] = []

    def router(points, results):
        calls.append((points, tuple(r.cell.values['f'] for r in results)))
        return np.array([0, RouteChoice.SCREENED])

    toy = Toy()
    policy = RoutingPolicy(inner, toy, PROBLEM, record, router)
    asked = policy.ask(10)
    assert [a.identity.key for a in asked] == [a.identity.key for a in first]
    policy.tell([toy.answer(a) for a in reversed(asked)])
    asked = policy.ask(10)
    np.testing.assert_allclose(calls[0][0], [[0.5, 0.6], [0.7, 0.8]])
    assert calls[0][1] == pytest.approx((0.3, 0.7))
    assert [a.identity.key for a in asked] == [second[0].identity.key]
    policy.tell([toy.answer(asked[0])])
    told = inner.told[-1]
    assert [r.cell.status for r in told] == [Status.OK, Status.SCREENED, Status.OK]
    assert policy.batch_ends == [2, 4]
    assert [r.cell.status for r in policy.results()] == [Status.OK, Status.OK, Status.OK, Status.SCREENED]


class TwoLeg(Toy):
    """Toy with a second evaluator whose routed action is a DIFFERENT identity (another fidelity)."""

    evaluators = 2
    fine = Capability(outputs=('f', 'g'), version='toy-fine')

    def routed(self, action: Action, index: int) -> Action:
        return action if index == 0 else Action.of(PROBLEM, self.fine, dict(action.design))


def test_one_routed_identity_answers_each_distinct_original_proposal(tmp_path: Path) -> None:
    oracle = TwoLeg()
    coarse = _action(0.5, 0.6)
    fine = oracle.routed(coarse, 1)
    assert fine.identity != coarse.identity
    inner = Scripted([[_action(0.1, 0.2)], [coarse, fine, coarse]])
    policy = RoutingPolicy(
        inner, oracle, PROBLEM, Record(tmp_path / 'aliases.jsonl'), lambda _p, _r: np.ones(2, dtype=int)
    )
    policy.tell([oracle.answer(a) for a in policy.ask(3)])
    assigned = policy.ask(3)
    assert [a.identity.key for a in assigned] == [fine.identity.key]
    answer = oracle.answer(assigned[0])
    policy.tell([answer])
    assert [result.action for result in inner.told[-1]] == [coarse, fine, coarse]
    assert all(result.cell == answer.cell for result in inner.told[-1])
    assert [result.action for result in policy.results()[1:]] == [fine]
    assert policy.batch_ends == [1, 2]


@pytest.mark.parametrize('screened_first', [False, True])
def test_screened_alias_uses_the_same_batch_paid_measurement(tmp_path: Path, screened_first: bool) -> None:
    oracle = TwoLeg()
    coarse = _action(0.5, 0.6)
    fine = oracle.routed(coarse, 1)
    batch = [fine, coarse] if screened_first else [coarse, fine]
    choices = np.array([RouteChoice.SCREENED, 1] if screened_first else [1, RouteChoice.SCREENED])
    inner = Scripted([[_action(0.1, 0.2)], batch])
    record = Record(tmp_path / 'mixed.jsonl')
    policy = RoutingPolicy(inner, oracle, PROBLEM, record, lambda _p, _r: choices)
    policy.tell([oracle.answer(a) for a in policy.ask(2)])
    assert policy.ask(2) == [fine]
    assert Archive(PROBLEM, record).result(fine.identity) is None
    measured = oracle.answer(fine)
    policy.tell([measured])
    assert [result.action for result in inner.told[-1]] == batch
    assert [result.cell for result in inner.told[-1]] == [measured.cell, measured.cell]
    assert policy.results()[-1] == measured


def test_a_bad_result_batch_is_refused_before_any_answer_is_told(tmp_path: Path) -> None:
    asked = _action(0.1, 0.2)
    inner = Scripted([[asked]])
    oracle = Toy()
    policy = RoutingPolicy(inner, oracle, PROBLEM, Record(tmp_path / 'r.jsonl'), None)
    assert policy.ask(1) == [asked]
    valid = oracle.answer(asked)
    for answers, reason in [
        ([oracle.answer(_action(0.3, 0.4))], 'unrequested'),
        ([valid, valid], 'repeated'),
        ([], 'missing'),
    ]:
        with pytest.raises(Refusal, match=reason):
            policy.tell(answers)
        assert not inner.told
        assert not policy.results()
    policy.tell([valid])
    assert [result.action for result in inner.told[0]] == [asked]


def test_the_router_history_does_not_include_a_tell_the_solver_refused(tmp_path: Path) -> None:
    class RejectSecond(Scripted):
        def tell(self, results: Sequence[Result]) -> None:
            if self.told:
                refuse('solver refused the second tell')
            super().tell(results)

    first, second = _action(0.1, 0.2), _action(0.3, 0.4)
    inner = RejectSecond([[first], [second]])
    oracle = Toy()
    policy = RoutingPolicy(inner, oracle, PROBLEM, Record(tmp_path / 'r.jsonl'), None)
    assert policy.ask(1) == [first]
    accepted = oracle.answer(first)
    policy.tell([accepted])
    assert policy.ask(1) == [second]
    with pytest.raises(Refusal, match='solver refused'):
        policy.tell([oracle.answer(second)])
    assert policy.results() == (accepted,)
    assert policy.batch_ends == [1]


def test_a_design_decided_at_another_fidelity_is_reused_when_screened_and_listed_once(tmp_path: Path) -> None:
    design = _action(0.5, 0.6)
    inner = Scripted([[_action(0.1, 0.2)], [design], [design]])
    choices = iter([np.array([1]), np.array([RouteChoice.SCREENED])])
    oracle = TwoLeg()
    policy = RoutingPolicy(inner, oracle, PROBLEM, Record(tmp_path / 'r.jsonl'), lambda _p, _r: next(choices))
    policy.tell([oracle.answer(a) for a in policy.ask(5)])
    routed = policy.ask(5)
    assert routed[0].identity.key != design.identity.key
    measured = oracle.answer(routed[0])
    policy.tell([measured])
    assert policy.ask(5) == []  # Screening a known proposal does not dispatch the original (coarse) leg.
    (reused,) = inner.told[-1]
    assert reused.action == design
    assert reused.cell == measured.cell
    assert policy.results()[-1].action == routed[0]
    assert len(policy.results()) == 2


@pytest.mark.parametrize('evaluator', [0, 1])
def test_screening_replays_a_decided_measurement_from_a_previous_run(tmp_path: Path, evaluator: int) -> None:
    record = Record(tmp_path / 'reopened.jsonl')
    oracle = TwoLeg()
    earlier, seed = _action(0.5, 0.6), _action(0.1, 0.2)
    archive = Archive(PROBLEM, record)
    effective = oracle.routed(earlier, evaluator)
    archive.submit(effective)
    measured = oracle.answer(effective)
    archive.tell(measured)
    inner = Scripted([[seed], [earlier]])

    def router(_points, observed):
        assert [result.action for result in observed] == [seed]
        return np.array([RouteChoice.SCREENED])

    policy = RoutingPolicy(inner, oracle, PROBLEM, record, router)
    policy.tell([oracle.answer(action) for action in policy.ask(2)])
    before = list(record.replay())
    assert policy.ask(2) == []
    (answer,) = inner.told[-1]
    assert answer.action == earlier
    assert answer.cell == measured.cell
    assert policy.results()[-1].action == effective
    assert list(record.replay()) == before


def test_screening_does_not_guess_between_distinct_archived_routes(tmp_path: Path) -> None:
    class ThreeLeg(TwoLeg):
        evaluators = 3

        def routed(self, action: Action, index: int) -> Action:
            if index == 2:
                return Action.of(PROBLEM, Capability(outputs=('f', 'g'), version='toy-third'), dict(action.design))
            return super().routed(action, index)

    record = Record(tmp_path / 'ambiguous.jsonl')
    oracle = ThreeLeg()
    earlier, seed, paid = _action(0.5, 0.6), _action(0.1, 0.2), _action(0.7, 0.8)
    archive = Archive(PROBLEM, record)
    for index in (1, 2):
        archive.tell(oracle.answer(oracle.routed(earlier, index)))
    policy = RoutingPolicy(
        Scripted([[seed], [paid, earlier]]),
        oracle,
        PROBLEM,
        record,
        lambda _p, _r: np.array([0, RouteChoice.SCREENED]),
    )
    policy.tell([oracle.answer(action) for action in policy.ask(2)])
    before = list(record.replay())
    with pytest.raises(Refusal, match='return an explicit evaluator index'):
        policy.ask(2)
    assert list(record.replay()) == before


def test_a_router_answer_outside_the_declared_evaluators_is_refused(tmp_path: Path) -> None:
    inner = Scripted([[_action(0.1, 0.2)], [_action(0.3, 0.4)]])
    toy = Toy()
    policy = RoutingPolicy(inner, toy, PROBLEM, Record(tmp_path / 'r.jsonl'), lambda _p, _r: np.array([1]))
    policy.tell([toy.answer(a) for a in policy.ask(5)])
    with pytest.raises(Refusal, match='router'):
        policy.ask(5)


def test_the_decided_replay_hides_screened_and_retryable_outcomes_but_writes_through(tmp_path: Path) -> None:
    record = Record(tmp_path / 'r.jsonl')
    replay = DecidedReplay(record)
    replay.submit('a')
    replay.outcome('a', Cell(Status.SCREENED, reason=Reason('screened')))
    replay.outcome('b', Cell(Status.TIMEOUT, reason=Reason('timeout')))
    replay.outcome('c', Cell(Status.OK, values={'f': 1.0}))
    replay.append(Event('note', 'n', data={'k': 1}))
    kinds = [(e.kind, e.key) for e in replay.replay()]
    assert kinds == [(SUBMITTED, 'a'), ('outcome', 'c'), ('note', 'n')]
    assert len(list(record.replay())) == 5
    assert replay.attempts('a') == 1 and set(replay.latest()) == {'a', 'b', 'c'} and set(replay.decided()) == {'c'}


def test_natural_reads_a_switched_off_axis_as_nan_rather_than_raising():

    space = Space((Integer('n', 0, 1), Real('r', 0.0, 1.0, active_if=When('n', (1,)))))
    problem = Problem(space, (Objective('f'),))
    capability = Capability(outputs=('f',))
    off = natural(problem, Action.of(problem, capability, {'n': 0}))
    assert off[0] == 0.0 and np.isnan(off[1]) and off[1] is INACTIVE
    assert off == natural(problem, Action.of(problem, capability, {'n': 0}))  # one NaN object: equal tuples
    assert natural(problem, Action.of(problem, capability, {'n': 1, 'r': 0.25})) == (1.0, 0.25)
