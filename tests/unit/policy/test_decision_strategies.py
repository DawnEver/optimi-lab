"""A model decides how the search spends its solves: gate, rank, fidelity routes and the variation rule."""

import numpy as np
import pytest
from ai_lab import (
    Basis,
    ChoiceAnswer,
    Decision,
    PredicateAnswer,
    ProviderError,
    Refusal,
    Response,
    ScoreAnswer,
    SpendCapReached,
)
from lab_commons.outcomes import Cell, Status

from optimi_lab.core import Refusal as Refused
from optimi_lab.oracle import Action, Capability, Result
from optimi_lab.policy import KEEP, SETTINGS, SKIP, DecisionRouter, DecisionVariation, Leg, Route, RouteChoice
from optimi_lab.policy.decision import MALFORMED_ATTEMPTS
from optimi_lab.policy.decision_evidence import CHUNK, evidence
from optimi_lab.problem import Objective, Problem, Real, Space

PROBLEM = Problem(Space((Real('x', 0.0, 1.0),)), (Objective('f'),))
ROWS = tuple(
    Result(Action.of(PROBLEM, Capability(outputs=('f',)), {'x': x}), Cell(Status.OK, values={'f': x}))
    for x in (0.25, 0.75)
)
POINTS = np.array([[0.1], [0.2], [0.3]])


class Scripted:
    """A decider answering from a script; a callable entry raises instead."""

    name = 'scripted'

    def __init__(self, *replies) -> None:
        self.replies, self.requests = list(replies), []

    def _next(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def decide(self, request):
        return Decision(self._next(request), Basis.STATED, 'scripted', 'm')

    def respond(self, request):
        return Response(self._next(request), 'scripted', 'm')


def _router(decider, route, **kwargs):
    return DecisionRouter(decider, problem=PROBLEM, route=route, instructions='worth a solve?', **kwargs)


def test_the_initial_batch_is_solved_as_drawn_without_asking():
    decider = Scripted()
    np.testing.assert_equal(_router(decider, Route.GATE)(POINTS, ()), [0, 0, 0])
    assert decider.requests == []


def test_a_gate_screens_a_no_and_solves_a_yes_or_a_refusal():
    answers = {'p0': PredicateAnswer('p0', False), 'p1': PredicateAnswer('p1', True), 'p2': Refusal('p2')}
    router = _router(Scripted(answers), Route.GATE)
    np.testing.assert_equal(router(POINTS, ROWS), [RouteChoice.SCREENED, 0, 0])
    assert (router.asked, router.refused, router.forced) == (3, 1, 0)
    assert router.routed == {RouteChoice.SCREENED: 1, 0: 2}


def test_a_fully_screened_gate_solves_the_least_sure_rejection():
    answers = {f'p{i}': PredicateAnswer(f'p{i}', False, probability=p) for i, p in enumerate((0.1, 0.4, 0.2))}
    router = _router(Scripted(answers), Route.GATE)
    np.testing.assert_equal(router(POINTS, ROWS), [RouteChoice.SCREENED, 0, RouteChoice.SCREENED])
    assert router.forced == 1


def test_a_rank_solves_the_best_keep_fraction_and_a_refusal_ranks_first():
    answers = {'p0': ScoreAnswer('p0', 'poor', 0.0), 'p1': ScoreAnswer('p1', 'good', 2.0), 'p2': Refusal('p2')}
    router = _router(Scripted(answers), Route.RANK, keep=0.5)
    np.testing.assert_equal(router(POINTS, ROWS), [RouteChoice.SCREENED, 0, 0])


def test_a_fidelity_route_picks_a_leg_or_skips():
    legs = (Leg('fine', 'the search leg'), Leg('coarse', 'a coarse mesh'))
    answers = {'p0': ChoiceAnswer('p0', 'coarse'), 'p1': ChoiceAnswer('p1', SKIP), 'p2': ChoiceAnswer('p2', 'fine')}
    router = _router(Scripted(answers), Route.FIDELITY, fidelities=legs)
    np.testing.assert_equal(router(POINTS, ROWS), [1, RouteChoice.SCREENED, 0])
    with pytest.raises(Refused, match='legs it may choose'):
        _router(Scripted(), Route.FIDELITY)


def test_a_malformed_batch_is_asked_again_then_solved_as_refused():
    router = _router(Scripted(*[ProviderError('bad')] * MALFORMED_ATTEMPTS), Route.GATE)
    np.testing.assert_equal(router(POINTS, ROWS), [0, 0, 0])
    assert (router.malformed, router.refused) == (1, 3)


def test_a_spent_budget_routes_as_the_algorithm_alone():
    router = _router(Scripted(SpendCapReached('cap', scope='scripted')), Route.GATE)
    np.testing.assert_equal(router(POINTS, ROWS), [0, 0, 0])
    assert router.over_budget == router.refused == 3


def test_evidence_is_append_only_in_anchored_chunks():
    assert evidence(PROBLEM, ()) == 'No design point has been solved yet.'
    text = evidence(PROBLEM, ROWS)
    assert text.splitlines() == ['Solved design points, oldest first:', '- x=0.25 -> f=0.25', '- x=0.75 -> f=0.75']
    many = ROWS * (CHUNK + 1)
    assert evidence(PROBLEM, many).startswith(f'Solved design points from #{CHUNK + 1}')


def test_a_variation_sets_the_chosen_variation_and_keeps_its_distribution():
    reply = {'phase': 'explore', 'probabilities': {'explore': 2.0, KEEP: 1.0, 'exploit': 1.0}}
    variation = DecisionVariation(
        Scripted(reply, {'phase': 'nonsense'}, SpendCapReached('cap', scope='scripted')), problem=PROBLEM
    )
    assert variation(ROWS) == SETTINGS['explore']
    assert variation.probabilities == [{'explore': 0.5, KEEP: 0.25, 'exploit': 0.25}]
    assert variation(ROWS) is None
    assert variation(ROWS) is None
    assert (variation.refused, variation.over_budget, variation.chosen) == (2, 1, ['explore'])
