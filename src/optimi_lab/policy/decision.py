"""Model strategies: a language model decides how the search spends its solves -- the search still decides where.

Two seams a model may act at, each one this layer already exposes:

* route -- which proposals get a solve, and on which leg (a :data:`~optimi_lab.policy.routing.RouteRule`).
  :class:`DecisionRouter` asks once per BATCH: the caller's knowledge, every row solved so far and the
  candidates, one question per candidate. :attr:`Route.GATE` asks "worth a solve?", :attr:`Route.RANK`
  scores every candidate and solves the best ``keep`` fraction, :attr:`Route.FIDELITY` picks a leg or none.
  :class:`~optimi_lab.policy.screening.RandomScreen` is the control: the same budget spent without
  judgment, so a gain can be told apart from a smaller budget; :class:`~optimi_lab.policy.screening.ScreeningRule`
  the fitted, model-free option.
* variation -- the variation of the next generation (a :data:`~optimi_lab.policy.variation.VariationRule`):
  :class:`~optimi_lab.policy.decision_variation.DecisionVariation` answers explore, keep or exploit, with its stated probability of each.

The initial batch is ALWAYS solved as drawn: a judgment needs evidence. MEASURED 2026-10-09 on ZDT1 -- a
model judging bare coordinates screened the whole initial batch and the search ended with no solve. A
refusal solves the point: a model that declined to judge has not judged it bad.

ai-lab owns every vendor, wire, key, the replay ledger and the money: a run's own budget is an ai-lab
allotment wrapped around the decider (every task has its own money budget besides the provider's monthly
cap, ruling 2026-11-06), and its exhaustion arrives here as ``SpendCapReached`` -- the batch routes as the
algorithm alone and the run goes on (user 2026-11-07). This module owns only which evidence, which
questions and what an answer means for a route; it adds no numerics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from ai_lab import (
    Choice,
    ChoiceAnswer,
    Decider,
    DecisionRequest,
    Level,
    Option,
    Predicate,
    PredicateAnswer,
    ProviderError,
    Refusal,
    Score,
    ScoreAnswer,
    SpendCapReached,
    Text,
)

from optimi_lab.core import refuse
from optimi_lab.oracle import Result
from optimi_lab.policy.decision_evidence import EvidenceLog, goals, number
from optimi_lab.policy.routing import RouteChoice
from optimi_lab.problem import Problem

__all__ = ['LEVELS', 'MALFORMED_ATTEMPTS', 'SKIP', 'DecisionRouter', 'Leg', 'Route']

#: The option of a fidelity choice that spends no solve.
SKIP = 'skip'

#: How many times one batch is asked before it is solved as refused. MEASURED 2026-10-24: one out-of-level
#: score ended a 2 h item; answers are stochastic, so a second asking usually parses.
MALFORMED_ATTEMPTS = 3

#: The score levels a rank asks for, worst first.
LEVELS = (
    Level('poor', 'unlikely to improve the front'),
    Level('fair', 'might add to the front'),
    Level('good', 'likely to add to or improve the front'),
    Level('excellent', 'very likely to improve the front'),
)


class Route(StrEnum):
    """How a :class:`DecisionRouter` turns answers into routes."""

    GATE = 'gate'
    RANK = 'rank'
    FIDELITY = 'fidelity'


@dataclass(frozen=True)
class Leg:
    """One leg a fidelity choice may send a point to; the ``i``-th is the oracle's evaluator index ``i``."""

    name: str
    description: str


def _doubt(answer: object) -> float:
    """How far a screening answer is from sure: P(yes) for a gate, 1 - P(skip) for a fidelity, else 0.

    MEASURED 2026-10-09 on SynRM: a gate screened a whole batch, the archive had no new row and the search
    stopped at 8 solves -- so a fully screened batch still solves the point rejected least surely.
    """
    if isinstance(answer, PredicateAnswer):
        return answer.probability or 0.0
    if isinstance(answer, ChoiceAnswer) and answer.probabilities:
        return 1.0 - answer.probabilities.get(SKIP, 1.0)
    return 0.0


class DecisionRouter:
    """A :data:`RouteRule` asking *decider* once per batch; ``0``, a leg index or ``SCREENED`` per point.

    Counters say what a run saved and why: ``asked`` candidates judged, ``routed`` how many went where,
    ``forced`` points kept by the rescue of a fully screened batch (the router's choice, not the model's),
    ``malformed`` batches no attempt parsed, ``refused`` candidates the model declined (a run of refusals
    is no AI arm) and ``over_budget`` those refused because the run's money ran out.
    """

    def __init__(
        self,
        decider: Decider,
        *,
        problem: Problem,
        route: Route,
        instructions: str,
        knowledge: Sequence[str] = (),
        keep: float = 0.5,
        fidelities: Sequence[Leg] = (),
    ) -> None:
        route = Route(route)
        if route is Route.FIDELITY and not fidelities:
            refuse('a fidelity route needs the legs it may choose between (the evaluator first)')
        if not 0.0 < keep <= 1.0:
            refuse(f'keep={keep!r} is the fraction of a batch a rank solves, in (0, 1]')
        self.decider, self.problem, self.route = decider, problem, route
        self._instructions, self._knowledge, self._keep = instructions, tuple(knowledge), keep
        self._fidelities = tuple(fidelities)
        self._evidence = EvidenceLog(problem)
        self.asked = self.forced = self.malformed = self.refused = self.over_budget = 0
        self.routed: dict[int, int] = {}

    def __call__(self, points: np.ndarray, results: Sequence[Result]) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        routes = np.zeros(len(points), dtype=int)
        if results and len(points):
            names = [f'p{index}' for index in range(len(points))]
            answers = self._decide(self._request(points, results, names), names)
            self.asked += len(points)
            self.refused += sum(isinstance(answer, Refusal) for answer in answers)
            routes = self._answered(answers)
            if (routes == RouteChoice.SCREENED).all():
                routes[int(np.argmax([_doubt(a) for a in answers]))] = 0
                self.forced += 1
        for route in routes.tolist():
            self.routed[route] = self.routed.get(route, 0) + 1
        return routes

    def _decide(self, request: DecisionRequest, names: list[str]) -> list:
        for _ in range(MALFORMED_ATTEMPTS):
            try:
                decision = self.decider.decide(request)
            except SpendCapReached:
                self.over_budget += len(names)
                return [Refusal(name) for name in names]
            except ProviderError:
                continue
            return [decision[name] for name in names]
        self.malformed += 1
        return [Refusal(name) for name in names]

    def _request(self, points: np.ndarray, results: Sequence[Result], names: list[str]) -> DecisionRequest:
        axes = self.problem.space.names
        candidates = '\n'.join(
            f'{name}: ' + ', '.join(f'{axis}={number(v)}' for axis, v in zip(axes, row, strict=True))
            for name, row in zip(names, points, strict=True)
        )
        context = (
            *(Text(text) for text in self._knowledge),
            Text(goals(self.problem)),
            *(Text(block) for block in self._evidence(results)),
            Text(f'Candidates proposed by the optimizer:\n{candidates}'),
        )
        return DecisionRequest(context, tuple(self._question(name) for name in names))

    def _question(self, name: str) -> Predicate | Score | Choice:
        about = f'{self._instructions} (candidate {name})'
        if self.route is Route.GATE:
            return Predicate(name, about)
        if self.route is Route.RANK:
            return Score(name, about, LEVELS)
        options = (
            Option(SKIP, 'spend no solve on this candidate'),
            *(Option(f.name, f.description) for f in self._fidelities),
        )
        return Choice(name, about, options)

    def _answered(self, answers: list) -> np.ndarray:
        if self.route is Route.GATE:
            screened = [isinstance(a, PredicateAnswer) and not a.value for a in answers]
            return np.where(screened, RouteChoice.SCREENED, 0).astype(int)
        if self.route is Route.RANK:
            # A refusal ranks first: the model did not judge it bad.
            scores = np.array([a.score if isinstance(a, ScoreAnswer) else math.inf for a in answers])
            routes = np.full(len(answers), RouteChoice.SCREENED, dtype=int)
            routes[np.argsort(-scores, kind='stable')[: max(1, math.ceil(self._keep * len(answers)))]] = 0
            return routes
        legs = {f.name: index for index, f in enumerate(self._fidelities)}
        return np.array(
            [
                (RouteChoice.SCREENED if a.choice == SKIP else legs[a.choice]) if isinstance(a, ChoiceAnswer) else 0
                for a in answers
            ],
            dtype=int,
        )
