"""The model variation strategy: a language model picks explore, keep or exploit for the next generation.

A :data:`~optimi_lab.policy.variation.VariationRule` beside the route strategies of
:mod:`~optimi_lab.policy.decision`; the same evidence (:mod:`~optimi_lab.policy.decision_evidence`), the same
money rule (an exhausted run budget changes nothing and the run goes on).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ai_lab import Responder, ResponseRequest, SpendCapReached, Text

from optimi_lab.oracle import Result
from optimi_lab.policy.decision_evidence import EvidenceLog, goals
from optimi_lab.problem import Problem

__all__ = ['KEEP', 'SETTINGS', 'DecisionVariation']

#: The variation each CHANGING steering choice sets -- SBX and polynomial-mutation rates. A smaller ``eta``
#: spreads a child further from its parents.
SETTINGS: Mapping[str, Mapping[str, float]] = {
    'explore': {'crossover_rate': 0.9, 'eta_crossover': 5.0, 'mutation_rate': 0.3, 'eta_mutation': 5.0},
    'exploit': {'crossover_rate': 0.9, 'eta_crossover': 30.0, 'mutation_rate': 0.05, 'eta_mutation': 40.0},
}

#: The steering choice that changes nothing, NAMED as such: MEASURED 2026-11-05/06 (pma, Ferrari) a middle
#: option whose rates equaled the defaults was inert while reading as a choice.
KEEP = 'keep'


@dataclass(frozen=True)
class _Phase:
    value: str
    description: str


class DecisionVariation:
    """A :data:`VariationRule`: one choice per generation -- explore, keep or exploit -- and its distribution.

    ``explore``/``exploit`` set :data:`SETTINGS`; :data:`KEEP` leaves the running variation unchanged. The
    model states its pick AND a distribution over every option through one schema-bound response (no wire
    reports a native distribution for every vendor); :attr:`probabilities` keeps them per generation. A
    reply naming no option or no distribution is :attr:`refused` and changes nothing.
    """

    QUESTION = 'search_phase'
    OPTIONS = (
        _Phase('explore', 'children far from their parents: the front is sparse or has stalled'),
        _Phase(KEEP, 'keep the variation the search is running unchanged'),
        _Phase('exploit', 'children close to their parents: refine a front that is improving'),
    )

    def __init__(self, decider: Responder, *, problem: Problem, knowledge: Sequence[str] = ()) -> None:
        self.decider, self.problem, self._knowledge = decider, problem, tuple(knowledge)
        self._evidence = EvidenceLog(problem)
        self.chosen: list[str] = []
        self.probabilities: list[dict[str, float]] = []
        self.refused = self.over_budget = 0

    def request(self, results: Sequence[Result]) -> ResponseRequest:
        """The question as asked: one pick and a probability per option, about the evidence so far."""
        names = [o.value for o in self.OPTIONS]
        options = '; '.join(f'{o.value}: {o.description}' for o in self.OPTIONS)
        schema = {
            'type': 'object',
            'properties': {
                'phase': {'type': 'string', 'enum': names},
                'probabilities': {
                    'type': 'object',
                    'properties': {name: {'type': 'number', 'minimum': 0, 'maximum': 1} for name in names},
                    'required': names,
                    'additionalProperties': False,
                },
            },
            'required': ['phase', 'probabilities'],
            'additionalProperties': False,
        }
        context = (
            *(Text(text) for text in self._knowledge),
            Text(goals(self.problem)),
            *(Text(block) for block in self._evidence(results)),
        )
        instructions = (
            'Which search phase should the next generation of this evolutionary multi-objective search be in? '
            f'Options -- {options}. Return the phase you pick and your probability that each option is the '
            'best one for the next generation (they sum to 1).'
        )
        return ResponseRequest(instructions, context, schema, name=self.QUESTION)

    def __call__(self, results: tuple[Result, ...]) -> Mapping[str, float] | None:
        try:
            reply = self.decider.respond(self.request(results))
        except SpendCapReached:
            self.over_budget += 1
            self.refused += 1
            return None
        stated = _stated_phase(reply.value, [o.value for o in self.OPTIONS])
        if stated is None:
            self.refused += 1
            return None
        phase, probabilities = stated
        self.chosen.append(phase)
        self.probabilities.append(probabilities)
        return SETTINGS.get(phase)


def _stated_phase(value: Mapping, names: Sequence[str]) -> tuple[str, dict[str, float]] | None:
    """``(phase, normalized distribution)`` of a variation reply; ``None`` when either is not one."""
    phase, stated = value.get('phase'), value.get('probabilities')
    if phase not in names or not isinstance(stated, Mapping) or set(stated) != set(names):
        return None
    try:
        weights = {name: float(stated[name]) for name in names}
    except TypeError, ValueError:
        return None
    total = sum(weights.values())
    if not all(math.isfinite(w) and w >= 0.0 for w in weights.values()) or not total > 0.0:
        return None
    return phase, {name: w / total for name, w in weights.items()}
