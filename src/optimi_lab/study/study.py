"""Run a declared study under one writer, and file what it is in the record before any answer.

The record carries, ahead of the caller's own physical events: one ``study_context`` (the evaluation
identity, the axes as the caller spells them, the record schema), one ``study_reading`` per reading,
one ``study_evaluator`` per extra fidelity, ``study_provenance``, one ``study_strategy`` per strategy
slot, for a search one ``study_search`` keyed ``strategy:{slot}:search`` holding its canonical
parameters, and per batch of an independent-point design a ``study_design`` keyed
``strategy:{slot}:batch:{i}``. A search whose canonical parameters equal a recorded slot's resumes
that slot; parameters that differ from every recorded search open a new slot (ruling A-63), which
reads the record's shared archive and its paid results, so the record states exactly which
parameters each slot ran. A sweep rerun re-reads its batches and refuses a different layout rather
than mixing two.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from pathlib import Path
from threading import Lock
from types import FunctionType
from typing import Any

import numpy as np
from lab_commons.outcomes import Event, Evidence, Identity, Record

from optimi_lab.core import SampleKind
from optimi_lab.core.errors import refuse
from optimi_lab.problem import Space
from optimi_lab.study._lock import study_writer
from optimi_lab.study.engine import Searched
from optimi_lab.study.protocols import Answer, Codec, Filing, Publisher
from optimi_lab.study.rounds import searched_study
from optimi_lab.study.strategy import (
    EvaluationPolicy,
    FeedbackDesign,
    FixedDesign,
    SampleDesign,
    SearchStrategy,
    SurrogateRound,
    canonical_subject,
)

__all__ = ['RECORD_SCHEMA', 'FixedStudyResult', 'Request', 'StudyOutcome', 'fixed_design', 'study']

#: The ``physical_record_schema`` a study context declares.
RECORD_SCHEMA = 2


@dataclass(frozen=True)
class _RequestFields:
    space: Space
    axes: tuple[dict[str, Any], ...]
    readings: tuple[dict[str, Any], ...]
    publisher: Publisher
    codec: Codec
    design: FixedDesign | SampleDesign | FeedbackDesign | SearchStrategy
    evaluation_identity: Mapping[str, object]
    record_path: Path
    policy: EvaluationPolicy | None
    evidence: Evidence
    provenance: Mapping[str, object]


@dataclass(frozen=True, init=False)
class Request(_RequestFields):
    """One study: the *space*, how the record names its *axes* and *readings*, who answers, and what is run.

    *axes* and *readings* are plain descriptors as the caller's codec spells them (each reading has a
    ``name``); they enter the record context verbatim. *publisher* answers independent points, *codec*
    files them and binds a search. *policy* applies to a :class:`SearchStrategy` only.
    """

    def __init__(
        self,
        space: Space,
        readings: Sequence[Mapping[str, Any]],
        publisher: Publisher,
        design: FixedDesign | SampleDesign | FeedbackDesign | SearchStrategy,
        evaluation_identity: Mapping[str, object],
        *,
        axes: Sequence[Mapping[str, Any]],
        codec: Codec,
        record_path: Path,
        policy: EvaluationPolicy | None = None,
        evidence: Evidence = Evidence.OBSERVED,
        provenance: Mapping[str, object] | None = None,
    ) -> None:
        if not evaluation_identity:
            refuse('a study requires an explicit nonempty evaluation_identity')
        names = [reading.get('name') for reading in readings]
        if not names or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
            refuse('study readings must be nonempty and uniquely named')
        if policy is not None and not isinstance(design, SearchStrategy):
            refuse('a fixed/DoE publisher has no optimizer variation or fidelity policy')
        _RequestFields.__init__(
            self,
            space,
            tuple(dict(axis) for axis in axes),
            tuple(dict(reading) for reading in readings),
            publisher,
            codec,
            design,
            canonical_subject(evaluation_identity),
            Path(record_path),
            policy,
            evidence,
            canonical_subject(provenance or {}),
        )


@dataclass(frozen=True)
class FixedStudyResult:
    """A reading-only view of the filed rows; deliberately no front and no optimization scores."""

    request: Request
    record: Record
    designs: tuple[FixedDesign, ...]
    filing: Filing

    @property
    def rows(self) -> tuple[object, ...]:
        return tuple(
            row for design in self.designs for point in design.points if (row := self.filing.row(point)) is not None
        )


@dataclass(frozen=True)
class StudyOutcome:
    """The study's *result*, and for a search its last surrogate *fit*, *steering* and *rounds*."""

    result: FixedStudyResult | Searched
    fit: object = None
    steering: object = None
    rounds: tuple[SurrogateRound, ...] = ()


def fixed_design(space: Space, design: FixedDesign | SampleDesign) -> FixedDesign:
    """*design* as fixed natural points; a sampled grid keeps its shape when the sample fills it."""
    if isinstance(design, FixedDesign):
        if any(len(point) != len(space.names) for point in design.points):
            refuse('a fixed point belongs to a different design space')
        return design
    if not isinstance(design, SampleDesign):
        refuse(
            f'a study accepts independent fixed points or a sampling operator, not a stateful march, got {design!r}; '
            'pass a FixedDesign or SampleDesign, or run the march through its solver'
        )
    matrix = space.natural_sample(design.spec)
    shape: tuple[int, ...] = ()
    if design.spec.kind is SampleKind.GRID and design.spec.anchor is None:
        # Layout from the actual sample, never from a second sampling rule.
        counts = tuple(len(np.unique(matrix[:, index])) for index in range(len(space.names)))
        if prod(counts) == len(matrix):
            shape = counts
    return FixedDesign(tuple(tuple(row) for row in matrix), shape=shape)


def _evaluate(request: Request, design: FixedDesign, filing: Filing) -> None:
    fresh = tuple(point for point in design.points if not filing.reusable(point))
    pending = set(fresh)
    lock = Lock()

    def completed(answer: Answer) -> None:
        with lock:
            if answer.point not in pending:
                refuse('a publisher answered an unrequested or already completed point')
            filing.file(answer)
            pending.remove(answer.point)

    if fresh:
        for point in fresh:
            filing.submit(point)
        request.publisher.publish(fresh, completed)
    if pending:
        refuse('a publisher returned without completing every requested point')


def _context(request: Request, record: Record) -> None:
    context = json.loads(
        json.dumps({
            'evaluation_identity': json.loads(Identity.of(request.evaluation_identity).canonical)['subject'],
            'space': list(request.axes),
            'physical_record_schema': RECORD_SCHEMA,
        })
    )
    previous = [event for event in record.replay() if event.kind == 'study_context']
    if previous and any(event.data != context for event in previous):
        refuse('the record belongs to another study evaluation identity or reading declaration')
    if not previous and any(record.replay()):
        refuse('the record has no study identity context; it cannot be reused implicitly')
    if not previous:
        record.append(Event('study_context', Identity.of(context).key, data=context))
    declared = {event.key: event.data for event in record.replay() if event.kind == 'study_reading'}
    for reading in request.readings:
        if reading['name'] in declared and declared[reading['name']] != reading:
            refuse(f'physical reading {reading["name"]!r} already declares another unit; conversion is not implicit')
        record.append(Event('study_reading', reading['name'], data=reading))


def _file_strategy(record: Record, kind: str, slot: int) -> None:
    record.append(Event('study_strategy', f'strategy:{slot}', data={'kind': kind, 'slot': slot}))


def _named(value: object) -> str | None:
    """A callable as its import path -- stable across processes, unlike its repr; an instance by its class."""
    if value is None or isinstance(value, str):
        return value
    named = value if isinstance(value, (FunctionType, type)) else type(value)
    return f'{named.__module__}.{named.__qualname__}'


def _search_parameters(request: Request, strategy: SearchStrategy, initial: FixedDesign) -> dict[str, Any]:
    """The search's canonical parameters -- what its slot is matched on and files."""
    feedback, policy = strategy.surrogate, request.policy
    params = {
        'algorithm': _named(strategy.algorithm),
        'generations': strategy.generations,
        'seed': strategy.seed,
        'report_fit': strategy.report_fit,
        'initial': [dict(zip(request.space.names, point, strict=True)) for point in initial.points],
        'surrogate': None
        if feedback is None
        else {
            'rounds': feedback.rounds,
            'candidates': feedback.candidates,
            'pool': None if feedback.pool is None else list(feedback.pool),
            'model': feedback.model,
        },
        'policy': None
        if policy is None
        else {
            'router': _named(policy.router),
            'variation': _named(policy.variation),
            'primary_cost': policy.primary_cost,
            'fidelities': [{'evaluation_identity': f.evaluation_identity, 'cost': f.cost} for f in policy.fidelities],
        },
        # Declared only: a search without them keeps the slot parameters it always had.
        **({'settings': dict(strategy.settings)} if strategy.settings else {}),
        **(
            {}
            if strategy.risk is None
            else {'risk': {'measure': strategy.risk.measure.value, 'alpha': strategy.risk.alpha, 'k': strategy.risk.k}}
        ),
        **({} if strategy.scenarios is None else {'scenarios': strategy.scenarios}),
        **({} if strategy.solves is None else {'solves': strategy.solves}),
    }
    return json.loads(Identity.of(params).canonical)['subject']


def study(request: Request) -> StudyOutcome:
    """Execute a declared study; every completed answer is filed before this returns."""
    with study_writer(request.record_path):
        return _study(request, Record(request.record_path))


def _study(request: Request, record: Record) -> StudyOutcome:
    _context(request, record)
    for fidelity in request.policy.fidelities if request.policy is not None else ():
        identity = Identity.of(fidelity.evaluation_identity)
        record.append(Event('study_evaluator', identity.key, data=json.loads(identity.canonical)['subject']))
    if request.provenance:
        provenance = json.loads(Identity.of(request.provenance).canonical)['subject']
        record.append(Event('study_provenance', Identity.of(provenance).key, data=provenance))
    filing = request.codec.filing(record)
    kind = type(request.design).__name__
    events = list(record.replay())
    strategies = [event for event in events if event.kind == 'study_strategy']
    fresh = 1 + max((event.data['slot'] for event in strategies), default=-1)
    if isinstance(request.design, SearchStrategy):
        initial = fixed_design(request.space, request.design.initial)
        params = _search_parameters(request, request.design, initial)
        recorded = {event.key: event.data for event in events if event.kind == 'study_search'}
        slot = next(
            (s.data['slot'] for s in strategies if recorded.get(f'strategy:{s.data["slot"]}:search') == params), fresh
        )
        _file_strategy(record, kind, slot)
        record.append(Event('study_search', f'strategy:{slot}:search', data=params))
        bound = request.codec.searching(filing, record)
        searched, fit, steering, rounds = searched_study(
            bound, request.design, request.policy or EvaluationPolicy(), np.array(initial.points), request.evidence
        )
        return StudyOutcome(searched, fit, steering, rounds)
    slot = strategies[-1].data['slot'] if strategies and strategies[-1].data['kind'] == kind else fresh
    feedback = request.design if isinstance(request.design, FeedbackDesign) else None
    initial = request.design.initial if feedback is not None else request.design
    if not isinstance(initial, (FixedDesign, SampleDesign)):
        refuse(
            f'an independent-point study needs a fixed/sample design, got {initial!r}; '
            'a stateful march belongs to its solver'
        )
    design = fixed_design(request.space, initial)
    _file_strategy(record, kind, slot)
    designs: list[FixedDesign] = []
    for index in range(feedback.max_batches if feedback is not None else 1):
        layout = {
            'points': [dict(zip(request.space.names, point, strict=True)) for point in design.points],
            'shape': list(design.shape),
            'groups': list(design.groups),
            'order': design.order,
        }
        key = f'strategy:{slot}:batch:{index}'
        previous = [event for event in record.replay() if event.kind == 'study_design' and event.key == key]
        if previous and any(event.data != layout for event in previous):
            refuse('the recorded sweep layout/order differs from the requested design')
        record.append(Event('study_design', key, data=layout))
        _evaluate(request, design, filing)
        designs.append(design)
        if feedback is None or index + 1 == feedback.max_batches:
            break
        next_design = feedback.propose(FixedStudyResult(request, record, tuple(designs), filing).rows)
        if next_design is None:
            break
        design = fixed_design(request.space, next_design)
    return StudyOutcome(FixedStudyResult(request, record, tuple(designs), filing))
