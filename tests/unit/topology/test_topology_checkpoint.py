"""Topology checkpoints continue the accepted optimizer trajectory, not a warm start."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lab_commons.outcomes import Event, Identity, Record

from optimi_lab.core import Refusal
from optimi_lab.topology import (
    Continuation,
    DensityFilter,
    DesignDomain,
    HelmholtzFilter,
    ProviderResponse,
    Role,
    TopologyResult,
    topology_optimize,
)

CASE = 'topology-checkpoint-test:case/result-key'
CONTINUATION = Continuation(betas=(0.8, 3.0), iterations=6, tol=1e-12)
WARM = np.array([0.31, 0.58, 0.42, 0.69])


class Interrupted(RuntimeError):
    """The caller stopped after it saved a checkpoint."""


class Toy:
    """A deterministic smooth compliance-like objective and positive volume sensitivity."""

    def __init__(self, *, reverse: bool = False) -> None:
        grid = DesignDomain.grid((4,), spacing=1.0, length_unit='mm')
        self.domain = (
            DesignDomain(grid.centroids[::-1], grid.measures, grid.adjacency, grid.faces, grid.length_unit)
            if reverse
            else grid
        )
        self.responses = (
            ProviderResponse('cost', Role.OBJECTIVE),
            ProviderResponse('volume', Role.CONSTRAINT, bound=0.5),
        )
        self.evaluated: list[np.ndarray] = []

    def evaluate(self, physical: np.ndarray) -> dict[str, tuple[float, np.ndarray]]:
        self.evaluated.append(physical.copy())
        weights = np.array([0.72, 0.9, 1.13, 1.68])
        medium = 0.2 + physical
        return {
            'cost': (float(np.sum(weights / medium)), -weights / medium**2),
            'volume': (float(physical.mean()), np.full(4, 0.25)),
        }


def _run(
    toy: Toy,
    optimizer: str,
    *,
    resume: Mapping[str, Any] | None = None,
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
    case: str = CASE,
    move: float = 0.2,
    robust: bool = False,
    max_iter: int | None = None,
    filter_type: type[DensityFilter | HelmholtzFilter] = DensityFilter,
    radius: float = 1.4,
    continuation: Continuation = CONTINUATION,
) -> TopologyResult:
    return topology_optimize(
        toy,
        filter_type(toy.domain, radius, unit='mm'),
        optimizer=optimizer,
        continuation=continuation,
        x0=WARM if resume is None else None,
        move=move,
        robust=robust,
        case_identity=case,
        checkpoint=checkpoint,
        resume=resume,
        max_iter=max_iter,
    )


def _interrupted(
    toy: Toy,
    optimizer: str,
    *,
    boundary: bool,
    robust: bool = False,
    filter_type: type[DensityFilter | HelmholtzFilter] = DensityFilter,
) -> dict[str, Any]:
    saved: list[dict[str, Any]] = []

    def save(state: dict[str, Any]) -> None:
        if (boundary and state['stage'] == 1) or (not boundary and state['stage'] == 0 and len(state['history']) >= 4):
            saved.append(json.loads(json.dumps(state, allow_nan=False)))
            raise Interrupted

    with pytest.raises(Interrupted):
        _run(toy, optimizer, checkpoint=save, robust=robust, filter_type=filter_type)
    return saved[0]


@pytest.mark.parametrize(('optimizer', 'robust'), [('oc', False), ('mma', False), ('gcmma', True)])
@pytest.mark.parametrize('boundary', [False, True], ids=['mid-stage', 'beta-boundary'])
def test_checkpoint_restores_the_same_accepted_trajectory_and_result(
    optimizer: str, robust: bool, boundary: bool
) -> None:
    straight, partial, resumed = Toy(), Toy(), Toy()
    expected = _run(straight, optimizer, robust=robust)
    state = _interrupted(partial, optimizer, boundary=boundary, robust=robust)
    actual = _run(resumed, optimizer, resume=state, robust=robust)

    assert partial.evaluated and resumed.evaluated
    realizations = 3 if robust else 1
    assert len(partial.evaluated) == realizations * len(state['history'])
    assert actual.history == expected.history
    np.testing.assert_array_equal([*partial.evaluated, *resumed.evaluated], straight.evaluated)
    np.testing.assert_array_equal(actual.design, expected.design)
    np.testing.assert_array_equal(actual.physical, expected.physical)


@pytest.mark.parametrize('field', ['scale', 'design'])
def test_checkpoint_refuses_numbers_outside_float_range_before_physics(field: str) -> None:
    state = _interrupted(Toy(), 'oc', boundary=False)
    oversized = 10**400  # A valid JSON integer, not a finite float.
    if field == 'design':
        state[field][0] = oversized
    else:
        state[field] = oversized
    consumer = Toy()
    with pytest.raises(Refusal, match='invalid topology checkpoint state'):
        _run(consumer, 'oc', resume=state)
    assert not consumer.evaluated


@pytest.mark.parametrize('change', ['cells', 'move', 'case', 'optimizer'])
def test_checkpoint_refuses_a_different_problem_before_any_physics(change: str) -> None:
    state = _interrupted(Toy(), 'mma', boundary=False)
    consumer = Toy(reverse=change == 'cells')
    with pytest.raises(Refusal, match=change):
        _run(
            consumer,
            'oc' if change == 'optimizer' else 'mma',
            resume=state,
            case='other-case' if change == 'case' else CASE,
            move=0.1 if change == 'move' else 0.2,
        )
    assert not consumer.evaluated


def test_a_completed_checkpoint_in_the_generic_record_needs_no_new_evaluation(tmp_path: Path) -> None:
    store = Record(tmp_path / 'case.jsonl')

    def save(state: dict[str, Any]) -> None:
        store.append(Event('topology_checkpoint', Identity.of_value(state).key, data=state))

    expected = _run(Toy(), 'mma', checkpoint=save)
    saved = list(Record(tmp_path / 'case.jsonl').replay())[-1].data
    consumer = Toy()
    actual = _run(consumer, 'mma', resume=saved)
    assert not consumer.evaluated
    assert actual.history == expected.history
    np.testing.assert_array_equal(actual.design, expected.design)
    np.testing.assert_array_equal(actual.physical, expected.physical)


@pytest.mark.parametrize('change', [-0.1, 1.1])
def test_terminal_checkpoint_refuses_impossible_design_change(change: float) -> None:
    snapshots: list[dict[str, Any]] = []
    _run(Toy(), 'oc', checkpoint=snapshots.append)
    saved = snapshots[-1]
    saved['history'][0]['change'] = change
    consumer = Toy()
    with pytest.raises(Refusal, match=r'history.*change.*\[0, 1\]'):
        _run(consumer, 'oc', resume=saved)
    assert not consumer.evaluated


@pytest.mark.parametrize('robust', [False, True])
def test_terminal_checkpoint_history_matches_the_declared_constraint_rows(robust: bool) -> None:
    producer, consumer = Toy(), Toy()
    for toy in (producer, consumer):
        toy.responses = (
            ProviderResponse('cost', Role.OBJECTIVE),
            ProviderResponse('volume', Role.CONSTRAINT, bound=0.5, lower=0.2),
        )
    snapshots: list[dict[str, Any]] = []
    _run(producer, 'mma', robust=robust, checkpoint=snapshots.append)
    saved = snapshots[-1]
    assert len(saved['history'][0]['constraints']) == (6 if robust else 2)
    saved['history'][0]['constraints'] = saved['history'][0]['constraints'][:-1]
    with pytest.raises(Refusal, match='history.*constraint rows'):
        _run(consumer, 'mma', robust=robust, resume=saved)
    assert not consumer.evaluated


def test_corrupted_mma_iteration_is_refused_before_any_physics() -> None:
    saved = _interrupted(Toy(), 'mma', boundary=False)
    saved['mma']['iteration'] = 100
    consumer = Toy()
    with pytest.raises(Refusal, match='MMA iteration'):
        _run(consumer, 'mma', resume=saved)
    assert not consumer.evaluated


def test_completed_checkpoint_cannot_claim_more_evaluations_than_its_budget() -> None:
    snapshots: list[dict[str, Any]] = []
    _run(Toy(), 'mma', checkpoint=snapshots.append)
    saved = snapshots[-1]
    extra = saved['settings']['budget'] + 1 - len(saved['history'])
    saved['history'].extend([saved['history'][-1]] * extra)
    consumer = Toy()
    with pytest.raises(Refusal, match='history.*exceeds.*evaluation budget'):
        _run(consumer, 'mma', resume=saved)
    assert not consumer.evaluated


def test_resumed_mma_objective_must_match_the_last_evaluation_before_any_physics() -> None:
    saved = _interrupted(Toy(), 'mma', boundary=False)
    saved['mma']['f'][0] += 1.0
    consumer = Toy()
    with pytest.raises(Refusal, match='MMA objective.*evaluation history'):
        _run(consumer, 'mma', resume=saved)
    assert not consumer.evaluated


@pytest.mark.parametrize('budget', [0, -1, False, 1.5])
def test_an_invalid_evaluation_budget_refuses_before_physics_or_checkpoint(budget: int) -> None:
    toy = Toy()
    snapshots: list[dict[str, Any]] = []
    with pytest.raises(Refusal, match='max_iter.*positive integer'):
        _run(toy, 'mma', max_iter=budget, checkpoint=snapshots.append)
    assert not toy.evaluated
    assert not snapshots


def test_a_one_evaluation_budget_checkpoints_without_repeating_physics() -> None:
    toy, consumer = Toy(), Toy()
    snapshots: list[dict[str, Any]] = []
    expected = _run(toy, 'gcmma', robust=True, max_iter=1, checkpoint=snapshots.append)
    assert len(toy.evaluated) == 3  # one optimizer evaluation consumes three physical realizations
    assert len(expected.history) == len(snapshots) == 1
    saved = json.loads(json.dumps(snapshots[0], allow_nan=False))
    actual = _run(consumer, 'gcmma', robust=True, max_iter=1, resume=saved)
    assert not consumer.evaluated
    assert actual.history == expected.history
    np.testing.assert_array_equal(actual.design, expected.design)
    np.testing.assert_array_equal(actual.physical, expected.physical)


def test_gcmma_cannot_have_accepted_more_points_than_it_evaluated() -> None:
    saved = _interrupted(Toy(), 'gcmma', boundary=False, robust=True)
    assert saved['mma']['iteration'] >= 1
    saved['history'] = saved['history'][-1:]
    consumer = Toy()
    with pytest.raises(Refusal, match='accepted-point count.*iteration'):
        _run(consumer, 'gcmma', resume=saved, robust=True)
    assert not consumer.evaluated


def test_oc_stage_limit_returns_and_restores_the_last_evaluated_design() -> None:
    continuation = Continuation(betas=(0.8,), iterations=1)
    toy, resumed = Toy(), Toy()
    snapshots: list[dict[str, Any]] = []
    result = _run(toy, 'oc', max_iter=2, continuation=continuation, checkpoint=snapshots.append)
    assert len(toy.evaluated) == len(result.history) == len(snapshots) == 1
    saved = snapshots[0]
    np.testing.assert_array_equal(result.design, WARM)
    np.testing.assert_array_equal(result.physical[0], toy.evaluated[-1])
    assert saved['design'] == saved['accepted'] == WARM.tolist()
    replay = _run(resumed, 'oc', max_iter=2, continuation=continuation, resume=saved)
    assert not resumed.evaluated
    np.testing.assert_array_equal(replay.physical, result.physical)
    assert replay.history == result.history


def test_a_terminal_checkpoint_cannot_return_an_unevaluated_design() -> None:
    snapshots: list[dict[str, Any]] = []
    _run(Toy(), 'mma', max_iter=1, checkpoint=snapshots.append)
    saved = snapshots[-1]
    saved['design'][0] += 0.1
    consumer = Toy()
    with pytest.raises(Refusal, match='completed checkpoint.*evaluated design'):
        _run(consumer, 'mma', max_iter=1, resume=saved)
    assert not consumer.evaluated


def test_oc_cannot_resume_inside_a_stage_already_at_its_evaluation_limit() -> None:
    state = _interrupted(Toy(), 'oc', boundary=False)
    rows = state['history']
    rows.extend(dict(rows[-1]) for _ in range(CONTINUATION.iterations - len(rows)))
    consumer = Toy()
    with pytest.raises(Refusal, match='OC active stage 0 has no remaining evaluations'):
        _run(consumer, 'oc', resume=state)
    assert not consumer.evaluated


@pytest.mark.parametrize('betas', [(0.8,), (0.8, 3.0)])
def test_oc_cannot_close_an_unfinished_stage_without_a_stop_reason(betas: tuple[float, ...]) -> None:
    continuation = Continuation(betas=betas, iterations=6, tol=1e-12)
    snapshots: list[dict[str, Any]] = []
    _run(Toy(), 'oc', continuation=continuation, checkpoint=snapshots.append)
    state = snapshots[0]
    assert state['stage'] == 0 and len(state['history']) == 1
    state['stage'] = 1
    state['design'] = state['accepted']
    consumer = Toy()
    with pytest.raises(Refusal, match='OC stage 0 was closed before its stop condition'):
        _run(consumer, 'oc', continuation=continuation, resume=state)
    assert not consumer.evaluated


def test_oc_terminal_history_cannot_claim_more_than_the_stage_limit() -> None:
    continuation = Continuation(betas=(0.8,), iterations=1)
    snapshots: list[dict[str, Any]] = []
    _run(Toy(), 'oc', max_iter=3, continuation=continuation, checkpoint=snapshots.append)
    state = snapshots[-1]
    state['history'].append(dict(state['history'][-1]))
    consumer = Toy()
    with pytest.raises(Refusal, match='OC stage 0 has 2 evaluations; limit is 1'):
        _run(consumer, 'oc', max_iter=3, continuation=continuation, resume=state)
    assert not consumer.evaluated


def test_helmholtz_checkpoint_replays_only_the_same_filter() -> None:
    straight, partial, resumed = Toy(), Toy(), Toy()
    expected = _run(straight, 'mma', filter_type=HelmholtzFilter)
    state = _interrupted(partial, 'mma', boundary=False, filter_type=HelmholtzFilter)
    actual = _run(resumed, 'mma', resume=state, filter_type=HelmholtzFilter)
    np.testing.assert_array_equal([*partial.evaluated, *resumed.evaluated], straight.evaluated)
    np.testing.assert_array_equal(actual.physical, expected.physical)
    assert actual.history == expected.history

    for filter_type, radius in [(HelmholtzFilter, 2.0), (DensityFilter, 1.4)]:
        refused = Toy()
        with pytest.raises(Refusal, match='settings differ: filter'):
            _run(refused, 'mma', resume=state, filter_type=filter_type, radius=radius)
        assert not refused.evaluated
