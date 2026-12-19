"""Topology continuation state passed as plain data to the caller's existing checkpoint store."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from lab_commons.outcomes import Identity

from optimi_lab.core.errors import refuse
from optimi_lab.operator import Linearization
from optimi_lab.solver.moving_asymptotes import MMAState
from optimi_lab.topology.density import DensityFilter, HelmholtzFilter
from optimi_lab.topology.domain import DesignDomain

__all__ = ['CheckpointContext', 'ContinuationState', 'Iteration', 'stage_converged']

_FORMAT = 'optimi-lab.topology-checkpoint.v1'


def stage_converged(evaluations: int, change: float, tolerance: float) -> bool:
    """The first evaluation has no within-stage predecessor, so it cannot demonstrate convergence."""
    return evaluations > 1 and change < tolerance


@dataclass(frozen=True, slots=True)
class Iteration:
    """One evaluation of a topology run, in its continuation stage."""

    stage: int
    beta: float
    objective: float
    constraints: tuple[float, ...]
    change: float
    grayness: float


@dataclass(frozen=True, slots=True, eq=False)
class ContinuationState:
    """The next stage to execute, its input, and the last accepted evaluation."""

    stage: int
    design: np.ndarray
    accepted: np.ndarray
    scale: float
    history: tuple[Iteration, ...]
    mma: MMAState | None


def _ordered_cells(domain: DesignDomain) -> str:
    return Identity.of_value({
        'length_unit': domain.length_unit,
        'centroids': domain.centroids.tolist(),
        'measures': domain.measures.tolist(),
        'adjacency': domain.adjacency.tolist(),
        'faces': domain.faces.tolist(),
        'boundary_cells': domain.boundary_cells.tolist(),
        'boundary_faces': domain.boundary_faces.tolist(),
        'boundary_distances': domain.boundary_distances.tolist(),
        'solid': domain.solid.tolist(),
        'void': domain.void.tolist(),
        'design_index': domain.design_index.tolist(),
    }).key


def _filter_key(density_filter: DensityFilter | HelmholtzFilter) -> str:
    if isinstance(density_filter, DensityFilter):
        family, matrix = 'cone', density_filter.matrix.tocsr()
    else:
        family, matrix = 'helmholtz', density_filter.operator.tocsr()
    return Identity.of_value({
        'family': family,
        'shape': matrix.shape,
        'rows': matrix.indptr.tolist(),
        'columns': matrix.indices.tolist(),
        'data': matrix.data.tolist(),
    }).key


@dataclass(frozen=True, slots=True)
class CheckpointContext:
    """Facts a persisted state must match before the topology provider is evaluated."""

    case: str
    cells: str
    settings: dict[str, Any]
    n_design: int

    @classmethod
    def of(
        cls, case: str | None, density_filter: DensityFilter | HelmholtzFilter, settings: dict[str, Any]
    ) -> CheckpointContext:
        if not isinstance(case, str) or not case.strip():
            refuse("a topology checkpoint needs the caller's case identity")
        domain = density_filter.domain
        return cls(case, _ordered_cells(domain), {**settings, 'filter': _filter_key(density_filter)}, domain.n_design)

    def record(self, state: ContinuationState) -> dict[str, Any]:
        """A plain checkpoint record; persistence and content identity belong to the caller."""
        return {
            'format': _FORMAT,
            'case': self.case,
            'cells': self.cells,
            'settings': deepcopy(self.settings),
            'stage': state.stage,
            'design': state.design.tolist(),
            'accepted': state.accepted.tolist(),
            'scale': state.scale,
            'history': [asdict(it) for it in state.history],
            'mma': None if state.mma is None else _mma_record(state.mma),
        }

    def restore(self, data: Mapping[str, Any], *, constraint_count: int) -> ContinuationState:
        """Refuse a different case, cells, configuration or malformed state before any physics."""
        if data.get('format') != _FORMAT:
            refuse(f'incompatible topology checkpoint format; need {_FORMAT}')
        if data.get('case') != self.case:
            refuse(f'topology checkpoint case {data.get("case")!r} differs from {self.case!r}')
        if data.get('cells') != self.cells:
            refuse('topology checkpoint ordered cells differ from the run')
        settings = data.get('settings')
        if not isinstance(settings, Mapping):
            refuse('topology checkpoint settings are missing')
        differing = sorted(
            name
            for name in self.settings.keys() | settings.keys()
            if name not in settings or name not in self.settings or settings[name] != self.settings[name]
        )
        if differing:
            refuse(f'topology checkpoint settings differ: {", ".join(differing)}')
        try:
            return self._state(data, constraint_count)
        except OverflowError:
            refuse('invalid topology checkpoint state: number outside the float range; restore an intact checkpoint')
        except (KeyError, TypeError, ValueError) as error:
            refuse(f'invalid topology checkpoint state: {error}')

    def _state(self, data: Mapping[str, Any], constraint_count: int) -> ContinuationState:
        betas, budget = self.settings['betas'], self.settings['budget']
        stage = data['stage']
        scale = float(data['scale'])
        if type(stage) is not int or not 0 <= stage <= len(betas):
            refuse('stage is not in the continuation')
        if not math.isfinite(scale) or scale <= 0:
            refuse('objective scale must be positive and finite')
        design = _design(data['design'], self.n_design)
        accepted = _design(data['accepted'], self.n_design)
        history = _history(data['history'], betas, constraint_count)
        if len(history) > budget:
            refuse('evaluation history exceeds the declared evaluation budget')
        last = history[-1].stage
        done = stage == len(betas)
        exhausted = len(history) == budget
        if (not done and (stage not in (last, last + 1) or exhausted)) or (
            done and last + 1 != stage and not exhausted
        ):
            refuse('stage does not follow the stored evaluation history')
        if done and not np.array_equal(design, accepted):
            refuse('a completed checkpoint must return its evaluated design')
        optimizer = self.settings['optimizer']
        if optimizer == 'oc':
            counts = Counter(point.stage for point in history)
            changes = {point.stage: point.change for point in history}
            limit = self.settings['iterations']
            for evaluated_stage, count in counts.items():
                if count > limit:
                    refuse(f'OC stage {evaluated_stage} has {count} evaluations; limit is {limit}')
                converged = stage_converged(count, changes[evaluated_stage], self.settings['tol'])
                if evaluated_stage < stage and not (
                    count == limit or converged or (exhausted and evaluated_stage == last)
                ):
                    refuse(f'OC stage {evaluated_stage} was closed before its stop condition')
                if evaluated_stage == stage and converged:
                    refuse(f'OC active stage {stage} already converged; resume at a published boundary')
            if not done and counts[stage] == limit:
                refuse(f'OC active stage {stage} has no remaining evaluations; resume at a published boundary')
        raw_mma = data['mma']
        if (raw_mma is not None) != (stage == last and optimizer != 'oc'):
            refuse('MMA state must belong to a stage resumed between accepted points')
        mma = None if raw_mma is None else _mma_state(raw_mma, accepted)
        if mma is not None:
            if not np.array_equal(design, accepted):
                refuse('MMA must resume from its accepted design')
            if mma.iteration > self.settings['iterations'] or not np.array_equal(mma.point.c, history[-1].constraints):
                refuse('MMA iteration or constraints do not match the stored evaluation history')
            # The provider records the scaled objective multiplied by this same stored scale.
            if float(mma.point.f[0]) * scale != history[-1].objective:
                refuse('MMA objective does not match the stored evaluation history')
            evaluated = sum(it.stage == stage for it in history)
            accepted_count = mma.iteration + 1  # iteration counts updates, not the first evaluated point
            if accepted_count > evaluated or (optimizer == 'mma' and accepted_count != evaluated):
                refuse('MMA accepted-point count does not match its iteration')
        return ContinuationState(stage, design, accepted, scale, history, mma)


def _history(rows: list[Mapping[str, Any]], betas: list[float], constraint_count: int) -> tuple[Iteration, ...]:
    history: list[Iteration] = []
    previous = 0
    for row in rows:
        stage = row['stage']
        beta, objective, change, grayness = (float(row[name]) for name in ('beta', 'objective', 'change', 'grayness'))
        constraints = tuple(float(value) for value in row['constraints'])
        if len(constraints) != constraint_count:
            refuse(
                f'evaluation history row {len(history)} has {len(constraints)} constraint rows; need {constraint_count}'
            )
        if (
            type(stage) is not int
            or not 0 <= stage < len(betas)
            or not previous <= stage <= previous + bool(history)
            or beta != betas[stage]
            or not all(map(math.isfinite, (objective, change, grayness, *constraints)))
        ):
            refuse('evaluation history does not match the continuation')
        # This is a distance between bounded optimizer designs, not between filtered realizations.
        if not 0.0 <= change <= 1.0:
            refuse('evaluation history design change must be in [0, 1]')
        history.append(Iteration(stage, beta, objective, constraints, change, grayness))
        previous = stage
    if not history:
        refuse('evaluation history is empty')
    return tuple(history)


def _finite(values: object, shape: tuple[int, ...] | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if (shape is not None and array.shape != shape) or not np.isfinite(array).all():
        refuse(f'expected finite values of shape {shape}; got {array.shape}')
    return array


def _design(values: object, n: int) -> np.ndarray:
    array = _finite(values, (n,))
    if np.any((array < 0) | (array > 1)):
        refuse('design densities must be in [0, 1]')
    return array


def _mma_record(state: MMAState) -> dict[str, Any]:
    point = state.point
    return {
        'iteration': state.iteration,
        'bar': state.bar,
        'multipliers': state.multipliers.tolist(),
        'previous': [point.tolist() for point in state.previous],
        'lower': None if state.lower is None else state.lower.tolist(),
        'upper': None if state.upper is None else state.upper.tolist(),
        'f': point.f.tolist(),
        'df': point.df.tolist(),
        'c': point.c.tolist(),
        'dc': point.dc.tolist(),
    }


def _mma_state(data: Mapping[str, Any], accepted: np.ndarray) -> MMAState:
    n, iteration, bar = accepted.size, data['iteration'], float(data['bar'])
    if type(iteration) is not int or iteration < 0 or not math.isfinite(bar) or bar < 0:
        refuse('MMA iteration or convergence bar is invalid')
    previous = tuple(_design(row, n) for row in data['previous'])
    lower = None if data['lower'] is None else _finite(data['lower'], (n,))
    upper = None if data['upper'] is None else _finite(data['upper'], (n,))
    if len(previous) != min(iteration, 2) or (lower is None) != (iteration == 0) or (upper is None) != (iteration == 0):
        refuse('MMA previous points and asymptotes do not match its iteration')
    if lower is not None and upper is not None and np.any((lower >= accepted) | (upper <= accepted)):
        refuse('MMA asymptotes must straddle the accepted design')
    c = _finite(data['c'])
    if c.ndim != 1:
        refuse('MMA constraint values must be a vector')
    multipliers = _finite(data['multipliers'], c.shape)
    if np.any(multipliers < 0):
        refuse('MMA multipliers must be nonnegative')
    dc = _finite(data['dc'], (c.size, n) if c.size else (0,))
    point = Linearization(accepted, _finite(data['f'], (1,)), _finite(data['df'], (1, n)), c=c, dc=dc)
    return MMAState(point, iteration, bar, multipliers, previous, lower, upper)
