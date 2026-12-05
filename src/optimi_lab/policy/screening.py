"""Training-calibrated candidate screening: neighbor feasibility, dominance margin and novelty."""

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lab_commons.outcomes import Evidence, Status
from learn_lab.models.classifier import LogisticRegression
from learn_lab.validity import BoxEnvelope
from numpy.typing import ArrayLike

from optimi_lab.core import Refusal, refuse
from optimi_lab.oracle import Result
from optimi_lab.policy.routing import RouteChoice, natural
from optimi_lab.problem import Problem
from optimi_lab.solver.scoring import score_rows

__all__ = ['FittedScreen', 'RandomScreen', 'ScreeningRule', 'context_features']


class RandomScreen:
    """A seeded control: once results exist, keep a random fraction without replacement (at least one)."""

    def __init__(self, *, keep: float, seed: int) -> None:
        if not 0 <= keep <= 1:
            refuse('random screening needs a keep fraction in [0, 1]')
        self._keep = keep
        self._rng = np.random.default_rng(seed)
        self.asked = self.forced = self.malformed = 0
        self.routed: dict[int, int] = {}

    def __call__(self, points: np.ndarray, results: Sequence[Result]) -> np.ndarray:
        n = len(points)
        choices = np.zeros(n, dtype=int)
        if results and n:
            self.asked += n
            choices.fill(RouteChoice.SCREENED)
            selected = self._rng.permutation(n)[: max(1, math.ceil(self._keep * n))]
            choices[selected] = 0
        for choice in choices.tolist():
            self.routed[choice] = self.routed.get(choice, 0) + 1
        return choices


def _columns(indices: Iterable[int]) -> tuple[int, ...]:
    columns = tuple(indices)
    if not columns or any(type(i) is not int or not 0 <= i < 3 for i in columns) or len(set(columns)) != len(columns):
        refuse('screening columns select distinct context features from 0, 1, 2')
    return columns


def _screen_vector(value: ArrayLike, name: str, width: int) -> np.ndarray:
    vector = np.array(value, dtype=float, copy=True)
    if vector.shape != (width,) or not np.isfinite(vector).all():
        refuse(f'screening {name} needs one finite value per selected feature')
    vector.setflags(write=False)
    return vector


def _scaled_difference(left: np.ndarray, right: np.ndarray, scale: np.ndarray, half_scale: np.ndarray) -> np.ndarray:
    """Divide a difference without requiring its unscaled subtraction to fit."""
    with np.errstate(over='ignore', divide='ignore', invalid='ignore', under='ignore'):
        delta = left - right
        if np.isfinite(scale).all() and np.isfinite(delta).all():
            return delta / scale
        # Half of each operand fits even when their difference would overflow.
        large = ~np.isfinite(delta) | ~np.isfinite(scale)
        return np.where(large, (left * 0.5 - right * 0.5) / half_scale, delta / scale)


def _range_difference(left: np.ndarray, right: np.ndarray, context: np.ndarray) -> np.ndarray:
    lo, hi = context.min(axis=0), context.max(axis=0)
    with np.errstate(over='ignore', under='ignore'):
        span = np.where(hi == lo, 1.0, hi - lo)
        half_span = np.where(hi == lo, 0.5, hi * 0.5 - lo * 0.5)
    return _scaled_difference(left, right, span, half_span)


def context_features(context, objectives, feasible, points) -> np.ndarray:
    """Summarize up to five nearest observations after scaling by the context's own ranges."""
    points = np.asarray(points, dtype=float)
    if len(context) == 0:
        return np.zeros((len(points), 3))
    x, f, ok = np.asarray(context, dtype=float), np.asarray(objectives, dtype=float), np.asarray(feasible, dtype=bool)
    if not (np.isfinite(x).all() and np.isfinite(f).all() and np.isfinite(points).all()):
        refuse('screening context and candidates need finite numeric coordinates and objective values')
    with np.errstate(over='ignore'):
        distance = np.hypot.reduce(_range_difference(points[:, None], x, x), axis=2)
    if not np.isfinite(distance).all():
        refuse('screening distances do not fit; rescale the candidate and context coordinates or narrow the search')
    near = np.argsort(distance, axis=1)[:, :5]
    weight = 1.0 / (1e-9 + np.take_along_axis(distance, near, axis=1))
    weight /= weight.sum(axis=1, keepdims=True)
    share = (ok[near] * weight).sum(axis=1)
    margin = np.ones(len(points))
    if ok.any():
        normalized = _range_difference(f, f.min(axis=0), f)
        predicted = (weight[:, :, None] * normalized[near]).sum(axis=1)
        differences = predicted[:, None] - normalized[ok]
        margin = -differences.min(axis=2).max(axis=1)
    return np.column_stack((share, margin, np.log10(distance.min(axis=1) + 1e-6)))


@dataclass(frozen=True)
class _FittedScreenFields:
    columns: tuple[int, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    threshold: float


@dataclass(frozen=True, init=False)
class FittedScreen(_FittedScreenFields):
    """The fitted binary log-odds on standardized feature columns and the training-only decision threshold."""

    def __init__(  # noqa: PLR0917 -- keep the public dataclass's positional parameters.
        self,
        columns: Iterable[int],
        mean: ArrayLike,
        scale: ArrayLike,
        weights: ArrayLike,
        bias: float,
        threshold: float,
    ) -> None:
        selected = _columns(columns)
        width = len(selected)
        center = _screen_vector(mean, 'mean', width)
        spread = _screen_vector(scale, 'scale', width)
        coefficients = _screen_vector(weights, 'weights', width)
        if np.any(spread <= 0) or not np.isfinite(bias) or not 0 <= threshold <= 1:
            refuse('screening scales must be positive, bias finite and threshold a probability')
        _FittedScreenFields.__init__(self, selected, center, spread, coefficients, bias, threshold)

    @classmethod
    def fit(cls, features, labels, *, columns=(0, 1, 2), recall=0.9, l2=1.0):
        x, y, columns = np.asarray(features, dtype=float), np.asarray(labels), _columns(columns)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or y.shape != (len(x),):
            refuse('screening training needs three finite features and one binary label per row')
        if set(y.tolist()) != {0, 1} or not 0 <= recall <= 1 or not np.isfinite(l2) or l2 < 0:
            refuse('screening fit needs both binary labels, recall in [0, 1] and finite nonnegative l2')
        selected = x[:, columns]
        mean, scale = selected.mean(axis=0), selected.std(axis=0)
        scale[scale == 0] = 1
        z = (selected - mean) / scale
        # One common box width preserves isotropic L2. Binary softmax splits the log-odds weights
        # equally between its two classes; learn-lab minimizes mean rather than summed log loss.
        width = max(1.0, float(np.ptp(z, axis=0).max()))
        low = z.min(axis=0)
        model = LogisticRegression(alpha=2 * l2 / (len(x) * width**2)).fit(
            z, y.astype(int), domain=BoxEnvelope(low, np.maximum(low + width, z.max(axis=0)))
        )
        weights = (model.weights[:, 1] - model.weights[:, 0]) / width
        bias = float(model.bias[1] - model.bias[0] - low @ weights)
        positive = np.exp(-np.logaddexp(0, -(z[y == 1] @ weights + bias)))
        return cls(columns, mean, scale, weights, bias, float(np.quantile(positive, 1 - recall, method='lower')))

    def probability(self, features) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            refuse('screening probability needs three finite features per candidate')
        active = self.weights != 0.0
        scale = self.scale[active]
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            normalized = _scaled_difference(x[:, self.columns][:, active], self.mean[active], scale, scale * 0.5)
            logit = normalized @ self.weights[active] + self.bias
        if not np.isfinite(logit).all():
            refuse('screening logits do not fit; rescale the active features or refit the screen')
        with np.errstate(under='ignore'):
            return np.exp(-np.logaddexp(0, -logit))

    def as_dict(self) -> dict:
        return {
            'columns': list(self.columns),
            'mean': self.mean.tolist(),
            'scale': self.scale.tolist(),
            'weights': self.weights.tolist(),
            'bias': self.bias,
            'threshold': self.threshold,
        }

    @classmethod
    def from_dict(cls, data: Mapping):
        if not isinstance(data, Mapping):
            refuse('a fitted screen needs a JSON object of policy fields')
        try:
            return cls(data['columns'], data['mean'], data['scale'], data['weights'], data['bias'], data['threshold'])
        except KeyError as error:
            refuse(f'a fitted screen is missing {error.args[0]!r}; restore the complete saved policy')
        except Refusal:
            raise
        except TypeError, ValueError, OverflowError:
            refuse('a fitted screen needs numeric columns, vectors, bias and threshold; restore the saved policy')

    @classmethod
    def from_file(cls, path: Path):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except OSError:
            refuse(f'cannot read the fitted screen at {path}; supply a readable saved policy')
        except UnicodeError, json.JSONDecodeError:
            refuse(f'the fitted screen at {path} needs valid UTF-8 JSON; restore the saved policy')
        return cls.from_dict(data)


class ScreeningRule:
    """A callable for the search router; learns nothing from candidates and never screens an entire batch."""

    def __init__(self, problem: Problem, screen: FittedScreen) -> None:
        self.problem, self.screen = problem, screen
        self.asked, self.forced = 0, 0
        self.routed: dict[int, int] = {}

    def __call__(self, points: np.ndarray, results: Sequence[Result]) -> np.ndarray:
        rows = [r for r in results if r.cell.status is Status.OK and r.cell.evidence >= Evidence.OBSERVED]
        routes = np.zeros(len(points), dtype=int)
        if rows and len(points):
            values, violations = score_rows(self.problem, None, rows)
            x = [natural(self.problem, row.action) for row in rows]
            probability = self.screen.probability(context_features(x, values, violations == 0, points))
            keep = probability >= self.screen.threshold
            if not keep.any():
                keep[np.argmax(probability)] = True
                self.forced += 1
            routes[~keep] = RouteChoice.SCREENED
            self.asked += len(points)
        for choice in routes.tolist():
            self.routed[choice] = self.routed.get(choice, 0) + 1
        return routes
