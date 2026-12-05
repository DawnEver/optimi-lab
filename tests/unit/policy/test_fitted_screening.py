"""A fitted screening policy uses only the observed context, keeping one candidate even below threshold."""

import json

import numpy as np
import pytest
from lab_commons.outcomes import Cell, Status

from optimi_lab.core import Refusal
from optimi_lab.oracle import Action, Capability, Result
from optimi_lab.policy.screening import FittedScreen, RandomScreen, ScreeningRule, context_features
from optimi_lab.problem import Objective, Problem, Real, Space


def test_random_screen_samples_without_replacement_only_after_a_told_batch():
    seed = 17
    screen = RandomScreen(keep=0.21, seed=seed)
    expected = np.random.default_rng(seed)
    points = np.arange(6).reshape(-1, 1)
    np.testing.assert_equal(screen(points, ()), np.zeros(6))
    # The control deliberately never reads the told rows' contents.
    told = (object(),)
    for _ in range(4):
        assert set(np.flatnonzero(screen(points, told) == 0)) == set(expected.permutation(6)[:2])
    assert screen.asked == 24
    assert screen.forced == screen.malformed == 0
    assert screen.routed == {0: 14, -1: 16}
    assert screen(points[:0], told).size == 0
    assert np.count_nonzero(RandomScreen(keep=0, seed=seed)(points, told) == 0) == 1
    assert np.all(RandomScreen(keep=1, seed=seed)(points, told) == 0)


def test_context_features_use_distance_weighted_neighbors_and_minimized_objectives():
    x = np.array([[0.0], [2.0]])
    f = np.array([[0.0], [4.0]])
    feasible = np.array([True, False])
    points = np.array([[1.0]])
    expected = [[0.5, -0.5, np.log10(0.5 + 1e-6)]]
    np.testing.assert_allclose(context_features(x, f, feasible, points), expected)
    np.testing.assert_array_equal(context_features(x[:0], f[:0], feasible[:0], points), [[0, 0, 0]])
    assert context_features(x, f, ~np.ones(2, dtype=bool), points)[0, 1] == 1.0


def test_binary_l2_scale_matches_the_analytic_solution_and_survives_json():
    features = np.array([[0.0, 3.0, 5.0], [99.0, 3.0, 9.0]])
    labels = np.array([False, True])
    fitted = FittedScreen.fit(features, labels, columns=(2,), l2=2 / (1 + np.e), recall=1.0)
    restored = FittedScreen.from_dict(json.loads(json.dumps(fitted.as_dict())))
    expected = 1 / (1 + np.exp([1.0, -1.0]))
    np.testing.assert_allclose(restored.probability(features), expected, atol=1e-5)
    assert restored.threshold == pytest.approx(expected[1], abs=1e-5)


def test_context_features_preserve_a_representable_ratio_when_the_raw_span_overflows():
    extremes = np.array([[-1e308], [1e308]])
    expected = [[0.5, -0.5, np.log10(0.5 + 1e-6)]]
    with np.errstate(all='raise'):
        np.testing.assert_allclose(context_features(extremes, extremes, [True, False], [[0.0]]), expected)


def test_context_features_refuse_unrepresentable_distances_instead_of_routing_arbitrarily():
    with pytest.raises(Refusal, match='rescale.*context'):
        context_features([[0.0], [1e-300]], [[0.0], [1.0]], [True, False], [[1e308]])


def test_a_sixth_distant_infeasible_neighbor_does_not_change_feasibility_share():
    x = np.arange(6).reshape(-1, 1)
    ok = np.array([True] * 5 + [False])
    assert context_features(x, x, ok, [[0.0]])[0, 0] == pytest.approx(1.0)


def test_maximization_is_oriented_before_screening_and_a_survivor_needs_no_override():
    problem = Problem(Space((Real('x', 0.0, 1.0),)), (Objective('reward', sense='maximize'),))
    capability = Capability(outputs=('reward',))
    rows = tuple(
        Result(Action.of(problem, capability, {'x': x}), Cell(Status.OK, values={'reward': x})) for x in (0.0, 1.0)
    )
    router = ScreeningRule(problem, FittedScreen((1,), [0.0], [1.0], [5.0], 0.0, 0.25))
    np.testing.assert_equal(router(np.array([[0.01], [0.99]]), rows), [-1, 0])
    assert router.forced == 0


def test_invalid_fitted_dimensions_are_refused():
    with pytest.raises(Refusal, match='one finite value'):
        FittedScreen((0,), [0.0], [1.0], [1.0, 2.0], 0.0, 0.5)


def test_fitted_probability_preserves_a_representable_standardized_difference() -> None:
    screen = FittedScreen((0, 1), [-1e308, -1e308], [1e308, 1e-300], [1.0, 0.0], 0.0, 0.5)
    with np.errstate(all='raise'):
        probability = screen.probability([[1e308, 1e308, 0.0]])
    np.testing.assert_allclose(probability, [1 / (1 + np.exp(-2.0))])


def test_fitted_screen_refuses_bad_features_or_an_unrepresentable_active_logit() -> None:
    screen = FittedScreen((0,), [-1e308], [1e-300], [1.0], 0.0, 0.5)
    with pytest.raises(Refusal, match='three finite'):
        screen.probability([[0.0, np.nan, 0.0]])
    with pytest.raises(Refusal, match='rescale.*features'):
        screen.probability([[1e308, 0.0, 0.0]])


def test_constructor_normalizes_columns_and_owns_read_only_float_vectors() -> None:
    columns = [2]
    mean, scale, weights = np.array([5]), np.array([2]), np.array([3])
    screen = FittedScreen(columns=columns, mean=mean, scale=scale, weights=weights, bias=0.0, threshold=0.5)

    columns[0] = 0
    mean[0] = scale[0] = weights[0] = 1
    assert screen.columns == (2,)
    for vector, expected in ((screen.mean, [5.0]), (screen.scale, [2.0]), (screen.weights, [3.0])):
        np.testing.assert_array_equal(vector, expected)
        assert vector.dtype == np.dtype(float)
        assert not vector.flags.writeable


def test_threshold_is_the_lower_quantile_of_positive_training_probabilities(tmp_path):
    features = np.column_stack((np.arange(8), np.ones(8), np.zeros(8)))
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    fitted = FittedScreen.fit(features, labels, recall=0.5)
    positive = np.sort(fitted.probability(features)[labels == 1])
    assert fitted.threshold == pytest.approx(positive[1])
    path = tmp_path / 'policy.json'
    path.write_text(json.dumps(fitted.as_dict()), encoding='utf-8')
    np.testing.assert_array_equal(FittedScreen.from_file(path).probability(features), fitted.probability(features))


def test_restoring_a_screen_refuses_a_missing_field_by_name() -> None:
    data = FittedScreen((0,), [0.0], [1.0], [1.0], 0.0, 0.5).as_dict()
    del data['threshold']
    with pytest.raises(Refusal, match='fitted screen.*threshold'):
        FittedScreen.from_dict(data)


def test_restoring_a_screen_refuses_malformed_state_and_retains_specific_validation() -> None:
    data = FittedScreen((0,), [0.0], [1.0], [1.0], 0.0, 0.5).as_dict()
    with pytest.raises(Refusal, match='fitted screen.*numeric'):
        FittedScreen.from_dict({**data, 'bias': 'not a number'})
    with pytest.raises(Refusal, match='scales must be positive'):
        FittedScreen.from_dict({**data, 'scale': [0.0]})


@pytest.mark.parametrize(('payload', 'reason'), [('[]', 'JSON object'), ('{', 'valid UTF-8 JSON')])
def test_screen_file_refuses_a_malformed_document(tmp_path, payload: str, reason: str) -> None:
    path = tmp_path / 'policy.json'
    path.write_text(payload, encoding='utf-8')
    with pytest.raises(Refusal, match=reason):
        FittedScreen.from_file(path)
