"""A fitted screening policy uses only the observed context, keeping one candidate even below threshold."""

import json

import numpy as np
import pytest

from optimi_lab.policy.screening import FittedScreen, context_features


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
