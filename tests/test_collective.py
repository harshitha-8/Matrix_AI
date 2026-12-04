from dataclasses import replace
import numpy as np
from collective_eval import (CrowdConfig, simulate, majority, confidence_weighted, surprisingly_popular,
                             accuracy, error_correlation, effective_crowd_size, metacognitive_auroc,
                             label_free_report, risk_coverage, collective_confidence, shares)


def test_shapes_and_meta_rows_sum_to_one():
    r = simulate(CrowdConfig(n_agents=20, n_questions=50))
    assert r.answers.shape == (50, 20) and r.meta.shape == (50, 20, 4)
    assert np.allclose(r.meta.sum(-1), 1)
    assert ((r.confidence > 0) & (r.confidence < 1)).all()


def test_effective_crowd_size_formula():
    assert effective_crowd_size(0.0, 50) == 50
    assert effective_crowd_size(1.0, 50) == 1
    assert abs(effective_crowd_size(0.1, 11) - 5.5) < 1e-9


def test_surprisingly_popular_textbook_case():
    """Seattle example: 70% say yes, but everyone predicts ~90% yes -> 'no' is surprisingly popular."""
    r = simulate(CrowdConfig(n_agents=10, n_questions=1, n_options=2))
    r.truth[:] = 1
    r.answers[:] = np.array([[0] * 7 + [1] * 3])
    r.meta[:] = np.array([0.9, 0.1])
    assert majority(r)[0] == 0 and surprisingly_popular(r)[0] == 1


def test_collapse_reduces_effective_size_and_majority_accuracy():
    lo = simulate(replace(CrowdConfig(), diversity=0.0)); hi = simulate(replace(CrowdConfig(), diversity=1.0))
    assert effective_crowd_size(error_correlation(lo), 50) < effective_crowd_size(error_correlation(hi), 50)
    assert accuracy(majority(lo), lo) < accuracy(majority(hi), hi)
    assert label_free_report(lo)["answer_homogeneity"] > label_free_report(hi)["answer_homogeneity"]


def test_social_meta_predictions_break_surprisingly_popular():
    good = simulate(CrowdConfig(social_accuracy=0.0)); bad = simulate(CrowdConfig(social_accuracy=1.0))
    assert accuracy(surprisingly_popular(good), good) > accuracy(majority(good), good)
    assert accuracy(surprisingly_popular(bad), bad) < accuracy(majority(bad), bad)


def test_confidence_weighting_tracks_base_model_metacognition():
    blind = simulate(CrowdConfig(base_meta_sensitivity=0.0)); aware = simulate(CrowdConfig(base_meta_sensitivity=3.0))
    assert accuracy(confidence_weighted(aware), aware) > accuracy(confidence_weighted(blind), blind)
    assert metacognitive_auroc(aware) > metacognitive_auroc(blind)


def test_risk_coverage_full_coverage_equals_error():
    r = simulate(CrowdConfig())
    curve = risk_coverage(majority(r), collective_confidence(r), r)
    assert abs(curve[-1][1] - (1 - accuracy(majority(r), r))) < 1e-9
