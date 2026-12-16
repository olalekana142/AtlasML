"""Metrics and the cost-based threshold, checked against cases small enough to do by hand."""

import math

import numpy as np
import pytest

from atlasml.evaluation.metrics import (
    CostModel,
    calibration_table,
    choose_threshold,
    decision_metrics,
    evaluate,
    expected_cost,
    ranking_metrics,
    recall_at_precision,
)

COSTS = CostModel(review_cost=10.0, missed_fraud_multiplier=1.0)


def test_expected_cost_adds_reviews_and_missed_fraud():
    labels = [1, 1, 0, 0]
    flagged = [True, False, True, False]
    amounts = [100.0, 250.0, 40.0, 60.0]

    cost = expected_cost(labels, flagged, amounts, COSTS)

    # Two reviews at 10 each, plus the missed fraud of 250.
    assert cost["total_cost"] == pytest.approx(270.0)
    assert cost["do_nothing_cost"] == pytest.approx(350.0)
    assert cost["cost_saving_share"] == pytest.approx(80.0 / 350.0)
    assert cost["cost_per_1000"] == pytest.approx(270.0 / 4 * 1000)


def test_threshold_skips_fraud_that_is_cheaper_to_miss_than_to_review():
    # Catching the 500 fraud is worth a review. The 5 fraud is not: reaching it
    # means reviewing two more transactions (20) to recover 5.
    labels = [1, 0, 1, 0]
    scores = [0.9, 0.6, 0.5, 0.1]
    amounts = [500.0, 50.0, 5.0, 50.0]

    threshold = choose_threshold(labels, scores, amounts, COSTS)

    assert threshold == pytest.approx(0.9)


def test_threshold_flags_nothing_when_reviews_cost_more_than_the_fraud():
    labels = [1, 0, 0]
    scores = [0.9, 0.5, 0.1]
    amounts = [3.0, 50.0, 50.0]

    threshold = choose_threshold(labels, scores, amounts, COSTS)

    assert threshold > 0.9
    assert decision_metrics(labels, scores, amounts, threshold, COSTS)["flagged_rate"] == 0.0


def test_chosen_threshold_is_never_beaten_by_another_cut_off():
    rng = np.random.default_rng(0)
    labels = (rng.random(500) < 0.1).astype(int)
    scores = np.clip(0.3 * labels + rng.random(500) * 0.7, 0, 1)
    amounts = rng.lognormal(4, 1, 500)

    threshold = choose_threshold(labels, scores, amounts, COSTS)
    best = decision_metrics(labels, scores, amounts, threshold, COSTS)["total_cost"]

    for candidate in np.unique(scores):
        other = decision_metrics(labels, scores, amounts, candidate, COSTS)["total_cost"]
        assert best <= other + 1e-9


def test_recall_at_precision():
    labels = [1, 1, 0, 1, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]

    # Top 2 are both fraud (precision 1.0, recall 2/3); top 4 hold 3 of 3 fraud at 0.75.
    assert recall_at_precision(labels, scores, 1.0) == pytest.approx(2 / 3)
    assert recall_at_precision(labels, scores, 0.75) == pytest.approx(1.0)


def test_recall_at_precision_is_zero_when_the_target_is_unreachable():
    assert recall_at_precision([0, 1, 0], [0.9, 0.5, 0.1], 0.9) == 0.0


def test_tied_scores_cannot_be_split_by_a_threshold():
    # All four share one score, so the only choice is all or nothing: precision 0.5.
    assert recall_at_precision([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5], 0.9) == 0.0


def test_ranking_metrics_for_a_perfect_and_an_undefined_case():
    perfect = ranking_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert perfect == {"pr_auc": 1.0, "roc_auc": 1.0}

    one_class = ranking_metrics([0, 0, 0], [0.1, 0.2, 0.3])
    assert math.isnan(one_class["pr_auc"]) and math.isnan(one_class["roc_auc"])


def test_decision_metrics_confusion_counts():
    result = decision_metrics([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], [10, 10, 10, 10], 0.5, COSTS)

    assert (result["true_positive"], result["false_positive"],
            result["false_negative"], result["true_negative"]) == (1, 1, 1, 1)
    assert result["precision"] == 0.5 and result["recall"] == 0.5 and result["f1"] == 0.5


def test_calibration_table_covers_every_row():
    rng = np.random.default_rng(1)
    scores = rng.random(1000)
    labels = (rng.random(1000) < scores).astype(int)

    table = calibration_table(labels, scores, bins=10)

    assert sum(row["rows"] for row in table) == 1000
    # Scores were built to be calibrated, so each bin should roughly agree.
    assert all(abs(row["mean_predicted"] - row["observed_rate"]) < 0.2 for row in table)


def test_scorecard_contains_the_agreed_metrics():
    scorecard = evaluate([1, 0, 0, 1], [0.9, 0.2, 0.4, 0.7], [50, 20, 20, 80], 0.5, COSTS, 0.8)

    for metric in ("pr_auc", "roc_auc", "precision", "recall", "f1", "recall_at_precision",
                   "total_cost", "cost_saving_share", "brier", "brier_prior"):
        assert metric in scorecard
    assert "accuracy" not in scorecard   # deliberately not reported for rare-event data
