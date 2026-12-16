"""Quality gates and promotion rules: each rule must be able to stop a model on its own."""

import pytest

from atlasml.evaluation.gates import check_promotion, check_quality_gates

GATES = {
    "min_pr_auc": 0.40,
    "min_roc_auc": 0.85,
    "min_recall_at_precision": 0.15,
    "max_brier_vs_prior_ratio": 0.90,
    "min_pr_auc_lift_over_baseline": 0.05,
    "min_cost_saving_share": 0.20,
}
RULES = {"min_pr_auc_improvement": 0.002, "max_cost_regression": 0.0}

GOOD = {
    "pr_auc": 0.60,
    "roc_auc": 0.93,
    "recall_at_precision": 0.30,
    "brier": 0.020,
    "brier_prior": 0.033,
    "cost_saving_share": 0.50,
    "cost_per_1000": 2000.0,
}
BASELINE = {**GOOD, "pr_auc": 0.40}


def test_a_good_model_passes_every_gate():
    verdict = check_quality_gates(GOOD, BASELINE, GATES)

    assert verdict.passed
    assert verdict.failures == []
    assert len(verdict.results) == 6


@pytest.mark.parametrize("metric, bad_value, gate", [
    ("pr_auc", 0.30, "pr_auc"),
    ("roc_auc", 0.80, "roc_auc"),
    ("recall_at_precision", 0.05, "recall_at_precision"),
    ("brier", 0.032, "brier"),                      # barely better than guessing the rate
    ("cost_saving_share", 0.10, "cost_saving_share"),
])
def test_each_gate_rejects_on_its_own(metric, bad_value, gate):
    verdict = check_quality_gates({**GOOD, metric: bad_value}, None, GATES)

    assert not verdict.passed
    assert [r.name for r in verdict.results if not r.passed] == [gate]


def test_a_model_must_beat_the_simple_baseline_by_a_margin():
    verdict = check_quality_gates(GOOD, {**BASELINE, "pr_auc": 0.58}, GATES)

    assert not verdict.passed
    assert "pr_auc_lift_over_baseline" in verdict.failures[0]


def test_a_metric_that_could_not_be_measured_fails():
    verdict = check_quality_gates({**GOOD, "pr_auc": float("nan")}, None, GATES)

    assert not verdict.passed


def test_the_first_model_is_promoted_without_a_comparison():
    assert check_promotion(GOOD, None, RULES).passed


def test_a_better_and_no_more_costly_model_is_promoted():
    champion = {**GOOD, "pr_auc": 0.55, "cost_per_1000": 2100.0}

    assert check_promotion(GOOD, champion, RULES).passed


def test_an_equal_model_is_not_promoted():
    verdict = check_promotion(GOOD, dict(GOOD), RULES)

    assert not verdict.passed
    assert "pr_auc_improvement" in verdict.failures[0]


def test_better_ranking_does_not_excuse_higher_cost():
    champion = {**GOOD, "pr_auc": 0.50, "cost_per_1000": 1900.0}

    verdict = check_promotion(GOOD, champion, RULES)

    assert not verdict.passed
    assert [r.name for r in verdict.results if not r.passed] == ["cost_per_1000"]


def test_verdict_is_serialisable_for_the_audit_trail():
    as_dict = check_quality_gates(GOOD, BASELINE, GATES).to_dict()

    assert as_dict["passed"] is True
    assert {"name", "passed", "value", "requirement"} == set(as_dict["results"][0])
