"""Drift measurement and the retraining rules."""

import numpy as np
import pandas as pd
import pytest

from atlasml.monitoring.drift import (
    data_drift_report,
    operations_report,
    performance_report,
    population_stability_index,
    retraining_decision,
)

SETTINGS = {
    "bins": 10,
    "feature_psi_threshold": 0.2,
    "score_psi_threshold": 0.2,
    "drifted_feature_share_threshold": 0.3,
    "monitored_features": ["amount", "product", "addr", "not_in_reference"],
}
RULES = {"on_data_drift": True, "on_score_drift": True, "on_performance_drop": True}


def _sample(rows: int, seed: int, amount_scale: float = 1.0, addr_missing: float = 0.1):
    rng = np.random.default_rng(seed)
    addr = rng.choice([100.0, 200.0, 300.0], rows)
    addr[rng.random(rows) < addr_missing] = np.nan
    return pd.DataFrame({
        "amount": rng.lognormal(4, 1, rows) * amount_scale,
        "product": rng.choice(["W", "C", "R"], rows, p=[0.7, 0.2, 0.1]),
        "addr": addr,
        "score": rng.beta(1, 20, rows),
    })


def test_psi_is_zero_for_identical_data():
    series = pd.Series(np.random.default_rng(0).normal(size=5000))

    assert population_stability_index(series, series) == pytest.approx(0.0, abs=1e-12)


def test_psi_is_small_for_two_samples_of_the_same_distribution():
    rng = np.random.default_rng(0)
    psi = population_stability_index(
        pd.Series(rng.normal(size=20000)), pd.Series(rng.normal(size=5000)))

    assert psi < 0.02


def test_psi_is_large_for_a_shifted_distribution():
    rng = np.random.default_rng(0)
    psi = population_stability_index(
        pd.Series(rng.normal(size=20000)), pd.Series(rng.normal(loc=1.5, size=5000)))

    assert psi > 0.2


def test_psi_notices_a_field_that_stops_being_populated():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(size=5000))
    current = reference.sample(2000, random_state=1).reset_index(drop=True)
    current[current.index < 1200] = np.nan     # same values where present, 60% now blank

    assert population_stability_index(reference, current) > 0.2


def test_psi_handles_categories_including_new_ones():
    reference = pd.Series(["W"] * 700 + ["C"] * 300)
    same_mix = pd.Series(["W"] * 70 + ["C"] * 30)
    new_value = pd.Series(["W"] * 40 + ["C"] * 20 + ["X"] * 40)

    assert population_stability_index(reference, same_mix) == pytest.approx(0.0, abs=1e-9)
    assert population_stability_index(reference, new_value) > 0.2


def test_stable_traffic_does_not_ask_for_retraining():
    report = data_drift_report(_sample(10000, 1), _sample(3000, 2), SETTINGS)

    assert report["features_monitored"] == 3      # the unknown feature is skipped
    assert report["features_drifted"] == 0
    assert not report["data_drift"] and not report["score_drift"]
    assert not retraining_decision(report, {}, RULES)["triggered"]


def test_drifted_traffic_asks_for_retraining_and_says_why():
    current = _sample(3000, 2, amount_scale=5.0, addr_missing=0.9)

    report = data_drift_report(_sample(10000, 1), current, SETTINGS)
    decision = retraining_decision(report, {}, RULES)

    assert {row["feature"] for row in report["features"] if row["drifted"]} == {"amount", "addr"}
    assert report["data_drift"]
    assert decision["triggered"]
    assert "data drift: 2 of 3" in decision["reasons"][0]


def test_a_feature_missing_from_live_traffic_counts_as_drift():
    current = _sample(3000, 2).drop(columns=["addr"])

    report = data_drift_report(_sample(10000, 1), current, SETTINGS)

    addr = next(row for row in report["features"] if row["feature"] == "addr")
    assert addr["drifted"] and addr["current_missing_rate"] == 1.0


def test_a_switched_off_rule_cannot_trigger_retraining():
    report = data_drift_report(
        _sample(10000, 1), _sample(3000, 2, amount_scale=5.0, addr_missing=0.9), SETTINGS)

    decision = retraining_decision(report, {}, {**RULES, "on_data_drift": False})

    assert not decision["triggered"]


def _labelled(rows: int, informative: bool, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(rows) < 0.1
    score = np.where(is_fraud, 0.8, 0.1) + rng.normal(0, 0.05, rows) if informative \
        else rng.random(rows)
    return pd.DataFrame({"is_fraud": is_fraud, "score": score, "flagged": score >= 0.5})


POLICY = {"test_metrics": {"pr_auc": 0.6}}
PERFORMANCE = {"min_labelled": 500, "min_pr_auc_ratio": 0.8}


def test_performance_is_not_judged_on_too_few_labels():
    report = performance_report(_labelled(100, informative=False), POLICY, PERFORMANCE)

    assert not report["enough_labels"] and not report["performance_drop"]


def test_a_model_that_still_works_is_left_alone():
    report = performance_report(_labelled(2000, informative=True), POLICY, PERFORMANCE)

    assert report["enough_labels"] and not report["performance_drop"]
    assert report["recall"] > 0.9


def test_a_collapse_in_live_performance_triggers_retraining():
    report = performance_report(_labelled(2000, informative=False), POLICY, PERFORMANCE)
    stable = {"data_drift": False, "score_drift": False}

    decision = retraining_decision(stable, report, RULES)

    assert report["performance_drop"]
    assert decision["triggered"] and "performance drop" in decision["reasons"][0]


def test_no_labels_at_all_is_reported_not_raised():
    empty = pd.DataFrame({"is_fraud": [], "score": [], "flagged": []})

    assert performance_report(empty, POLICY, PERFORMANCE)["labelled_predictions"] == 0


def test_operations_report_checks_the_latency_budget():
    current = pd.DataFrame({"latency_ms": [10.0] * 90 + [900.0] * 10, "flagged": [True] * 10
                            + [False] * 90})

    report = operations_report(current, {"max_p95_latency_ms": 250})

    assert report["predictions"] == 100
    assert report["flagged_rate"] == 0.1
    assert not report["latency_within_budget"]
