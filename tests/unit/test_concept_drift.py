"""The conditional-fraud-rate measure must stay near zero when P(Y|X) is stable
and grow when the input-to-fraud mapping shifts."""

import numpy as np

from atlasml.evaluation.concept_drift import conditional_fraud_rates


def test_stable_mapping_shows_small_per_bin_difference():
    rng = np.random.default_rng(0)
    n = 40_000
    # Both periods draw labels from the SAME mapping: P(fraud) == score.
    ref_scores = rng.random(n)
    ref_labels = (rng.random(n) < ref_scores).astype(int)
    cmp_scores = rng.random(n)
    cmp_labels = (rng.random(n) < cmp_scores).astype(int)

    result = conditional_fraud_rates(ref_scores, ref_labels, cmp_scores, cmp_labels)

    assert result["weighted_mean_abs_rate_diff"] < 0.03


def test_shifted_mapping_is_detected():
    rng = np.random.default_rng(0)
    n = 40_000
    ref_scores = rng.random(n)
    ref_labels = (rng.random(n) < ref_scores).astype(int)
    # The comparison period's fraud rate is systematically higher for the same
    # score: the mapping moved, even though the score distribution is unchanged.
    cmp_scores = rng.random(n)
    cmp_labels = (rng.random(n) < np.clip(cmp_scores + 0.2, 0, 1)).astype(int)

    result = conditional_fraud_rates(ref_scores, ref_labels, cmp_scores, cmp_labels)

    assert result["weighted_mean_abs_rate_diff"] > 0.1
    # Every populated bin moved in the same (positive) direction.
    diffs = [b["rate_diff_cmp_minus_ref"] for b in result["bins"]
             if b["rate_diff_cmp_minus_ref"] is not None]
    assert all(d > 0 for d in diffs)


def test_empty_comparison_bins_do_not_break_the_summary():
    rng = np.random.default_rng(1)
    ref_scores = rng.random(2_000)
    ref_labels = (rng.random(2_000) < ref_scores).astype(int)
    # Comparison scores sit in the bottom half only, so upper bins are empty.
    cmp_scores = rng.random(2_000) * 0.5
    cmp_labels = (rng.random(2_000) < cmp_scores).astype(int)

    result = conditional_fraud_rates(ref_scores, ref_labels, cmp_scores, cmp_labels)

    assert result["weighted_mean_abs_rate_diff"] is not None
    assert any(b["n_cmp"] == 0 for b in result["bins"])  # some empty upper bins
