"""Measure whether the input-to-fraud relationship P(Y|X) is stable across periods.

Input drift asks whether P(X) moved; concept drift asks whether the *mapping*
from inputs to fraud, P(Y|X), moved. They need different evidence. This module
measures concept drift through a model's own score.

The idea
--------
A model's score is its estimate of P(Y|X). Take a model that never saw either
period being compared, score both, and bin rows by that score. If P(Y|X) is the
same in both periods, then rows the model places in the same score bin should
contain the same share of fraud in each period -- the score "means the same
thing". A systematic gap between the per-bin fraud rates is evidence the
relationship itself shifted, over and above any change in the inputs.

This conflates concept drift with a calibration generalisation gap, so it is
read alongside the input-drift result (near zero here): with inputs stable, a
per-bin gap points to the mapping, not the population.
"""

from __future__ import annotations

import numpy as np


def conditional_fraud_rates(
    ref_scores,
    ref_labels,
    cmp_scores,
    cmp_labels,
    n_bins: int = 10,
) -> dict:
    """Compare the fraud rate within each score bin between two periods.

    Bins are defined by quantiles of the reference period's scores, so each bin
    holds a similar slice of reference rows. The comparison period's rows are
    placed in those same bins.

    Args:
        ref_scores, ref_labels: scores and 0/1 labels for the reference period.
        cmp_scores, cmp_labels: scores and 0/1 labels for the comparison period.
        n_bins: number of score bins (quantile edges from the reference period).

    Returns:
        Per-bin fraud rates in each period and their difference, plus a
        comparison-count-weighted mean absolute difference as a single summary.
    """
    ref_scores = np.asarray(ref_scores, dtype=float)
    ref_labels = np.asarray(ref_labels, dtype=int)
    cmp_scores = np.asarray(cmp_scores, dtype=float)
    cmp_labels = np.asarray(cmp_labels, dtype=int)

    # Quantile edges from the reference scores. unique() collapses ties so a
    # spiky score distribution does not produce empty bins.
    edges = np.unique(np.quantile(ref_scores, np.linspace(0.0, 1.0, n_bins + 1)))
    inner = edges[1:-1]
    ref_bin = np.digitize(ref_scores, inner)
    cmp_bin = np.digitize(cmp_scores, inner)

    bins, diffs, weights = [], [], []
    for b in range(len(edges) - 1):
        ref_mask, cmp_mask = ref_bin == b, cmp_bin == b
        n_ref, n_cmp = int(ref_mask.sum()), int(cmp_mask.sum())
        rate_ref = float(ref_labels[ref_mask].mean()) if n_ref else None
        rate_cmp = float(cmp_labels[cmp_mask].mean()) if n_cmp else None
        diff = (rate_cmp - rate_ref) if (rate_ref is not None and rate_cmp is not None) else None

        bins.append({
            "bin": b,
            "score_range": [float(edges[b]), float(edges[b + 1])],
            "n_ref": n_ref,
            "fraud_rate_ref": round(rate_ref, 6) if rate_ref is not None else None,
            "n_cmp": n_cmp,
            "fraud_rate_cmp": round(rate_cmp, 6) if rate_cmp is not None else None,
            "rate_diff_cmp_minus_ref": round(diff, 6) if diff is not None else None,
        })
        if diff is not None and n_cmp:
            diffs.append(abs(diff))
            weights.append(n_cmp)

    weighted_mad = float(np.average(diffs, weights=weights)) if diffs else None
    return {
        "n_bins": len(edges) - 1,
        "bins": bins,
        "weighted_mean_abs_rate_diff": round(weighted_mad, 6) if weighted_mad is not None else None,
    }
