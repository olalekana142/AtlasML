"""Measure a fraud model the way the business would judge it.

Accuracy is absent on purpose: with 3.5% fraud, a model that flags nothing is
96.5% accurate. The metrics here fall into three groups.

**Ranking quality** (no threshold needed)
    PR-AUC is the headline number because it focuses on the rare fraud class.
    ROC-AUC is reported for comparison with other work on this dataset.

**Probability quality**
    The Brier score and a calibration table check that a predicted 20% really
    means "about one in five". Expected cost is only trustworthy if this holds.

**Decision quality** (at a chosen threshold)
    Precision, recall, F1, recall at a fixed precision, and expected cost.

Expected cost
-------------
Every flagged transaction costs a manual review. Every missed fraud costs the
transaction amount. The threshold that minimises the sum of the two is the
operating point, and it is always chosen on the validation period, then frozen
before the test period is scored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class CostModel:
    """What mistakes cost.

    Args:
        review_cost: Cost of manually reviewing one flagged transaction.
        missed_fraud_multiplier: A missed fraud costs its amount times this.
    """

    review_cost: float = 10.0
    missed_fraud_multiplier: float = 1.0


def _as_arrays(labels, scores, amounts=None):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    if amounts is None:
        return labels, scores, None
    return labels, scores, np.asarray(amounts, dtype=np.float64)


def ranking_metrics(labels, scores) -> dict:
    """Threshold-free metrics. Returns NaN where a metric is undefined."""
    labels, scores, _ = _as_arrays(labels, scores)
    if labels.min() == labels.max():
        # Only one class present: ranking metrics cannot be computed.
        return {"pr_auc": float("nan"), "roc_auc": float("nan")}
    return {
        "pr_auc": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def recall_at_precision(labels, scores, precision_target: float) -> float:
    """The most fraud we can catch while keeping alerts at least this precise.

    Returns 0.0 if no threshold reaches the target precision.
    """
    labels, scores, _ = _as_arrays(labels, scores)
    total_fraud = labels.sum()
    if total_fraud == 0:
        return 0.0

    # Walk down the ranking from the highest score, tracking precision and recall.
    order = np.argsort(-scores, kind="stable")
    caught = np.cumsum(labels[order])
    flagged = np.arange(1, len(labels) + 1)

    # A threshold can only sit between two different scores, never inside a tie.
    is_cut_point = np.r_[scores[order][1:] != scores[order][:-1], True]
    precision = caught[is_cut_point] / flagged[is_cut_point]
    recall = caught[is_cut_point] / total_fraud

    reaches_target = precision >= precision_target
    return float(recall[reaches_target].max()) if reaches_target.any() else 0.0


def expected_cost(labels, flagged, amounts, costs: CostModel) -> dict:
    """Cost of a set of decisions, in money and per 1,000 transactions.

    Also reports the cost of the naive alternative (review nothing, absorb all
    fraud) and how much of it the decisions saved.
    """
    labels = np.asarray(labels).astype(int)
    flagged = np.asarray(flagged).astype(bool)
    amounts = np.asarray(amounts, dtype=np.float64)

    review_total = costs.review_cost * flagged.sum()
    missed_total = costs.missed_fraud_multiplier * amounts[(labels == 1) & ~flagged].sum()
    total = float(review_total + missed_total)

    do_nothing = float(costs.missed_fraud_multiplier * amounts[labels == 1].sum())
    return {
        "total_cost": total,
        "cost_per_1000": total / len(labels) * 1000 if len(labels) else 0.0,
        "do_nothing_cost": do_nothing,
        "cost_saving_share": (do_nothing - total) / do_nothing if do_nothing > 0 else 0.0,
    }


def choose_threshold(labels, scores, amounts, costs: CostModel) -> float:
    """Find the score threshold that minimises expected cost.

    Rather than testing a fixed grid, this evaluates every distinct score as a
    possible cut-off in one pass: sort by score, then accumulate review costs
    and the fraud value recovered as the cut-off moves down the list.

    A transaction is flagged when its score is greater than or equal to the
    returned threshold. If flagging nothing is cheapest, the threshold is set
    just above the highest score.
    """
    labels, scores, amounts = _as_arrays(labels, scores, amounts)

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    fraud_value = np.where(labels[order] == 1, amounts[order], 0.0)

    flagged_count = np.arange(1, len(scores) + 1)
    recovered = np.cumsum(fraud_value)
    total_fraud_value = recovered[-1] if len(recovered) else 0.0

    cost = (
        costs.review_cost * flagged_count
        + costs.missed_fraud_multiplier * (total_fraud_value - recovered)
    )

    is_cut_point = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    cut_costs = cost[is_cut_point]
    cut_scores = sorted_scores[is_cut_point]

    flag_nothing_cost = costs.missed_fraud_multiplier * total_fraud_value
    if len(cut_costs) == 0 or cut_costs.min() >= flag_nothing_cost:
        return float(np.nextafter(sorted_scores[0], np.inf)) if len(scores) else 1.0

    return float(cut_scores[np.argmin(cut_costs)])


def decision_metrics(labels, scores, amounts, threshold: float, costs: CostModel) -> dict:
    """Metrics that depend on the decision threshold."""
    labels, scores, amounts = _as_arrays(labels, scores, amounts)
    flagged = scores >= threshold

    true_positive = int((flagged & (labels == 1)).sum())
    false_positive = int((flagged & (labels == 0)).sum())
    false_negative = int((~flagged & (labels == 1)).sum())
    true_negative = int((~flagged & (labels == 0)).sum())

    precision = true_positive / (true_positive + false_positive) if flagged.any() else 0.0
    recall = true_positive / (true_positive + false_negative) if labels.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "flagged_rate": float(flagged.mean()) if len(flagged) else 0.0,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        **expected_cost(labels, flagged, amounts, costs),
    }


def calibration_table(labels, scores, bins: int = 10) -> list[dict]:
    """Compare predicted probability with observed fraud rate, bin by bin.

    Bins hold equal numbers of transactions (quantile bins), because with rare
    fraud almost every prediction is near zero and equal-width bins would put
    nearly all rows in the first one.
    """
    labels, scores, _ = _as_arrays(labels, scores)
    if len(scores) == 0:
        return []

    edges = np.unique(np.quantile(scores, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return [{
            "bin": 1, "rows": len(scores),
            "mean_predicted": float(scores.mean()), "observed_rate": float(labels.mean()),
        }]

    positions = np.clip(np.searchsorted(edges, scores, side="right") - 1, 0, len(edges) - 2)
    table = []
    for position in range(len(edges) - 1):
        in_bin = positions == position
        if in_bin.any():
            table.append({
                "bin": position + 1,
                "rows": int(in_bin.sum()),
                "mean_predicted": float(scores[in_bin].mean()),
                "observed_rate": float(labels[in_bin].mean()),
            })
    return table


def evaluate(
    labels,
    scores,
    amounts,
    threshold: float,
    costs: CostModel,
    precision_target: float,
) -> dict:
    """The full scorecard for one model on one period."""
    labels, scores, amounts = _as_arrays(labels, scores, amounts)
    fraud_rate = float(labels.mean()) if len(labels) else 0.0

    return {
        "rows": len(labels),
        "fraud_rate": fraud_rate,
        **ranking_metrics(labels, scores),
        "brier": float(brier_score_loss(labels, np.clip(scores, 0.0, 1.0))),
        # The Brier score of always predicting the fraud rate: the bar to beat.
        "brier_prior": fraud_rate * (1 - fraud_rate),
        "recall_at_precision": recall_at_precision(labels, scores, precision_target),
        "precision_target": precision_target,
        **decision_metrics(labels, scores, amounts, threshold, costs),
    }
