"""Decide whether a candidate model is good enough, and whether it should replace the champion.

Two separate questions, asked in order
--------------------------------------
1. **Quality gates: is it good?** Absolute standards from
   `configs/training.yaml`. A candidate that fails any gate is rejected even if
   there is no current model to compare with. This is what stops a broken
   training run from reaching production just because it is "the newest".

2. **Promotion: is it better?** If a champion already exists, the candidate
   must beat it on the same test period. "Good" is not enough to justify the
   risk of changing a production model.

Both functions are pure: they take numbers and return a verdict with the
reasons. They touch no files and no services, so every rule can be unit-tested
in milliseconds, and the verdict that is logged is exactly the one that was
acted on.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class GateResult:
    """One rule, the value it was checked against, and whether it passed."""

    name: str
    passed: bool
    value: float
    requirement: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Verdict:
    """The outcome of a set of rules."""

    passed: bool
    results: list[GateResult] = field(default_factory=list)

    @property
    def failures(self) -> list[str]:
        return [f"{r.name}: {r.value:.4f} (needs {r.requirement})"
                for r in self.results if not r.passed]

    def to_dict(self) -> dict:
        return {"passed": self.passed, "results": [r.to_dict() for r in self.results]}


def _at_least(name: str, value: float, minimum: float) -> GateResult:
    # A NaN metric fails: "could not be measured" must never count as a pass.
    return GateResult(name, bool(value >= minimum), float(value), f">= {minimum:.4f}")


def _at_most(name: str, value: float, maximum: float) -> GateResult:
    return GateResult(name, bool(value <= maximum), float(value), f"<= {maximum:.4f}")


def check_quality_gates(metrics: dict, baseline_metrics: dict | None, gates: dict) -> Verdict:
    """Check a candidate's test-period metrics against the absolute standards.

    Args:
        metrics: The candidate's scorecard (from `evaluation.metrics.evaluate`).
        baseline_metrics: The simple baseline's scorecard on the same period,
            or None if no baseline was trained.
        gates: The `quality_gates` section of the training config.
    """
    results = [
        _at_least("pr_auc", metrics["pr_auc"], gates["min_pr_auc"]),
        _at_least("roc_auc", metrics["roc_auc"], gates["min_roc_auc"]),
        _at_least(
            "recall_at_precision",
            metrics["recall_at_precision"],
            gates["min_recall_at_precision"],
        ),
        _at_most(
            "brier",
            metrics["brier"],
            gates["max_brier_vs_prior_ratio"] * metrics["brier_prior"],
        ),
        _at_least(
            "cost_saving_share", metrics["cost_saving_share"], gates["min_cost_saving_share"]
        ),
    ]

    if baseline_metrics is not None:
        results.append(_at_least(
            "pr_auc_lift_over_baseline",
            metrics["pr_auc"] - baseline_metrics["pr_auc"],
            gates["min_pr_auc_lift_over_baseline"],
        ))

    return Verdict(passed=all(r.passed for r in results), results=results)


def check_promotion(
    candidate_metrics: dict,
    champion_metrics: dict | None,
    rules: dict,
) -> Verdict:
    """Decide whether a candidate should replace the champion.

    Both scorecards must come from the same test period. With no champion, any
    candidate that passed the quality gates is promoted.

    Args:
        candidate_metrics: The candidate's scorecard.
        champion_metrics: The current champion's scorecard on the same rows,
            or None if there is no champion yet.
        rules: The `promotion` section of the training config.
    """
    if champion_metrics is None:
        return Verdict(passed=True, results=[
            GateResult("no_existing_champion", True, 1.0, "first model is promoted"),
        ])

    results = [
        _at_least(
            "pr_auc_improvement",
            candidate_metrics["pr_auc"] - champion_metrics["pr_auc"],
            rules["min_pr_auc_improvement"],
        ),
        _at_most(
            "cost_per_1000",
            candidate_metrics["cost_per_1000"],
            champion_metrics["cost_per_1000"] * (1 + rules["max_cost_regression"]),
        ),
    ]
    return Verdict(passed=all(r.passed for r in results), results=results)
