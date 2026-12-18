"""The training pipeline: from the validated table to a promote-or-reject decision.

The steps, and what each one is allowed to look at
--------------------------------------------------
    1. Load the table and cut it into train / validation / test by time.
    2. Learn the feature definitions from the TRAIN period only.
    3. Train every candidate on TRAIN.
    4. On VALIDATION: stop boosting early, calibrate the scores, choose the
       cost-minimising threshold, and pick the best candidate.
    5. Score the winner (and the simple baseline) on TEST, with the threshold
       already frozen. This is the first and only time TEST is used.
    6. Quality gates: is the winner good enough in absolute terms?
    7. Promotion check: is it better than the current champion on the same TEST rows?
    8. Register and promote it, or record why it was rejected.

Only the selected candidate ever touches the test period. If every candidate
were scored on it and the best one kept, the reported number would be biased
upwards by that very act of choosing.

Everything is logged to MLflow: one run per candidate, with the selected run
also carrying the test scorecard, the verdicts and the model itself.

Usage
-----
    python -m atlasml.models.training
    python -m atlasml.models.training --candidates logistic_regression lightgbm
    python -m atlasml.models.training --as-of-fraction 0.8 --no-promote
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from atlasml.config import load_configs, resolve_path
from atlasml.data.loading import file_sha256, load_table
from atlasml.data.splits import SplitBoundaries, compute_boundaries, temporal_split
from atlasml.evaluation.gates import Verdict, check_promotion, check_quality_gates
from atlasml.evaluation.metrics import (
    CostModel,
    calibration_table,
    choose_threshold,
    evaluate,
    ranking_metrics,
)
from atlasml.features.builder import FeatureBuilder
from atlasml.lineage.model_lineage import training_lineage_tags
from atlasml.models.candidates import feature_importance, train_candidate
from atlasml.models.fraud_model import FraudModel, fit_calibrator
from atlasml.registry.model_registry import (
    POLICY_ARTIFACT,
    REFERENCE_ARTIFACT,
    ModelRegistry,
)
from atlasml.tracking.experiments import (
    configure_tracking,
    flatten,
    log_json,
    log_metrics,
    log_table,
)

logger = logging.getLogger(__name__)


@dataclass
class TrainingData:
    """The three time periods, plus what is needed to describe them later."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    boundaries: SplitBoundaries
    dataset_sha256: str
    columns: dict

    def labels(self, part: pd.DataFrame) -> np.ndarray:
        return part[self.columns["target"]].to_numpy().astype(int)

    def amounts(self, part: pd.DataFrame) -> np.ndarray:
        return part[self.columns["amount"]].to_numpy(dtype=np.float64)


@dataclass
class CandidateResult:
    """One trained candidate and how it did on the validation period."""

    name: str
    spec: dict
    estimator: object
    calibrator: object
    threshold: float
    selection_score: float
    validation_metrics: dict
    validation_probabilities: np.ndarray
    fit_seconds: float
    run_id: str
    details: dict = field(default_factory=dict)


# --------------------------------------------------------------------- steps

def prepare_data(
    configs: dict,
    frame: pd.DataFrame | None = None,
    as_of_fraction: float | None = None,
) -> TrainingData:
    """Load the training table (unless one is supplied) and split it by time."""
    data_config = configs["data"]
    columns = data_config["columns"]
    split = data_config["split"]

    if frame is None:
        path = resolve_path(data_config["paths"]["training_table"])
        dataset_sha256 = file_sha256(path)
        frame = load_table(path)
    else:
        # A frame passed in directly (tests, experiments) has no file to hash.
        dataset_sha256 = "in-memory"

    boundaries = compute_boundaries(
        frame[columns["time"]],
        train_fraction=split["train_fraction"],
        validation_fraction=split["validation_fraction"],
        as_of_fraction=as_of_fraction if as_of_fraction is not None else split["as_of_fraction"],
    )
    train, validation, test = temporal_split(frame, columns["time"], boundaries)
    return TrainingData(train, validation, test, boundaries, dataset_sha256, columns)


def make_feature_builder(configs: dict) -> FeatureBuilder:
    """Create an unfitted feature builder from the config files."""
    settings = configs["model"]["features"]
    columns = configs["data"]["columns"]
    return FeatureBuilder(
        drop_columns=tuple(settings["drop_columns"]),
        time_column=columns["time"],
        amount_column=columns["amount"],
        identity_flag=columns["identity_flag"],
        identity_prefixes=tuple(columns["identity_prefixes"]),
        identity_extra=tuple(columns["identity_extra"]),
        max_missing_rate=settings["max_missing_rate"],
        rare_category_min_count=settings["rare_category_min_count"],
        min_indicator_missing_rate=settings["min_indicator_missing_rate"],
        frequency_encode=tuple(settings["frequency_encode"]),
    )


def cost_model(configs: dict) -> CostModel:
    costs = configs["training"]["costs"]
    return CostModel(costs["review_cost"], costs["missed_fraud_multiplier"])


def train_all_candidates(
    data: TrainingData,
    builder: FeatureBuilder,
    configs: dict,
    pipeline_id: str,
    only: list[str] | None = None,
) -> list[CandidateResult]:
    """Train each candidate and judge it on the validation period.

    Each candidate gets its own MLflow run holding its settings and validation
    scorecard, so candidates can be compared side by side in the MLflow UI.
    """
    training_config = configs["training"]
    costs = cost_model(configs)
    precision_target = training_config["evaluation"]["precision_target"]
    selection_metric = training_config["evaluation"]["selection_metric"]
    calibrate = configs["model"].get("calibration", "isotonic") == "isotonic"

    candidates = configs["model"]["candidates"]
    if only:
        unknown = sorted(set(only) - set(candidates))
        if unknown:
            raise ValueError(f"Unknown candidates: {unknown}. Available: {sorted(candidates)}")
        candidates = {name: candidates[name] for name in only}

    X_train = builder.transform(data.train)
    X_validation = builder.transform(data.validation)
    y_train, y_validation = data.labels(data.train), data.labels(data.validation)
    amounts_validation = data.amounts(data.validation)

    results = []
    for name, spec in candidates.items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags({
                "pipeline_id": pipeline_id,
                "candidate": name,
                "candidate_type": spec["type"],
                "dataset_sha256": data.dataset_sha256,
            })

            started = time.perf_counter()
            estimator, details = train_candidate(
                spec, X_train, y_train, X_validation, y_validation)
            fit_seconds = time.perf_counter() - started

            raw = estimator.predict_proba(X_validation)[:, 1]
            # Candidates are ranked on their raw scores, so calibration (which is
            # fitted on these same rows) cannot influence which one wins.
            selection_score = ranking_metrics(y_validation, raw)[selection_metric]

            calibrator = fit_calibrator(raw, y_validation) if calibrate else None
            probabilities = calibrator.predict(raw) if calibrator is not None else raw

            threshold = choose_threshold(y_validation, probabilities, amounts_validation, costs)
            metrics = evaluate(
                y_validation, probabilities, amounts_validation, threshold, costs, precision_target)

            mlflow.log_params({
                **flatten(spec.get("params") or {}, prefix="model."),
                **flatten(data.boundaries.to_dict(), prefix="split."),
                **flatten(builder.summary(), prefix="features."),
                "costs.review_cost": costs.review_cost,
                "costs.missed_fraud_multiplier": costs.missed_fraud_multiplier,
                "calibration": "isotonic" if calibrate else "none",
                "rows.train": len(data.train),
                "rows.validation": len(data.validation),
                "rows.test": len(data.test),
            })
            log_metrics(metrics, prefix="validation")
            mlflow.log_metrics({
                "validation.selection_score": float(np.nan_to_num(selection_score)),
                "fit_seconds": fit_seconds,
                **{f"training.{k}": float(v) for k, v in details.items()},
            })

            logger.info(
                "%-20s validation PR-AUC %.4f  ROC-AUC %.4f  cost/1000 %.1f  (%.0fs)",
                name, metrics["pr_auc"], metrics["roc_auc"], metrics["cost_per_1000"],
                fit_seconds,
            )
            results.append(CandidateResult(
                name=name, spec=spec, estimator=estimator, calibrator=calibrator,
                threshold=threshold, selection_score=float(selection_score),
                validation_metrics=metrics, validation_probabilities=probabilities,
                fit_seconds=fit_seconds, run_id=run.info.run_id, details=details,
            ))
    return results


def select_best(results: list[CandidateResult]) -> CandidateResult:
    """Pick the candidate with the best validation selection score."""
    scored = [r for r in results if np.isfinite(r.selection_score)]
    if not scored:
        raise RuntimeError("No candidate produced a usable validation score.")
    return max(scored, key=lambda r: r.selection_score)


def score_on_test(model: FraudModel, threshold: float, data: TrainingData, configs: dict) -> dict:
    """Score a model on the test period with an already-frozen threshold."""
    probabilities = model.fraud_probability(data.test)
    return evaluate(
        data.labels(data.test), probabilities, data.amounts(data.test), threshold,
        cost_model(configs), configs["training"]["evaluation"]["precision_target"],
    )


def champion_scorecard(
    registry: ModelRegistry, data: TrainingData, configs: dict
) -> tuple[dict | None, dict]:
    """Score the current champion on this run's test period, if that is fair.

    The comparison is only valid if the champion never saw these test rows. A
    champion that was fitted on data reaching into this test period would have
    an unfair advantage, so in that case no comparison is made.

    Returns the champion's scorecard (or None) and a note explaining the outcome.
    """
    champion = registry.load_champion()
    if champion is None:
        return None, {"champion_version": None, "comparison": "no champion exists yet"}

    champion_fitted_until = champion.policy["boundaries"]["validation_end"]
    if champion_fitted_until > data.boundaries.validation_end:
        return None, {
            "champion_version": champion.version,
            "comparison": "skipped: the champion was fitted on data inside this test period",
        }

    metrics = score_on_test(champion.model, champion.threshold, data, configs)
    return metrics, {"champion_version": champion.version, "comparison": "same test period"}


def build_reference_sample(
    data: TrainingData, probabilities: np.ndarray, configs: dict
) -> pd.DataFrame:
    """Save what "normal" looked like when this model was built.

    A random sample of validation-period rows (the most recent data the model
    was tuned on) with the model's score for each. Drift monitoring compares
    live traffic against this.
    """
    monitored = configs["monitoring"]["drift"]["monitored_features"]
    keep = [c for c in dict.fromkeys(monitored + [data.columns["amount"]])
            if c in data.validation.columns]
    reference = data.validation[keep].copy()
    reference["score"] = probabilities

    rows = min(configs["training"]["reference_sample_rows"], len(reference))
    return reference.sample(n=rows, random_state=configs["training"]["random_state"])


def _pip_requirements() -> list[str]:
    """Pin the libraries a saved model needs to be loaded again."""
    import lightgbm
    import sklearn
    import xgboost

    return [
        f"scikit-learn=={sklearn.__version__}",
        f"lightgbm=={lightgbm.__version__}",
        f"xgboost=={xgboost.__version__}",
        f"pandas=={pd.__version__}",
        f"numpy=={np.__version__}",
    ]


# ------------------------------------------------------------------ pipeline

def run_training(
    configs: dict | None = None,
    frame: pd.DataFrame | None = None,
    as_of_fraction: float | None = None,
    candidates: list[str] | None = None,
    promote: bool = True,
    tracking_uri: str | None = None,
    report_dir: Path | None = None,
) -> dict:
    """Run the whole training pipeline and return a summary of what happened.

    Args:
        configs: All config sections. Loaded from `configs/` if omitted.
        frame: Train on this table instead of the one named in the data config.
        as_of_fraction: Use only the earliest share of the table, as if training
            at an earlier date.
        candidates: Train only these candidates. Trains all of them if omitted.
        promote: If False, stop before registering, whatever the verdicts say.
        tracking_uri: MLflow location. Uses the configured default if omitted.
        report_dir: Where to write `last_run.json`. Defaults to `artifacts/training`.

    Returns:
        A summary including the decision: "promoted", "rejected_quality_gates",
        "rejected_not_better_than_champion" or "passed_not_promoted".
    """
    configs = configs or load_configs()
    training_config = configs["training"]
    pipeline_id = uuid.uuid4().hex[:12]

    configure_tracking(tracking_uri, training_config["tracking"])
    registry = ModelRegistry(training_config["tracking"]["registered_model_name"], tracking_uri)

    data = prepare_data(configs, frame, as_of_fraction)
    logger.info(
        "Rows: train %d, validation %d, test %d",
        len(data.train), len(data.validation), len(data.test),
    )

    # Feature definitions are learned from the training period only.
    builder = make_feature_builder(configs).fit(data.train)

    results = train_all_candidates(data, builder, configs, pipeline_id, only=candidates)
    best = select_best(results)
    logger.info("Selected candidate: %s", best.name)

    model = FraudModel(builder, best.estimator, best.calibrator, name=best.name)
    test_metrics = score_on_test(model, best.threshold, data, configs)

    # The simple baseline is scored on the same test rows, for the "is it worth
    # the complexity?" gate.
    baseline_name = configs["model"].get("baseline_candidate")
    baseline = next((r for r in results if r.name == baseline_name), None)
    baseline_metrics = None
    if baseline is not None and baseline.name != best.name:
        baseline_model = FraudModel(builder, baseline.estimator, baseline.calibrator)
        baseline_metrics = score_on_test(baseline_model, baseline.threshold, data, configs)

    champion_metrics, champion_note = champion_scorecard(registry, data, configs)

    gate_verdict = check_quality_gates(
        test_metrics, baseline_metrics, training_config["quality_gates"])
    promotion_verdict = check_promotion(
        test_metrics, champion_metrics, training_config["promotion"])
    if champion_note["champion_version"] is not None and champion_metrics is None:
        # A champion exists but could not be compared fairly. Do not replace a
        # production model on the strength of a comparison we could not make.
        promotion_verdict = Verdict(passed=False, results=[])

    if not gate_verdict.passed:
        decision = "rejected_quality_gates"
    elif not promotion_verdict.passed:
        decision = "rejected_not_better_than_champion"
    elif not promote:
        decision = "passed_not_promoted"
    else:
        decision = "promoted"

    policy = {
        "model_name": registry.model_name,
        "candidate": best.name,
        "threshold": best.threshold,
        "costs": training_config["costs"],
        "precision_target": training_config["evaluation"]["precision_target"],
        "boundaries": data.boundaries.to_dict(),
        "dataset_sha256": data.dataset_sha256,
        "input_columns": model.input_columns,
        "validation_metrics": best.validation_metrics,
        "test_metrics": test_metrics,
        "pipeline_id": pipeline_id,
        "run_id": best.run_id,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    version = None
    with mlflow.start_run(run_id=best.run_id):
        mlflow.set_tags({"selected": "true", "decision": decision})
        log_metrics(test_metrics, prefix="test")
        if baseline_metrics is not None:
            log_metrics(baseline_metrics, prefix="baseline_test")
        if champion_metrics is not None:
            log_metrics(champion_metrics, prefix="champion_test")

        log_json({r.name: r.validation_metrics for r in results},
                 "reports/validation_scorecards.json")
        log_json(test_metrics, "reports/test_scorecard.json")
        log_json(
            calibration_table(
                data.labels(data.test), model.fraud_probability(data.test),
                training_config["evaluation"]["calibration_bins"]),
            "reports/test_calibration.json",
        )
        log_json(gate_verdict.to_dict(), "reports/quality_gates.json")
        log_json({**promotion_verdict.to_dict(), **champion_note}, "reports/promotion.json")
        log_json(feature_importance(best.estimator, builder.feature_names_out_),
                 "reports/feature_importance.json")
        log_json(builder.feature_names_out_, "features/feature_names.json")
        log_json(policy, POLICY_ARTIFACT)
        log_table(
            build_reference_sample(data, best.validation_probabilities, configs),
            REFERENCE_ARTIFACT,
        )

        # A model that failed the gates is not worth storing; its scorecard and
        # the reasons for rejection are already recorded above.
        if gate_verdict.passed:
            logged = mlflow.sklearn.log_model(
                model,
                name="model",
                serialization_format="cloudpickle",
                pip_requirements=_pip_requirements(),
            )
            if decision == "promoted":
                # Lineage tags tie this version to the exact data (DVC hash,
                # dataset SHA-256, split boundaries) and code (git commit) it
                # was trained on, so the data-to-model chain stays auditable.
                lineage_tags = training_lineage_tags(
                    resolve_path(configs["data"]["paths"]["training_table"]),
                    data.boundaries.to_dict(),
                    data.dataset_sha256,
                )
                version = registry.register(logged.model_uri, tags={
                    "candidate": best.name,
                    "pipeline_id": pipeline_id,
                    "test_pr_auc": round(test_metrics["pr_auc"], 6),
                    "test_cost_per_1000": round(test_metrics["cost_per_1000"], 2),
                    "threshold": best.threshold,
                    **lineage_tags,
                })
                registry.promote(version)
                mlflow.set_tag("registered_version", version)

    summary = {
        "pipeline_id": pipeline_id,
        "decision": decision,
        "selected_candidate": best.name,
        "registered_version": version,
        "run_id": best.run_id,
        "boundaries": data.boundaries.to_dict(),
        "dataset_sha256": data.dataset_sha256,
        "rows": {"train": len(data.train), "validation": len(data.validation),
                 "test": len(data.test)},
        "candidates": {
            r.name: {
                "validation_pr_auc": r.validation_metrics["pr_auc"],
                "validation_roc_auc": r.validation_metrics["roc_auc"],
                "validation_cost_per_1000": r.validation_metrics["cost_per_1000"],
                "selection_score": r.selection_score,
                "fit_seconds": round(r.fit_seconds, 1),
            }
            for r in results
        },
        "test_metrics": test_metrics,
        "baseline_test_metrics": baseline_metrics,
        "champion_test_metrics": champion_metrics,
        "champion": champion_note,
        "quality_gates": gate_verdict.to_dict(),
        "promotion": promotion_verdict.to_dict(),
        "rejection_reasons": gate_verdict.failures + promotion_verdict.failures,
    }

    report_dir = Path(report_dir) if report_dir else resolve_path("artifacts/training")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "last_run.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")

    logger.info("Decision: %s", decision)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    parser = argparse.ArgumentParser(description="Train, evaluate and (maybe) promote a model.")
    parser.add_argument("--candidates", nargs="+", default=None,
                        help="Train only these candidates.")
    parser.add_argument("--as-of-fraction", type=float, default=None,
                        help="Use only the earliest share of the data (0-1).")
    parser.add_argument("--no-promote", action="store_true",
                        help="Evaluate and log, but never change the champion.")
    args = parser.parse_args()

    summary = run_training(
        as_of_fraction=args.as_of_fraction,
        candidates=args.candidates,
        promote=not args.no_promote,
    )

    print(f"\nDecision: {summary['decision']}  (selected: {summary['selected_candidate']})")
    for name, scores in summary["candidates"].items():
        print(f"  {name:<20} validation PR-AUC {scores['validation_pr_auc']:.4f}"
              f"  ROC-AUC {scores['validation_roc_auc']:.4f}")
    test = summary["test_metrics"]
    print(f"Test: PR-AUC {test['pr_auc']:.4f}  ROC-AUC {test['roc_auc']:.4f}  "
          f"precision {test['precision']:.3f}  recall {test['recall']:.3f}  "
          f"cost saved {test['cost_saving_share']:.1%}")
    for reason in summary["rejection_reasons"]:
        print(f"  not passed -> {reason}")


if __name__ == "__main__":
    main()
