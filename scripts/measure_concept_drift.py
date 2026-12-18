"""Settle the open row in the validation-to-test table: is there concept drift?

The headline model's PR-AUC falls from 0.673 on validation to 0.531 on test.
Input drift was near zero and the validation score was tuned, so most of the
fall is a flattered validation number. What stayed open was concept drift: did
the mapping from features to fraud, P(Y|X), actually move?

What this script does
---------------------
1. Fit the feature builder and a LightGBM on the TRAIN period only, exactly as
   the pipeline does, so neither validation nor test influenced the model.
2. Use the model's raw score (its estimate of P(Y|X)) to bin rows, and compare
   the fraud rate within each bin across periods
   (see atlasml.evaluation.concept_drift).
3. Report three comparisons so the result can be judged against noise:
     * within validation (early vs late half) -- a no-drift noise floor;
     * validation vs test -- the question;
     * within test (early vs late half) -- drift over the test period itself.

Reading it: if "validation vs test" is close to the within-validation noise
floor, concept drift is negligible and the validation-to-test fall is the
tuning bias, as suspected. If it is clearly larger, the mapping shifted.

Usage
-----
    python scripts/measure_concept_drift.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atlasml.config import load_configs, resolve_path
from atlasml.evaluation.concept_drift import conditional_fraud_rates
from atlasml.models.candidates import train_candidate
from atlasml.models.training import make_feature_builder, prepare_data


def _split_in_time_half(frame, time_column):
    """Split a period into its earlier and later halves by transaction time."""
    midpoint = frame[time_column].median()
    return frame[frame[time_column] <= midpoint], frame[frame[time_column] > midpoint]


def measure_concept_drift(configs: dict | None = None) -> dict:
    """Train a train-only model and measure P(Y|X) stability across periods."""
    configs = configs or load_configs()
    time_column = configs["data"]["columns"]["time"]
    target = configs["data"]["columns"]["target"]

    data = prepare_data(configs)
    builder = make_feature_builder(configs).fit(data.train)

    spec = configs["model"]["candidates"]["lightgbm"]
    estimator, details = train_candidate(
        spec,
        builder.transform(data.train), data.labels(data.train),
        builder.transform(data.validation), data.labels(data.validation),
    )

    def score(frame):
        return estimator.predict_proba(builder.transform(frame))[:, 1]

    def labels(frame):
        return frame[target].to_numpy().astype(int)

    val_early, val_late = _split_in_time_half(data.validation, time_column)
    test_early, test_late = _split_in_time_half(data.test, time_column)

    comparisons = {
        # A no-drift noise floor: two halves of the same (validation) period.
        "within_validation": conditional_fraud_rates(
            score(val_early), labels(val_early), score(val_late), labels(val_late)),
        # The open question: does a validation score mean the same on test?
        "validation_vs_test": conditional_fraud_rates(
            score(data.validation), data.labels(data.validation),
            score(data.test), data.labels(data.test)),
        # Drift over the test period itself.
        "within_test": conditional_fraud_rates(
            score(test_early), labels(test_early), score(test_late), labels(test_late)),
    }

    floor = comparisons["within_validation"]["weighted_mean_abs_rate_diff"]
    observed = comparisons["validation_vs_test"]["weighted_mean_abs_rate_diff"]
    return {
        "model": "lightgbm (train period only)",
        "best_iteration": details.get("best_iteration"),
        "rows": {"train": len(data.train), "validation": len(data.validation),
                 "test": len(data.test)},
        "summary": {
            "noise_floor_within_validation": floor,
            "validation_vs_test": observed,
            "ratio_to_floor": round(observed / floor, 2) if floor else None,
            "within_test": comparisons["within_test"]["weighted_mean_abs_rate_diff"],
        },
        "comparisons": comparisons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("artifacts/concept_drift.json"))
    args = parser.parse_args()

    report = measure_concept_drift()

    output = args.output if args.output.is_absolute() else resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    s = report["summary"]
    print(f"Rows: train {report['rows']['train']:,}  "
          f"validation {report['rows']['validation']:,}  test {report['rows']['test']:,}")
    print(f"Noise floor (within validation): {s['noise_floor_within_validation']}")
    print(f"Validation vs test:              {s['validation_vs_test']}  "
          f"({s['ratio_to_floor']}x the floor)")
    print(f"Within test (early vs late):     {s['within_test']}")
    print(f"Saved to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
