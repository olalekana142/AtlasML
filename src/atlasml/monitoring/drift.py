"""Decide whether live traffic still looks like what the model was built on.

Three kinds of evidence, in the order they become available
-----------------------------------------------------------
1. **Data drift** (immediately): have the inputs changed? Each monitored field
   is compared with the model's reference sample.
2. **Prediction drift** (immediately): has the distribution of scores changed?
   This often moves before anyone has a single label.
3. **Performance** (weeks later): once true outcomes arrive, is the model
   actually getting worse?

The first two are early warnings. The third is the ground truth, but it is
slow, which is why all three are checked.

How drift is measured
---------------------
The Population Stability Index (PSI) compares two distributions bucket by
bucket. The usual reading is: below 0.1 stable, 0.1 to 0.2 a moderate shift,
above 0.2 a significant shift. Missing values get their own bucket, because in
this dataset a change in *how often a field is blank* is itself important.

The retraining decision uses PSI computed here, in plain NumPy, so the rule is
transparent and unit-tested. Evidently is used alongside it to produce a
detailed HTML report for a person to read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from atlasml.evaluation.metrics import ranking_metrics
from atlasml.features.builder import _tokens

# Proportions are floored at this value so an empty bucket cannot produce an
# infinite PSI.
EPSILON = 1e-4
TOP_CATEGORIES = 20


def _is_categorical(series: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)


def _numeric_shares(reference: pd.Series, current: pd.Series, bins: int):
    """Bucket two numeric columns on edges taken from the reference."""
    reference = pd.to_numeric(reference, errors="coerce")
    current = pd.to_numeric(current, errors="coerce")

    known = reference.dropna().to_numpy(dtype=np.float64)
    if len(known) == 0:
        edges = np.array([])
    else:
        # Interior quantile edges; duplicates collapse for columns with few values.
        edges = np.unique(np.quantile(known, np.linspace(0, 1, bins + 1)[1:-1]))

    def shares(values: pd.Series) -> np.ndarray:
        array = values.to_numpy(dtype=np.float64)
        missing = np.isnan(array)
        counts = np.bincount(
            np.searchsorted(edges, array[~missing], side="right"), minlength=len(edges) + 1)
        return np.append(counts, missing.sum()) / max(len(array), 1)

    return shares(reference), shares(current)


def _categorical_shares(reference: pd.Series, current: pd.Series):
    """Bucket two categorical columns on the reference's most common values."""
    reference, current = _tokens(reference), _tokens(current)
    top = list(reference.value_counts().head(TOP_CATEGORIES).index)

    def shares(values: pd.Series) -> np.ndarray:
        total = max(len(values), 1)
        counts = values.value_counts()
        known = np.array([counts.get(category, 0) for category in top], dtype=np.float64)
        missing = values.isna().sum()
        other = len(values) - known.sum() - missing
        return np.append(known, [other, missing]) / total

    return shares(reference), shares(current)


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI between a reference column and a current column. Zero means identical."""
    if len(reference) == 0 or len(current) == 0:
        return 0.0

    if _is_categorical(reference):
        expected, actual = _categorical_shares(reference, current)
    else:
        expected, actual = _numeric_shares(reference, current, bins)

    expected = np.clip(expected, EPSILON, None)
    actual = np.clip(actual, EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def data_drift_report(reference: pd.DataFrame, current: pd.DataFrame, settings: dict) -> dict:
    """Compare each monitored field, and the scores, between reference and live data."""
    bins = settings["bins"]
    features = [f for f in settings["monitored_features"] if f in reference.columns]

    rows = []
    for feature in features:
        # A field that no live request sent is entirely missing, which is drift.
        live = current[feature] if feature in current.columns else pd.Series(
            [np.nan] * len(current), dtype="float64")
        psi = population_stability_index(reference[feature], live, bins)
        rows.append({
            "feature": feature,
            "psi": round(psi, 6),
            "drifted": psi >= settings["feature_psi_threshold"],
            "reference_missing_rate": round(float(reference[feature].isna().mean()), 6),
            "current_missing_rate": round(float(live.isna().mean()), 6),
        })
    rows.sort(key=lambda row: (-row["psi"], row["feature"]))

    drifted_share = float(np.mean([row["drifted"] for row in rows])) if rows else 0.0
    score_psi = population_stability_index(reference["score"], current["score"], bins)

    return {
        "features_monitored": len(rows),
        "features_drifted": int(sum(row["drifted"] for row in rows)),
        "drifted_share": round(drifted_share, 6),
        "data_drift": drifted_share >= settings["drifted_feature_share_threshold"],
        "score_psi": round(score_psi, 6),
        "score_drift": score_psi >= settings["score_psi_threshold"],
        "reference_mean_score": round(float(reference["score"].mean()), 6),
        "current_mean_score": round(float(current["score"].mean()), 6),
        "features": rows,
    }


def performance_report(labelled: pd.DataFrame, policy: dict, settings: dict) -> dict:
    """Measure live performance on predictions whose true outcome is known."""
    rows = len(labelled)
    report = {
        "labelled_predictions": rows,
        "enough_labels": rows >= settings["min_labelled"],
        "performance_drop": False,
    }
    if rows == 0:
        return report

    labels = labelled["is_fraud"].astype(int).to_numpy()
    flagged = labelled["flagged"].astype(bool).to_numpy()
    caught = int((flagged & (labels == 1)).sum())
    report.update({
        "fraud_rate": round(float(labels.mean()), 6),
        "precision": round(caught / flagged.sum(), 6) if flagged.any() else 0.0,
        "recall": round(caught / labels.sum(), 6) if labels.any() else 0.0,
        **{k: round(v, 6) for k, v in ranking_metrics(labels, labelled["score"]).items()},
    })

    expected = policy["test_metrics"]["pr_auc"]
    report["expected_pr_auc"] = round(expected, 6)
    live = report["pr_auc"]
    if report["enough_labels"] and np.isfinite(live):
        report["performance_drop"] = bool(live < settings["min_pr_auc_ratio"] * expected)
    return report


def operations_report(current: pd.DataFrame, settings: dict) -> dict:
    """Summarise service health from the prediction log."""
    if current.empty:
        return {"predictions": 0}
    latency = current["latency_ms"].to_numpy(dtype=np.float64)
    p95 = float(np.percentile(latency, 95))
    return {
        "predictions": len(current),
        "flagged_rate": round(float(current["flagged"].astype(bool).mean()), 6),
        "latency_ms_p50": round(float(np.percentile(latency, 50)), 3),
        "latency_ms_p95": round(p95, 3),
        "latency_within_budget": p95 <= settings["max_p95_latency_ms"],
    }


def retraining_decision(data: dict, performance: dict, rules: dict) -> dict:
    """Apply the retraining rules and say which findings triggered them."""
    reasons = []
    if rules["on_data_drift"] and data["data_drift"]:
        reasons.append(
            f"data drift: {data['features_drifted']} of {data['features_monitored']} "
            "monitored features shifted")
    if rules["on_score_drift"] and data["score_drift"]:
        reasons.append(f"prediction drift: score PSI {data['score_psi']:.3f}")
    if rules["on_performance_drop"] and performance.get("performance_drop"):
        reasons.append(
            f"performance drop: live PR-AUC {performance['pr_auc']:.3f} against "
            f"{performance['expected_pr_auc']:.3f} expected")
    return {"triggered": bool(reasons), "reasons": reasons}


def save_evidently_report(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str], path: Path
) -> str:
    """Write Evidently's data drift report as HTML and return a status message.

    This report is for people. It never decides anything, so if it cannot be
    produced the monitoring run still completes and says why.
    """
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        shared = [f for f in features if f in reference.columns and f in current.columns]
        shared.append("score")

        def prepare(frame: pd.DataFrame) -> pd.DataFrame:
            prepared = frame[shared].copy()
            for column in shared:
                if _is_categorical(reference[column]):
                    prepared[column] = _tokens(prepared[column]).fillna("missing").astype(str)
                else:
                    prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
            return prepared

        categorical = [c for c in shared if _is_categorical(reference[c])]
        definition = DataDefinition(
            numerical_columns=[c for c in shared if c not in categorical],
            categorical_columns=categorical,
        )
        snapshot = Report([DataDriftPreset()]).run(
            Dataset.from_pandas(prepare(current), data_definition=definition),
            Dataset.from_pandas(prepare(reference), data_definition=definition),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(path))
        return f"saved to {path}"
    except Exception as error:  # noqa: BLE001 - a report failure must not stop monitoring
        return f"not produced: {type(error).__name__}: {error}"
