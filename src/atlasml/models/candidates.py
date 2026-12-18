"""Build and train the candidate models named in `configs/model.yaml`.

Why several candidates, and why baselines
-----------------------------------------
A fraud score of "0.47 PR-AUC" means nothing on its own. It only becomes a
result next to the alternatives:

* **prior_baseline** predicts the same fraud rate for everyone. It is the floor.
* **logistic_regression** is the simplest real model. If gradient boosting
  cannot clearly beat it, the extra complexity is not earning its keep.
* **isolation_forest** never sees a label. It answers "how far does treating
  fraud as plain anomaly detection get us?"
* **lightgbm** and **xgboost** are the serious contenders.

All of them receive the same feature table and are scored on the same
validation period, so the comparison is fair.

Cost sensitivity
----------------
Fraud is about 3.5% of rows. The boosted models and the logistic regression
weight fraud rows more heavily so they are not rewarded for ignoring them.
That weighting inflates the raw scores, which is why the selected model is
calibrated afterwards (see `fraud_model.py`).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def thread_limit() -> int | None:
    """An optional cap on model threads, read from ``ATLASML_MAX_THREADS``.

    Each worker thread in the boosted models keeps its own working copy of part
    of the data, so thread count drives peak memory as well as speed. The
    memory-constrained trainer container sets this to run with fewer threads;
    on the host it is unset, so the published results (produced at the
    configured ``n_jobs``) are reproduced exactly. An absent, non-integer or
    non-positive value means "no cap".
    """
    raw = os.environ.get("ATLASML_MAX_THREADS")
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _apply_thread_limit(params: dict) -> dict:
    """Lower ``n_jobs`` to the thread limit if one is set. Never raises it.

    Applied only to models that accept ``n_jobs``. ``-1`` or an unset value
    means "all cores", so a cap always replaces it; a positive value is capped.
    """
    cap = thread_limit()
    if cap is None:
        return params
    params = dict(params)
    current = params.get("n_jobs")
    params["n_jobs"] = cap if current is None or current <= 0 else min(current, cap)
    return params


def signed_log1p(values):
    """Compress heavy-tailed values while keeping their sign.

    Several features run from 0 into the hundreds of thousands. A linear model
    is dominated by such values unless they are squashed first.
    """
    return np.sign(values) * np.log1p(np.abs(values))


def _linear_preprocessing() -> list[tuple[str, object]]:
    """Steps a linear or distance-based model needs and tree models do not."""
    return [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("compress", FunctionTransformer(signed_log1p, validate=False)),
        ("scale", StandardScaler()),
    ]


class AnomalyScoreClassifier(ClassifierMixin, BaseEstimator):
    """Wrap an Isolation Forest so it can be compared like a classifier.

    The forest is fitted without labels. Its anomaly score is rescaled to the
    0-1 range using the training scores, so "more anomalous" reads as "more
    likely fraud". The result is a ranking, not a calibrated probability.
    """

    def __init__(self, n_estimators=200, max_samples=4096, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        self.forest_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=min(self.max_samples, len(X)),
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        ).fit(X)
        scores = -self.forest_.score_samples(X)
        self.low_, self.high_ = np.quantile(scores, [0.001, 0.999])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X) -> np.ndarray:
        scores = -self.forest_.score_samples(X)
        scaled = np.clip((scores - self.low_) / max(self.high_ - self.low_, 1e-12), 0.0, 1.0)
        return np.column_stack([1.0 - scaled, scaled])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_candidate(
    spec: dict,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_validation: pd.DataFrame,
    y_validation: np.ndarray,
) -> tuple[object, dict]:
    """Train one candidate on already-built features.

    Args:
        spec: The candidate's entry from `configs/model.yaml`.
        X_train, y_train: Training-period features and labels.
        X_validation, y_validation: Validation-period features and labels. Only
            the boosted models use them here, to decide when to stop adding trees.

    Returns:
        The fitted estimator (it has `predict_proba`) and a dictionary of
        details worth logging, such as how many trees were kept.
    """
    kind = spec["type"]
    params = dict(spec.get("params") or {})
    details: dict = {}

    if kind == "dummy":
        model = DummyClassifier(strategy="prior").fit(X_train, y_train)

    elif kind == "logistic_regression":
        model = Pipeline(
            _linear_preprocessing() + [("model", LogisticRegression(**params))]
        ).fit(X_train, y_train)

    elif kind == "isolation_forest":
        model = Pipeline(
            _linear_preprocessing()[:1]
            + [("model", AnomalyScoreClassifier(**_apply_thread_limit(params)))]
        ).fit(X_train)

    elif kind == "lightgbm":
        import lightgbm as lgb

        model = lgb.LGBMClassifier(objective="binary", verbose=-1, **_apply_thread_limit(params))
        model.fit(
            X_train,
            y_train,
            eval_X=X_validation,
            eval_y=y_validation,
            eval_metric="average_precision",
            callbacks=[
                # Stop when the validation score has not improved for a while,
                # and keep the number of trees that scored best.
                lgb.early_stopping(spec.get("early_stopping_rounds", 100), verbose=False),
            ],
        )
        details["best_iteration"] = int(model.best_iteration_ or params.get("n_estimators", 0))

    elif kind == "xgboost":
        import xgboost as xgb

        model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="aucpr",
            early_stopping_rounds=spec.get("early_stopping_rounds", 100),
            **_apply_thread_limit(params),
        )
        model.fit(X_train, y_train, eval_set=[(X_validation, y_validation)], verbose=False)
        details["best_iteration"] = int(model.best_iteration)

    else:
        raise ValueError(f"Unknown candidate type '{kind}'.")

    return model, details


def feature_importance(model, feature_names: list[str], top: int = 40) -> list[dict]:
    """Return the most important features for models that can report them.

    Importance is "gain": how much each feature improved the trees' splits.
    Models without such a measure return an empty list.
    """
    if hasattr(model, "booster_"):                     # LightGBM
        values = model.booster_.feature_importance(importance_type="gain")
    elif hasattr(model, "get_booster"):                # XGBoost
        scores = model.get_booster().get_score(importance_type="total_gain")
        values = np.array([scores.get(name, 0.0) for name in feature_names])
    else:
        return []

    total = float(np.sum(values)) or 1.0
    order = np.argsort(values)[::-1][:top]
    return [
        {"feature": feature_names[i], "gain_share": round(float(values[i]) / total, 6)}
        for i in order
        if values[i] > 0
    ]
