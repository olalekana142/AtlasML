"""The deployable unit: features, estimator and calibration in one object.

Why bundle them
---------------
A fitted estimator on its own is not something you can serve. It needs the
exact feature definitions it was trained with, and its scores need the
calibration that turns them into probabilities. Shipping those as separate
files invites the classic production bug where the API builds features one way
and the model was trained another.

`FraudModel` takes *raw* transactions in and gives calibrated fraud
probabilities out. It is saved as a single artifact in MLflow, so "model
version 7" always means one specific combination of all three parts.

The decision threshold is deliberately **not** inside this object. A threshold
is a business decision (how much review effort is fraud worth?) that can
change without retraining, so it is stored next to the model as a small JSON
"decision policy".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression

from atlasml.features.builder import FeatureBuilder


def fit_calibrator(raw_scores: np.ndarray, labels: np.ndarray) -> IsotonicRegression:
    """Learn a mapping from raw model scores to real probabilities.

    Isotonic regression fits a rising step function: it can correct any
    distortion as long as "higher score means more likely fraud" still holds,
    which is exactly what class weighting does to the scores. It is fitted on
    the validation period, never on the training rows the model memorised.
    """
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(raw_scores, labels)
    return calibrator


class FraudModel(ClassifierMixin, BaseEstimator):
    """Raw transactions in, calibrated fraud probabilities out.

    Args:
        features: A fitted `FeatureBuilder`.
        estimator: A fitted estimator with `predict_proba`.
        calibrator: Optional fitted calibrator applied to the fraud score.
        name: The candidate's name, for example "lightgbm".
    """

    def __init__(self, features: FeatureBuilder, estimator, calibrator=None, name="model"):
        self.features = features
        self.estimator = estimator
        self.calibrator = calibrator
        self.name = name
        # Both parts arrive already fitted, so the model is ready to use.
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        """Present for scikit-learn compatibility; the parts are fitted beforehand."""
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True

    @property
    def input_columns(self) -> list[str]:
        """The raw fields this model reads. Anything else in a request is unexpected."""
        return list(self.features.input_columns_)

    def raw_scores(self, X: pd.DataFrame) -> np.ndarray:
        """The estimator's uncalibrated fraud score for each row."""
        return self.score_features(self.features.transform(X))

    def score_features(self, features: pd.DataFrame) -> np.ndarray:
        """Uncalibrated fraud score for rows whose features are already built."""
        return self.estimator.predict_proba(features)[:, 1]

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        """Map raw scores to probabilities (a no-op if there is no calibrator)."""
        if self.calibrator is None:
            return np.asarray(raw_scores, dtype=np.float64)
        return self.calibrator.predict(np.asarray(raw_scores, dtype=np.float64))

    def fraud_probability(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of fraud for each raw transaction."""
        return self.calibrate(self.raw_scores(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        fraud = self.fraud_probability(X)
        return np.column_stack([1.0 - fraud, fraud])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Class labels at a neutral 0.5 cut-off. Real decisions use the stored policy."""
        return (self.fraud_probability(X) >= 0.5).astype(int)
