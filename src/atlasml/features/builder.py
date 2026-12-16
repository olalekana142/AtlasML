"""Turn raw transactions into model features, without leaking the future.

The rule this module enforces
-----------------------------
Everything that has to be *learned* from data (which categories exist, how
common a value is, which columns go missing together) is learned in `fit()`,
from the training period only. `transform()` then applies those fixed lessons
to any rows: validation, test, or a single live transaction arriving at the
API. Because the same object does both, training and serving cannot drift
apart.

What it produces
----------------
* **Numeric columns** are passed through as 32-bit floats. Missing values stay
  missing: tree models handle them natively, and the linear baseline adds its
  own imputation step.
* **Categorical columns** become integer codes ordered by how common each value
  was in training. Rare values share an "other" code, and a value never seen in
  training also maps to "other" instead of causing an error.
* **Frequency features** say how common a value was in training, which lets a
  model treat "a card number seen once" differently from "seen 10,000 times".
* **Missing-value indicators**: the audit showed that *whether* a field is
  filled in is one of the strongest fraud signals in this data, and that
  columns go missing in blocks. One indicator is created per block.
* **Time and amount features**: hour of day and day of week (from the time
  offset), the log of the amount, and the cents part of the amount.

Every one of these can be computed from a single transaction at the moment it
happens. There are deliberately no features that need other rows (for example
"this card's spending in the last hour"): those are powerful, but they need a
feature store that can answer the same question at serving time, which is a
later milestone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400

# Codes used for categorical values that are not a known, common category.
OTHER_CODE = 0
MISSING_CODE = -1


def _as_token(value) -> str:
    """Give a categorical value one canonical text form.

    The same flag arrives as a Python bool from Parquet, as true/false from
    JSON, and sometimes as text. They must all map to the same category.
    """
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    return str(value)


def _tokens(series: pd.Series) -> pd.Series:
    """Canonical text form of a categorical column; missing values stay missing."""
    return series.astype(object).map(_as_token, na_action="ignore")


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Learn feature definitions from training data and apply them anywhere.

    Args:
        drop_columns: Columns that are never model inputs (identifier, label, raw time).
        time_column: Seconds-offset column used for hour and day features.
        amount_column: Transaction amount column.
        identity_flag: Name of the "has identity data" feature.
        identity_prefixes: Column name prefixes that mark identity fields.
        identity_extra: Other identity fields that do not share the prefix.
        max_missing_rate: Drop columns missing at least this often in training.
        rare_category_min_count: Categories rarer than this are grouped as "other".
        min_indicator_missing_rate: Smallest missing rate that earns an indicator.
        frequency_encode: Columns that also get a value-frequency feature.
    """

    def __init__(
        self,
        drop_columns=("TransactionID", "isFraud", "TransactionDT"),
        time_column="TransactionDT",
        amount_column="TransactionAmt",
        identity_flag="_has_identity",
        identity_prefixes=("id_",),
        identity_extra=("DeviceType", "DeviceInfo"),
        max_missing_rate=0.99,
        rare_category_min_count=50,
        min_indicator_missing_rate=0.01,
        frequency_encode=(),
    ):
        self.drop_columns = drop_columns
        self.time_column = time_column
        self.amount_column = amount_column
        self.identity_flag = identity_flag
        self.identity_prefixes = identity_prefixes
        self.identity_extra = identity_extra
        self.max_missing_rate = max_missing_rate
        self.rare_category_min_count = rare_category_min_count
        self.min_indicator_missing_rate = min_indicator_missing_rate
        self.frequency_encode = frequency_encode

    # ------------------------------------------------------------------ fit

    def fit(self, X: pd.DataFrame, y=None):
        """Learn the feature definitions. Call this with training-period rows only."""
        never_features = set(self.drop_columns) | {self.identity_flag}
        candidates = [c for c in X.columns if c not in never_features]

        prefixes = tuple(self.identity_prefixes)
        extra = set(self.identity_extra)
        self.identity_columns_ = [c for c in candidates if c.startswith(prefixes) or c in extra]

        # Drop columns that are almost entirely empty or hold a single value:
        # there is nothing in them for a model to learn from.
        missing_rate = X[candidates].isna().mean()
        informative = []
        for column in candidates:
            if missing_rate[column] >= self.max_missing_rate:
                continue
            if X[column].nunique(dropna=True) <= 1:
                continue
            informative.append(column)

        self.categorical_columns_ = [
            c for c in informative if not pd.api.types.is_numeric_dtype(X[c])
            or pd.api.types.is_bool_dtype(X[c])
        ]
        categorical = set(self.categorical_columns_)
        self.numeric_columns_ = [c for c in informative if c not in categorical]

        # Everything the builder needs to be given at prediction time.
        required_inputs = list(dict.fromkeys(
            informative + self.identity_columns_ + [self.time_column, self.amount_column]
        ))
        self.input_columns_ = [c for c in required_inputs if c in X.columns]

        self.category_codes_ = {c: self._learn_codes(X[c]) for c in self.categorical_columns_}

        self.frequency_columns_ = [c for c in self.frequency_encode if c in informative]
        # Remember which of these are numbers, so a live request is read the same way.
        self.frequency_is_numeric_ = {
            c: c not in categorical for c in self.frequency_columns_
        }
        self.value_frequencies_ = {
            c: (self._frequency_keys(X[c], self.frequency_is_numeric_[c]).value_counts()
                / len(X)).to_dict()
            for c in self.frequency_columns_
        }

        self.missing_groups_ = self._learn_missing_groups(X[informative], missing_rate)

        self.feature_names_out_ = self._feature_names()
        return self

    def _learn_codes(self, series: pd.Series) -> dict[str, int]:
        """Map each common category to a code: 1 for the most common, 2 for the next."""
        counts = _tokens(series).value_counts()
        common = counts[counts >= self.rare_category_min_count]
        # Sort by count, then by name, so the codes are the same on every run.
        ordered = sorted(common.items(), key=lambda item: (-item[1], item[0]))
        return {token: code for code, (token, _count) in enumerate(ordered, start=1)}

    @staticmethod
    def _frequency_keys(series: pd.Series, numeric: bool) -> pd.Series:
        """The lookup key for a frequency feature.

        Numbers are compared as 64-bit floats so that 150 from a JSON request
        and 150.0 from the training table are recognised as the same value.
        """
        if numeric:
            return pd.to_numeric(series, errors="coerce").astype("float64")
        return _tokens(series)

    def _learn_missing_groups(self, frame: pd.DataFrame, missing_rate: pd.Series) -> list[dict]:
        """Group columns that are missing on exactly the same training rows.

        One indicator per group captures the signal without adding hundreds of
        identical columns. The first column of a group stands in for all of them.
        """
        groups: dict[bytes, list[str]] = {}
        for column in frame.columns:
            if missing_rate[column] < self.min_indicator_missing_rate:
                continue
            mask = frame[column].isna().to_numpy()
            groups.setdefault(np.packbits(mask).tobytes(), []).append(column)
        return [
            {"indicator": f"missing__{columns[0]}", "representative": columns[0], "columns": columns}
            for columns in groups.values()
        ]

    def _feature_names(self) -> list[str]:
        return (
            list(self.numeric_columns_)
            + [f"cat__{c}" for c in self.categorical_columns_]
            + [f"freq__{c}" for c in self.frequency_columns_]
            + [g["indicator"] for g in self.missing_groups_]
            + ["amount_log", "amount_cents", "hour_of_day", "day_of_week",
               "has_identity", "missing_count"]
        )

    # ------------------------------------------------------------ transform

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Build the feature table for any rows, using only what `fit` learned."""
        X = self._align_inputs(X)
        n_rows = len(X)
        columns: list[np.ndarray] = []

        numeric = X[self.numeric_columns_].apply(pd.to_numeric, errors="coerce")
        columns.append(numeric.to_numpy(dtype=np.float32, na_value=np.nan))

        tokens = {c: _tokens(X[c]) for c in self.categorical_columns_}

        if self.categorical_columns_:
            encoded = np.empty((n_rows, len(self.categorical_columns_)), dtype=np.float32)
            for position, column in enumerate(self.categorical_columns_):
                codes = tokens[column].map(self.category_codes_[column])
                # Known category -> its code; unknown or rare -> OTHER; missing -> MISSING.
                codes = codes.fillna(OTHER_CODE).where(tokens[column].notna(), MISSING_CODE)
                encoded[:, position] = codes.to_numpy(dtype=np.float32)
            columns.append(encoded)

        if self.frequency_columns_:
            frequencies = np.empty((n_rows, len(self.frequency_columns_)), dtype=np.float32)
            for position, column in enumerate(self.frequency_columns_):
                keys = self._frequency_keys(X[column], self.frequency_is_numeric_[column])
                looked_up = keys.map(self.value_frequencies_[column])
                # A value never seen in training has frequency zero; missing stays missing.
                looked_up = looked_up.fillna(0.0).where(keys.notna(), np.nan)
                frequencies[:, position] = looked_up.to_numpy(dtype=np.float32)
            columns.append(frequencies)

        if self.missing_groups_:
            representatives = [g["representative"] for g in self.missing_groups_]
            columns.append(X[representatives].isna().to_numpy(dtype=np.float32))

        columns.append(self._derived_features(X, numeric))

        return pd.DataFrame(
            np.hstack(columns), columns=self.feature_names_out_, index=X.index
        )

    def _align_inputs(self, X: pd.DataFrame) -> pd.DataFrame:
        """Give the frame exactly the expected columns, adding empty ones if absent.

        A live request usually carries only some of the 400-odd fields. A field
        that was not sent is treated as missing, which is the truth.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureBuilder expects a pandas DataFrame of raw transactions.")
        return X.reindex(columns=self.input_columns_)

    def _derived_features(self, X: pd.DataFrame, numeric: pd.DataFrame) -> np.ndarray:
        amount = pd.to_numeric(X[self.amount_column], errors="coerce").to_numpy(dtype=np.float64)
        seconds = pd.to_numeric(X[self.time_column], errors="coerce").to_numpy(dtype=np.float64)

        if self.identity_columns_:
            has_identity = X[self.identity_columns_].notna().any(axis=1).to_numpy()
        else:
            has_identity = np.zeros(len(X), dtype=bool)

        # How much of the transaction is blank, counted over every input field.
        categorical_missing = X[self.categorical_columns_].isna().sum(axis=1).to_numpy()
        missing_count = numeric.isna().sum(axis=1).to_numpy() + categorical_missing

        with np.errstate(invalid="ignore"):
            derived = np.column_stack([
                np.log1p(np.clip(amount, 0, None)),
                amount - np.floor(amount),
                np.floor(seconds / SECONDS_PER_HOUR) % 24,
                np.floor(seconds / SECONDS_PER_DAY) % 7,
                has_identity.astype(np.float64),
                missing_count.astype(np.float64),
            ])
        return derived.astype(np.float32)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)

    def summary(self) -> dict:
        """A small description of what was learned, logged with each training run."""
        return {
            "input_columns": len(self.input_columns_),
            "numeric_columns": len(self.numeric_columns_),
            "categorical_columns": len(self.categorical_columns_),
            "frequency_features": len(self.frequency_columns_),
            "missing_indicators": len(self.missing_groups_),
            "output_features": len(self.feature_names_out_),
        }
