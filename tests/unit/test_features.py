"""The feature builder must learn only from the rows it is fitted on, and treat a
single live transaction exactly like the same row inside a training batch."""

import json

import numpy as np
import pandas as pd
import pytest

from atlasml.features.builder import MISSING_CODE, OTHER_CODE, FeatureBuilder
from tests.conftest import make_transactions


def _builder(**overrides) -> FeatureBuilder:
    settings = {
        "drop_columns": ("TransactionID", "isFraud", "TransactionDT"),
        "rare_category_min_count": 5,
        "frequency_encode": ("card1", "P_emaildomain"),
    }
    return FeatureBuilder(**{**settings, **overrides})


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_transactions(rows=1500, seed=3)


@pytest.fixture(scope="module")
def fitted(frame) -> FeatureBuilder:
    return _builder().fit(frame.iloc[:1000])


def test_identifier_label_and_raw_time_are_never_features(fitted):
    names = set(fitted.feature_names_out_)

    assert names.isdisjoint({"TransactionID", "isFraud", "TransactionDT"})
    assert {"hour_of_day", "day_of_week", "amount_log", "has_identity"} <= names


def test_output_has_the_same_columns_for_any_input(fitted, frame):
    train = fitted.transform(frame.iloc[:1000])
    later = fitted.transform(frame.iloc[1000:])

    assert list(train.columns) == list(later.columns) == fitted.feature_names_out_
    assert len(later) == 500


def test_fitting_ignores_rows_it_was_not_given(frame):
    """Changing later rows must not change anything learned from earlier ones."""
    altered = frame.copy()
    altered.loc[altered.index[1000:], "ProductCD"] = "S"
    altered.loc[altered.index[1000:], "card1"] = 9999

    original = _builder().fit(frame.iloc[:1000])
    refitted = _builder().fit(altered.iloc[:1000])

    assert original.category_codes_ == refitted.category_codes_
    assert original.value_frequencies_ == refitted.value_frequencies_


def test_unseen_and_missing_categories_get_their_own_codes(fitted):
    row = {"TransactionDT": 100000, "TransactionAmt": 50.0, "ProductCD": "never-seen-before"}

    features = fitted.transform(pd.DataFrame([row]))

    assert features["cat__ProductCD"].iloc[0] == OTHER_CODE
    assert features["cat__card4"].iloc[0] == MISSING_CODE   # card4 was not sent


def test_a_value_never_seen_in_training_has_zero_frequency(fitted):
    row = {"TransactionDT": 100000, "TransactionAmt": 50.0, "ProductCD": "W", "card1": 424242}

    features = fitted.transform(pd.DataFrame([row]))

    assert features["freq__card1"].iloc[0] == 0.0
    assert np.isnan(features["freq__P_emaildomain"].iloc[0])   # missing stays missing


def test_a_json_request_matches_the_same_row_in_a_batch(fitted, frame):
    """Training reads Parquet; the API reads JSON. Both must give identical features."""
    batch = fitted.transform(frame.iloc[1000:1050])

    for position in (0, 7, 23):
        as_json = json.loads(frame.iloc[[1000 + position]].to_json(orient="records"))[0]
        request = {k: v for k, v in as_json.items() if v is not None}
        single = fitted.transform(pd.DataFrame([request]))

        np.testing.assert_allclose(
            single.to_numpy()[0], batch.to_numpy()[position], rtol=1e-6, equal_nan=True)


def test_has_identity_is_derived_from_the_identity_fields(fitted, frame):
    features = fitted.transform(frame)
    expected = frame[["id_02", "DeviceType"]].notna().any(axis=1).to_numpy()

    assert (features["has_identity"].to_numpy() == expected).all()


def test_columns_that_are_empty_or_constant_are_dropped(frame):
    padded = frame.iloc[:1000].assign(empty=np.nan, constant=1.0)

    builder = _builder().fit(padded)

    assert "empty" not in builder.feature_names_out_
    assert "constant" not in builder.feature_names_out_


def test_missing_indicators_group_columns_that_go_missing_together(frame):
    # id_02 and DeviceType are present on exactly the same rows.
    builder = _builder().fit(frame.iloc[:1000])

    grouped = [g["columns"] for g in builder.missing_groups_ if "id_02" in g["columns"]]

    assert grouped == [["id_02", "DeviceType"]]
