"""The data contract must accept clean rows and reject the specific faults it exists to catch."""

import pandas as pd
import pytest
from pandera.errors import SchemaError

from atlasml.validation.validation import FRAUD_SCHEMA, check_null_rates, validate_parquet


def test_valid_transaction_batch():
    frame = pd.DataFrame({
        "TransactionID": [1001, 1002, 1003],
        "isFraud": [0, 1, 0],
        "TransactionDT": [100, 200, 300],
        "TransactionAmt": [25.5, 100.0, 10.0],
    })

    validated = FRAUD_SCHEMA.validate(frame)

    assert len(validated) == 3


def test_invalid_fraud_label_is_rejected():
    frame = pd.DataFrame({
        "TransactionID": [1001],
        "isFraud": [2],
        "TransactionDT": [100],
        "TransactionAmt": [25.5],
    })

    with pytest.raises(SchemaError):
        FRAUD_SCHEMA.validate(frame)


def test_negative_transaction_amount_is_rejected():
    frame = pd.DataFrame({
        "TransactionID": [1001],
        "isFraud": [0],
        "TransactionDT": [100],
        "TransactionAmt": [-25.5],
    })

    with pytest.raises(SchemaError):
        FRAUD_SCHEMA.validate(frame)


def test_unknown_category_value_is_rejected():
    frame = pd.DataFrame({
        "TransactionID": [1001],
        "isFraud": [0],
        "TransactionDT": [100],
        "TransactionAmt": [25.5],
        "ProductCD": ["Z"],
    })

    with pytest.raises(SchemaError):
        FRAUD_SCHEMA.validate(frame)


def test_known_categories_and_missing_values_are_accepted():
    frame = pd.DataFrame({
        "TransactionID": [1001, 1002],
        "isFraud": [0, 1],
        "TransactionDT": [100, 200],
        "TransactionAmt": [25.5, 10.0],
        "ProductCD": ["W", "C"],
        "card4": ["visa", None],
    })

    assert len(FRAUD_SCHEMA.validate(frame)) == 2


def test_null_rate_limits_flag_only_the_columns_over_their_limit():
    violations = check_null_rates(
        null_counts={"card1": 0, "addr1": 400, "D1": 5},
        total_rows=1000,
        limits={"card1": 0.0, "addr1": 0.25, "D1": 0.02, "not_in_file": 0.0},
    )

    assert violations == [{"column": "addr1", "null_rate": 0.4, "max_null_rate": 0.25}]


def test_a_file_that_stops_populating_a_field_fails_validation(tmp_path):
    frame = pd.DataFrame({
        "TransactionID": range(100),
        "isFraud": [0] * 95 + [1] * 5,
        "TransactionDT": range(100),
        "TransactionAmt": [10.0] * 100,
        "addr1": [None] * 60 + [100.0] * 40,
    })
    path = tmp_path / "batch.parquet"
    frame.to_parquet(path)

    report = validate_parquet(path, max_null_rate={"addr1": 0.25})

    assert report["status"] == "failed"
    assert report["failed_batches"] == 0             # every row is individually valid
    assert report["null_rate_violations"][0]["column"] == "addr1"
