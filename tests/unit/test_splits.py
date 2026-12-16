"""The time-based split must never let a later moment into an earlier period."""

import pandas as pd
import pytest

from atlasml.data.splits import compute_boundaries, temporal_split


def _frame(times):
    return pd.DataFrame({"TransactionDT": times, "row": range(len(times))})


def test_periods_are_ordered_in_time_and_cover_every_row():
    frame = _frame(list(range(1000)))
    boundaries = compute_boundaries(frame["TransactionDT"], 0.7, 0.1)
    train, validation, test = temporal_split(frame, "TransactionDT", boundaries)

    assert (len(train), len(validation), len(test)) == (700, 100, 200)
    assert train["TransactionDT"].max() < validation["TransactionDT"].min()
    assert validation["TransactionDT"].max() < test["TransactionDT"].min()


def test_split_does_not_depend_on_row_order():
    ordered = _frame(list(range(1000)))
    shuffled = ordered.sample(frac=1.0, random_state=1)

    first = compute_boundaries(ordered["TransactionDT"], 0.7, 0.1)
    second = compute_boundaries(shuffled["TransactionDT"], 0.7, 0.1)

    assert first == second


def test_rows_sharing_a_boundary_timestamp_stay_together():
    # 100 rows share the timestamp where the train period would otherwise end.
    times = list(range(650)) + [650] * 100 + list(range(651, 901))
    frame = _frame(times)
    boundaries = compute_boundaries(frame["TransactionDT"], 0.7, 0.1)
    train, validation, _test = temporal_split(frame, "TransactionDT", boundaries)

    assert boundaries.train_end == 650
    assert (train["TransactionDT"] == 650).sum() == 100
    assert (validation["TransactionDT"] == 650).sum() == 0


def test_as_of_fraction_hides_the_future():
    frame = _frame(list(range(1000)))
    boundaries = compute_boundaries(frame["TransactionDT"], 0.7, 0.1, as_of_fraction=0.5)
    train, validation, test = temporal_split(frame, "TransactionDT", boundaries)

    assert boundaries.data_end == 499
    assert len(train) + len(validation) + len(test) == 500
    assert test["TransactionDT"].max() == 499


@pytest.mark.parametrize("train, validation", [(0.9, 0.1), (0.0, 0.1), (0.7, 1.0)])
def test_fractions_must_leave_a_test_period(train, validation):
    with pytest.raises(ValueError):
        compute_boundaries(pd.Series(range(100)), train, validation)


def test_an_empty_period_is_an_error():
    frame = _frame([5] * 50)   # every row at the same moment: nothing left for later periods
    boundaries = compute_boundaries(frame["TransactionDT"], 0.7, 0.1)
    with pytest.raises(ValueError):
        temporal_split(frame, "TransactionDT", boundaries)
