"""Split the data by time, the way the model will actually be used.

A fraud model is trained on the past and judged on the future. A random split
would mix future transactions into the training set and report performance the
model can never reach in production. So the rows are ordered by time and cut:

    |--------------- train ---------------|-- validation --|------ test ------|
    earliest                                                              latest

* **train**: the model learns from this.
* **validation**: used for every choice made *about* the model: early stopping,
  probability calibration, the decision threshold, and picking the winner.
* **test**: used once, by the selected model only, to report honest numbers and
  to decide on promotion.

The boundaries are computed once and stored with the model, so anyone can check
later exactly which period a model was trained and tested on.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitBoundaries:
    """The time values that separate the three periods (all inclusive upper bounds)."""

    train_end: int
    validation_end: int
    data_end: int

    def to_dict(self) -> dict:
        return asdict(self)


def compute_boundaries(
    times: pd.Series,
    train_fraction: float,
    validation_fraction: float,
    as_of_fraction: float = 1.0,
) -> SplitBoundaries:
    """Work out where the train, validation and test periods end.

    Args:
        times: The time column for the whole table.
        train_fraction: Share of the available rows used for training.
        validation_fraction: Share used for validation. The rest is the test period.
        as_of_fraction: Treat only the earliest share of the table as available,
            as if training were happening at an earlier date. 1.0 uses everything.
    """
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must leave room for a test period.")
    if not 0 < as_of_fraction <= 1:
        raise ValueError("as_of_fraction must be in (0, 1].")

    values = np.sort(times.to_numpy())
    if len(values) < 3:
        raise ValueError("Need at least three rows to make a time-based split.")

    def value_at(fraction: float) -> int:
        # The last row that falls inside the given share of the data.
        index = min(len(values) - 1, max(0, int(np.ceil(fraction * len(values))) - 1))
        return int(values[index])

    return SplitBoundaries(
        train_end=value_at(as_of_fraction * train_fraction),
        validation_end=value_at(as_of_fraction * (train_fraction + validation_fraction)),
        data_end=value_at(as_of_fraction),
    )


def temporal_split(
    frame: pd.DataFrame,
    time_column: str,
    boundaries: SplitBoundaries,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cut a table into train, validation and test periods.

    Rows that share a boundary timestamp all go to the earlier period, so the
    same moment in time is never on both sides of a cut.
    """
    times = frame[time_column]
    train = frame[times <= boundaries.train_end]
    validation = frame[(times > boundaries.train_end) & (times <= boundaries.validation_end)]
    test = frame[(times > boundaries.validation_end) & (times <= boundaries.data_end)]

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError(
            "A split period is empty. Check the split fractions against the data: "
            f"train={len(train)}, validation={len(validation)}, test={len(test)}."
        )
    return train, validation, test
