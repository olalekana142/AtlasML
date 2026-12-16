"""Stage 2 of the data pipeline: check the ingested table against a data contract.

Where this sits
---------------
    ingestion ─► fraud_train.parquet ─► validate_parquet() ─► validation report
                                                          └─► (later) feature engineering

Why there is a second set of checks
-----------------------------------
Ingestion already checks the raw CSVs, so this can look like duplication. The
two stages answer different questions:

* Ingestion asks "are the *source files* sound enough to join?" It runs once,
  in SQL, against the raw CSVs.
* Validation asks "does *this table* honour the contract the model code relies
  on?" It runs against the Parquet file, which is what every later stage
  actually reads. The same schema object will also guard new data arriving at
  retraining time and requests arriving at the API, where no ingestion step
  has run.

Keeping the contract in one place (`FRAUD_SCHEMA`) means a rule is written once
and enforced everywhere.

Why it is built this way
------------------------
* **Pandera for the contract.** The rules are declared as data (a schema), not
  scattered through `if` statements, so they are easy to read, test and extend.

* **Batches, not one big DataFrame.** PyArrow hands us the file 50,000 rows at a
  time and only the columns under contract. Memory use stays flat no matter how
  large the file grows.

* **Collect every failure, then report.** With `lazy=True`, Pandera gathers all
  violations in a batch instead of stopping at the first one. A person fixing
  the data sees the whole picture in one run.

What the contract covers
------------------------
* **Row rules** (Pandera): the four core columns, plus the allowed values of
  the categorical fields whose vocabulary is small and stable. A new value in
  one of those (a sixth product code, say) means the upstream system changed,
  and the model has never seen it.
* **Batch rules**: the share of missing values in a column, checked over the
  whole file against limits in `configs/data.yaml`. No single row can break
  this rule; a feed that silently stops populating a field breaks it. The
  limits come from the audit (scripts/audit_dataset.py): the observed rate
  plus headroom, for one representative column per missingness family.

Usage
-----
    python -m atlasml.validation.validation
    python -m atlasml.validation.validation --input data/processed/fraud_train.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandera.pandas as pa
import pyarrow.parquet as pq
from pandera.errors import SchemaErrors

from atlasml.config import load_config

logger = logging.getLogger(__name__)

# The columns the contract covers so far. Only these are read from disk.
CORE_COLUMNS = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
]

# Categorical fields with a small, stable vocabulary, and the values the model
# was built on. Missing values are allowed here; how *often* they may be missing
# is a batch rule (see `check_null_rates`).
ALLOWED_VALUES = {
    "ProductCD": ["W", "C", "R", "H", "S"],
    "card4": ["visa", "mastercard", "american express", "discover"],
    "card6": ["debit", "credit", "debit or credit", "charge card"],
    "M4": ["M0", "M1", "M2"],
    "DeviceType": ["desktop", "mobile"],
}

# How many example violations to keep in the report. Enough to diagnose a
# problem, small enough that a badly broken file does not produce a huge report.
MAX_FAILURE_EXAMPLES = 20

# The data contract.
#
# strict=False: columns that are not listed here are allowed. The table has 435
#   columns and the contract is being built up gradually, so an unlisted column
#   is "not yet under contract", not an error.
#
# coerce=False: values are checked as they are, never converted first. If a
#   column arrives with the wrong type we want to hear about it, not have it
#   silently repaired.
FRAUD_SCHEMA = pa.DataFrameSchema(
    {
        # Row identifier and join key.
        "TransactionID": pa.Column(
            checks=pa.Check.ge(0),
            nullable=False,
        ),
        # The label: 1 = fraud, 0 = legitimate. Nothing else is meaningful.
        "isFraud": pa.Column(
            checks=pa.Check.isin([0, 1]),
            nullable=False,
        ),
        # Seconds from a reference point. Time-based splits depend on it.
        "TransactionDT": pa.Column(
            checks=pa.Check.ge(0),
            nullable=False,
        ),
        # Payment amount. Cost-sensitive evaluation depends on it.
        "TransactionAmt": pa.Column(
            checks=pa.Check.ge(0),
            nullable=False,
        ),
        # Categorical vocabularies. `required=False` lets the same schema check
        # a slice of the table that does not carry these columns.
        **{
            name: pa.Column(checks=pa.Check.isin(values), nullable=True, required=False)
            for name, values in ALLOWED_VALUES.items()
        },
    },
    strict=False,
    coerce=False,
)


def check_null_rates(null_counts: dict, total_rows: int, limits: dict) -> list[dict]:
    """Compare each column's share of missing values with its limit.

    Returns one entry per column that exceeds its limit; an empty list means
    the batch rules passed.
    """
    violations = []
    for column, limit in limits.items():
        if column not in null_counts:
            continue
        rate = null_counts[column] / total_rows
        if rate > limit:
            violations.append({
                "column": column,
                "null_rate": round(rate, 6),
                "max_null_rate": limit,
            })
    return violations


def validate_parquet(
    input_path: Path,
    batch_size: int = 50_000,
    report_path: Path | None = None,
    max_null_rate: dict | None = None,
) -> dict:
    """Validate a Parquet file against `FRAUD_SCHEMA`, one batch at a time.

    Args:
        input_path: The Parquet file to check.
        batch_size: How many rows to hold in memory at once.
        report_path: Where to save the report. Defaults to
            `<input>.validation.json`, next to the data.
        max_null_rate: Highest accepted share of missing values per column.
            Defaults to the limits in `configs/data.yaml`.

    Returns:
        The validation report. `status` is "passed" or "failed"; the caller
        decides what to do about a failure (the command line exits with code 1).

    Raises:
        FileNotFoundError: The Parquet file does not exist.
        ValueError: A contract column is missing entirely, the file has no rows,
            or `batch_size` is not positive.
    """
    input_path = input_path.resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Parquet dataset not found: {input_path}")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    parquet_file = pq.ParquetFile(input_path)

    # A missing contract column is a different kind of problem from a bad value:
    # no batch can be validated at all, so fail immediately with a clear message.
    available_columns = set(parquet_file.schema_arrow.names)
    missing_columns = set(CORE_COLUMNS) - available_columns
    if missing_columns:
        raise ValueError(
            f"Parquet file is missing required columns: {sorted(missing_columns)}"
        )

    if max_null_rate is None:
        max_null_rate = load_config("data")["contract"]["max_null_rate"]

    # Read the core columns plus any other column under contract that the file has.
    optional = [c for c in dict.fromkeys([*ALLOWED_VALUES, *max_null_rate])
                if c in available_columns and c not in CORE_COLUMNS]
    contract_columns = CORE_COLUMNS + optional
    null_counts = dict.fromkeys(contract_columns, 0)

    total_rows = 0
    fraud_count = 0
    legitimate_count = 0
    failed_batches = 0
    failure_examples = []

    for arrow_batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=contract_columns,
    ):
        frame = arrow_batch.to_pandas()
        total_rows += len(frame)
        for column, count in frame.isna().sum().items():
            null_counts[column] += int(count)

        try:
            FRAUD_SCHEMA.validate(frame, lazy=True)

        except SchemaErrors as exc:
            # Keep going: one bad batch should not hide problems in later ones.
            failed_batches += 1

            if len(failure_examples) < MAX_FAILURE_EXAMPLES:
                examples = (
                    exc.failure_cases.head(MAX_FAILURE_EXAMPLES - len(failure_examples))
                    .astype(str)
                    .to_dict(orient="records")
                )
                failure_examples.extend(examples)

        # Count the classes as we go. The fraud rate in the report is a quick
        # sanity check that the table still looks like the one we ingested.
        fraud_count += int((frame["isFraud"] == 1).sum())
        legitimate_count += int((frame["isFraud"] == 0).sum())

    if total_rows == 0:
        raise ValueError("Parquet dataset contains no rows.")

    fraud_rate = fraud_count / total_rows
    null_rate_violations = check_null_rates(null_counts, total_rows, max_null_rate)
    passed = failed_batches == 0 and not null_rate_violations

    report = {
        "status": "passed" if passed else "failed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(input_path),
        "batch_size": batch_size,
        "total_rows": total_rows,
        "fraud_count": fraud_count,
        "legitimate_count": legitimate_count,
        "fraud_rate": round(fraud_rate, 6),
        "columns_checked": contract_columns,
        "failed_batches": failed_batches,
        "failure_examples": failure_examples,
        "null_rates": {c: round(null_counts[c] / total_rows, 6) for c in contract_columns},
        "null_rate_violations": null_rate_violations,
    }

    if report_path is None:
        report_path = input_path.with_suffix(".validation.json")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        "Validation %s: %s rows, fraud rate %.4f",
        report["status"],
        total_rows,
        fraud_rate,
    )

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="AtlasML data validation")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/fraud_train.parquet"),
    )
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--report", type=Path, default=None)

    args = parser.parse_args()

    result = validate_parquet(
        input_path=args.input,
        batch_size=args.batch_size,
        report_path=args.report,
    )

    print(json.dumps(result, indent=2))

    # A non-zero exit code lets a pipeline or CI job stop on a failed contract.
    if result["status"] != "passed":
        raise SystemExit(1)
