"""Stage 1 of the data pipeline: turn the raw Kaggle CSVs into one trusted Parquet table.

Where this sits
---------------
    train_transaction.csv ─┐
                           ├─► ingest() ─► fraud_train.parquet ─► validation ─► profiling / audit
    train_identity.csv ────┘

Everything downstream (validation, feature engineering, training) reads the
Parquet file this module writes and never touches the CSVs again. That gives the
project a single, well-defined starting point.

Why it is built this way
------------------------
* **DuckDB instead of pandas.** The transaction file is about 650 MB of CSV with
  394 columns. Loading it into pandas needs several gigabytes of RAM. DuckDB
  streams the file from disk, respects a memory limit, and lets us express the
  checks and the join as plain SQL.

* **Check first, write second.** The structural checks run against the raw files
  *before* anything is written. If the source data is broken (duplicate IDs,
  missing labels), we stop with a clear error instead of producing a Parquet file
  that looks fine and quietly poisons every later stage.

* **LEFT JOIN, not INNER JOIN.** Only about a quarter of transactions have an
  identity record. An inner join would silently drop the other three quarters.
  We keep every transaction and add a `_has_identity` flag so later stages can
  tell "no identity record" apart from "identity record with empty fields".

* **Atomic output.** The table is written to a temporary file and renamed into
  place only when the write has finished. A crash halfway through can never
  leave a half-written file that downstream code mistakes for the real thing.

* **A report next to the data.** Every run writes `<output>.ingestion.json` with
  the row counts and check results, so there is a record of what was ingested.

Usage
-----
    python -m atlasml.data.ingestion
    python -m atlasml.data.ingestion --raw-dir data/raw --output data/processed/fraud_train.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import duckdb

logger = logging.getLogger(__name__)

# The handful of columns the rest of the project cannot work without.
# Everything else in the files is treated as an optional feature.
REQUIRED_TRANSACTION_COLUMNS = {
    "TransactionID",   # join key and row identifier
    "isFraud",         # the label we are trying to predict
    "TransactionDT",   # time offset, needed for time-based train/test splits
    "TransactionAmt",  # needed for cost-sensitive evaluation
}

REQUIRED_IDENTITY_COLUMNS = {"TransactionID"}

# Checks that must come back as zero. Any other value stops the ingestion.
# (Row counts are recorded in the report too, but they are informational.)
BLOCKING_CHECKS = (
    "duplicate_transaction_ids",
    "duplicate_identity_ids",
    "null_transaction_ids",
    "null_targets",
    "invalid_targets",
    "invalid_transaction_amounts",
    "invalid_transaction_times",
)


# --- Small SQL helpers -------------------------------------------------------

def _sql_path(path: Path) -> str:
    """Return a path that is safe to embed in a DuckDB SQL string.

    DuckDB wants forward slashes (also on Windows), and a single quote inside
    the path has to be doubled so it cannot end the SQL string early.
    """
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def _get_columns(connection: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    """Return the column names of a table or view."""
    rows = connection.execute(f"DESCRIBE SELECT * FROM {table}").fetchall()
    return {row[0] for row in rows}


def _count(connection: duckdb.DuckDBPyConnection, query: str) -> int:
    """Run a query that returns a single number and return it as an int."""
    return int(connection.execute(query).fetchone()[0])


def _count_duplicated_ids(connection: duckdb.DuckDBPyConnection, table: str) -> int:
    """Count how many TransactionID values appear more than once in a table."""
    return _count(
        connection,
        f"""
        SELECT COUNT(*) FROM (
            SELECT TransactionID
            FROM {table}
            GROUP BY TransactionID
            HAVING COUNT(*) > 1
        )
        """,
    )


# --- Pipeline steps ----------------------------------------------------------

def _configure(
    connection: duckdb.DuckDBPyConnection,
    memory_limit: str,
    threads: int,
    temp_dir: Path,
) -> None:
    """Keep DuckDB inside a laptop-friendly resource budget.

    The project is local-first, so ingestion must not assume a big machine.
    With a memory limit and a temp directory, DuckDB spills to disk when the
    join does not fit in RAM instead of crashing.

    `preserve_insertion_order = false` lets DuckDB write rows in whatever order
    is cheapest, which lowers memory use a lot. Row order carries no meaning
    here: anything time-dependent sorts by TransactionDT explicitly.
    """
    connection.execute(f"SET memory_limit = '{memory_limit}'")
    connection.execute(f"SET threads = {int(threads)}")
    connection.execute("SET preserve_insertion_order = false")
    connection.execute(f"SET temp_directory = '{_sql_path(temp_dir)}'")


def _register_csv(connection: duckdb.DuckDBPyConnection, view: str, csv_file: Path) -> None:
    """Expose a CSV file as a SQL view without loading it into memory.

    `sample_size = -1` makes DuckDB read the whole file before deciding each
    column's type. The default only samples the first rows, and many columns
    here are empty for thousands of rows before the first real value appears,
    which would lead to wrong type guesses.

    `ignore_errors = false` means a malformed row fails loudly instead of being
    skipped without anyone noticing.
    """
    connection.execute(
        f"""
        CREATE VIEW {view} AS
        SELECT *
        FROM read_csv_auto(
            '{_sql_path(csv_file)}',
            header = true,
            sample_size = -1,
            ignore_errors = false
        )
        """
    )


def _require_expected_schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Stop early if either file is missing a column the project depends on."""
    missing_transaction = REQUIRED_TRANSACTION_COLUMNS - _get_columns(connection, "transactions")
    missing_identity = REQUIRED_IDENTITY_COLUMNS - _get_columns(connection, "identities")

    if missing_transaction or missing_identity:
        raise ValueError(
            "Unexpected dataset schema. "
            f"Missing transaction columns: {sorted(missing_transaction)}. "
            f"Missing identity columns: {sorted(missing_identity)}."
        )


def _run_structural_checks(connection: duckdb.DuckDBPyConnection) -> dict:
    """Measure the things that would make the join or the labels untrustworthy.

    These are deliberately basic, whole-table questions: is every ID unique, is
    every label present and binary, are amounts and times sane? They are cheap
    to answer in SQL and catastrophic to get wrong, so they run before the join.
    """
    transaction_count = _count(connection, "SELECT COUNT(*) FROM transactions")
    identity_count = _count(connection, "SELECT COUNT(*) FROM identities")

    if transaction_count == 0:
        raise ValueError("Transaction dataset is empty.")

    return {
        "transaction_rows": transaction_count,
        "identity_rows": identity_count,
        # A duplicated ID on either side would multiply rows in the join.
        "duplicate_transaction_ids": _count_duplicated_ids(connection, "transactions"),
        "duplicate_identity_ids": _count_duplicated_ids(connection, "identities"),
        "null_transaction_ids": _count(
            connection, "SELECT COUNT(*) FROM transactions WHERE TransactionID IS NULL"
        ),
        # A row without a usable label cannot be trained or evaluated on.
        "null_targets": _count(
            connection, "SELECT COUNT(*) FROM transactions WHERE isFraud IS NULL"
        ),
        "invalid_targets": _count(
            connection, "SELECT COUNT(*) FROM transactions WHERE isFraud NOT IN (0, 1)"
        ),
        "invalid_transaction_amounts": _count(
            connection,
            """
            SELECT COUNT(*) FROM transactions
            WHERE TransactionAmt IS NULL OR TransactionAmt < 0
            """,
        ),
        "invalid_transaction_times": _count(
            connection,
            """
            SELECT COUNT(*) FROM transactions
            WHERE TransactionDT IS NULL OR TransactionDT < 0
            """,
        ),
    }


def _write_joined_table(connection: duckdb.DuckDBPyConnection, destination: Path) -> None:
    """Join identity fields onto every transaction and write the result as Parquet.

    Parquet is columnar, so later stages can read only the columns they need,
    and it stores each column's type, so nothing has to be re-guessed from text.
    ZSTD compression shrinks the table from roughly 680 MB of CSV to under 60 MB.
    """
    connection.execute(
        f"""
        COPY (
            SELECT
                t.*,
                (i.TransactionID IS NOT NULL) AS _has_identity,
                i.* EXCLUDE (TransactionID)
            FROM transactions t
            LEFT JOIN identities i USING (TransactionID)
        )
        TO '{_sql_path(destination)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )


# --- Public entry point ------------------------------------------------------

def ingest(
    raw_dir: Path,
    output_path: Path,
    memory_limit: str = "4GB",
    threads: int = 4,
) -> dict:
    """Check the raw CSVs, join them, and write the training table as Parquet.

    Args:
        raw_dir: Folder containing train_transaction.csv and train_identity.csv.
        output_path: Where to write the joined Parquet file.
        memory_limit: The most memory DuckDB may use, for example "4GB".
        threads: The number of CPU threads DuckDB may use.

    Returns:
        The ingestion report, which is also saved as `<output>.ingestion.json`.

    Raises:
        FileNotFoundError: A raw file is missing.
        ValueError: The schema is not what we expect, the transaction file is
            empty, or a structural check failed. Nothing is written in that case.
    """
    raw_dir = raw_dir.resolve()
    transaction_file = raw_dir / "train_transaction.csv"
    identity_file = raw_dir / "train_identity.csv"

    for file in (transaction_file, identity_file):
        if not file.is_file():
            raise FileNotFoundError(f"Required dataset file not found: {file}")

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_dir = output_path.parent / "duckdb_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    temp_output = output_path.with_name(output_path.stem + ".tmp.parquet")
    report_path = output_path.with_suffix(".ingestion.json")

    # An in-memory database: DuckDB is used as a query engine here, not as storage.
    connection = duckdb.connect(database=":memory:")

    try:
        _configure(connection, memory_limit, threads, temp_dir)
        _register_csv(connection, "transactions", transaction_file)
        _register_csv(connection, "identities", identity_file)

        _require_expected_schema(connection)
        checks = _run_structural_checks(connection)

        failures = {name: checks[name] for name in BLOCKING_CHECKS if checks[name] > 0}
        if failures:
            raise ValueError(f"Pre-ingestion quality checks failed: {failures}")

        fraud_distribution = connection.execute(
            """
            SELECT isFraud, COUNT(*)
            FROM transactions
            GROUP BY isFraud
            ORDER BY isFraud
            """
        ).fetchall()

        # How many transactions have no identity record at all. This is expected
        # to be large; it is recorded so a sudden change would be noticed.
        unmatched_identity_rows = _count(
            connection,
            """
            SELECT COUNT(*)
            FROM transactions t
            LEFT JOIN identities i USING (TransactionID)
            WHERE i.TransactionID IS NULL
            """,
        )

        # Write to a temporary name, then rename. The rename is the moment the
        # new table "goes live", and it either happens completely or not at all.
        _write_joined_table(connection, temp_output)
        temp_output.replace(output_path)

        report = {
            "status": "success",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "transaction_file": transaction_file.name,
            "identity_file": identity_file.name,
            "output_file": str(output_path),
            "output_size_bytes": output_path.stat().st_size,
            "identity_match_coverage": round(
                1 - unmatched_identity_rows / checks["transaction_rows"], 6
            ),
            "unmatched_identity_rows": unmatched_identity_rows,
            "fraud_distribution": [
                {"isFraud": int(label), "count": int(count)}
                for label, count in fraud_distribution
            ],
            "checks": checks,
        }

        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        logger.info("Ingestion completed: %s", output_path)
        return report

    finally:
        connection.close()
        # If anything failed after the temporary file was created, clean it up.
        if temp_output.exists():
            temp_output.unlink()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="AtlasML dataset ingestion")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/fraud_train.parquet"),
    )
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=4)

    args = parser.parse_args()

    result = ingest(
        raw_dir=args.raw_dir,
        output_path=args.output,
        memory_limit=args.memory_limit,
        threads=args.threads,
    )

    print(json.dumps(result, indent=2))
