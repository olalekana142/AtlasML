"""Describe the ingested table: one summary record per column.

Where this sits
---------------
    fraud_train.parquet ─► profile_dataset() ─► artifacts/data_profile.json

Profile versus audit
--------------------
The project keeps two reports about the data, on purpose:

* `data_profile.json` (this script) *describes* the data: types, missing
  values, value ranges. It makes no judgements.
* `data_audit.json` (scripts/audit_dataset.py) *evaluates* the data against
  explicit checks and thresholds.

Keeping description and judgement apart means the profile stays a neutral
reference even when the audit's thresholds change.

Why it is built this way
------------------------
* **One pass over the file.** All per-column statistics are computed in a single
  SQL query, so DuckDB scans the Parquet file once instead of 435 times.

* **Approximate distinct counts.** `APPROX_COUNT_DISTINCT` is fast and uses
  little memory, at the cost of being a few percent off. That is fine for
  getting a feel for a column, which is all a profile is for. Anything that
  needs an exact answer (for example "is TransactionID unique?") belongs in the
  audit, which counts exactly.

Usage
-----
    python scripts/profile_dataset.py
    python scripts/profile_dataset.py --input data/processed/fraud_train.parquet \
        --output artifacts/data_profile.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

# Columns that must never be fed to a model: the row identifier carries no
# signal, and the label is the answer itself.
EXCLUDED_FEATURES = {
    "TransactionID",
    "isFraud",
}

# DuckDB type names that count as numeric. A column's type is matched by prefix,
# so "DECIMAL" also covers "DECIMAL(18,3)".
NUMERIC_TYPES = (
    "INT",
    "INTEGER",
    "BIGINT",
    "SMALLINT",
    "TINYINT",
    "HUGEINT",
    "UTINYINT",
    "UINTEGER",
    "UBIGINT",
    "FLOAT",
    "DOUBLE",
    "DECIMAL",
    "REAL",
)

# Numeric columns get four extra statistics: min, max, mean and standard deviation.
STATS_PER_COLUMN = 2
EXTRA_STATS_PER_NUMERIC_COLUMN = 4


def quote_identifier(name: str) -> str:
    """Quote a column name for SQL, so names with odd characters are safe."""
    return '"' + name.replace('"', '""') + '"'


def is_numeric(data_type: str) -> bool:
    """Return True if a DuckDB type name is one of the numeric types."""
    return data_type.upper().startswith(NUMERIC_TYPES)


def profile_dataset(input_path: Path, output_path: Path) -> dict:
    """Profile every column of a Parquet file and save the result as JSON.

    Args:
        input_path: The Parquet file to describe.
        output_path: Where to write the JSON profile.

    Returns:
        The profile: dataset-level counts, the label distribution, and one
        record per column.

    Raises:
        FileNotFoundError: The Parquet file does not exist.
        ValueError: The file has no rows.
    """
    input_path = input_path.resolve()
    output_path = output_path.resolve()

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    con = duckdb.connect(database=":memory:")

    try:
        parquet_path = str(input_path).replace("\\", "/").replace("'", "''")

        # A view, not a table: DuckDB reads straight from the Parquet file and
        # only touches the columns each query asks for.
        con.execute(
            f"""
            CREATE VIEW fraud_data AS
            SELECT * FROM read_parquet('{parquet_path}')
            """
        )

        schema = con.execute(
            "DESCRIBE SELECT * FROM fraud_data"
        ).fetchall()

        row_count = con.execute(
            "SELECT COUNT(*) FROM fraud_data"
        ).fetchone()[0]

        if row_count == 0:
            raise ValueError("Dataset is empty.")

        # Build one wide SELECT that computes every statistic for every column.
        # The results come back as a single row, in the order built here, and
        # are unpacked in the same order below.
        expressions = []

        for index, (column, data_type, *_rest) in enumerate(schema):
            identifier = quote_identifier(column)

            expressions.extend([
                f"COUNT({identifier}) AS non_null_{index}",
                f"APPROX_COUNT_DISTINCT({identifier}) AS unique_{index}",
            ])

            if is_numeric(data_type):
                expressions.extend([
                    f"MIN({identifier}) AS min_{index}",
                    f"MAX({identifier}) AS max_{index}",
                    f"AVG(TRY_CAST({identifier} AS DOUBLE)) AS mean_{index}",
                    f"STDDEV_POP(TRY_CAST({identifier} AS DOUBLE)) AS std_{index}",
                ])

        result = con.execute(
            "SELECT " + ", ".join(expressions) + " FROM fraud_data"
        ).fetchone()

        # Walk through the single result row, taking each column's share of it.
        offset = 0
        columns = []
        candidate_features = []

        for column, data_type, *_rest in schema:
            non_null = result[offset]
            unique = result[offset + 1]
            offset += STATS_PER_COLUMN

            numeric = is_numeric(data_type)

            item = {
                "name": column,
                "data_type": data_type,
                "missing_count": row_count - non_null,
                "missing_pct": round(
                    (row_count - non_null) / row_count * 100, 4
                ),
                "approx_unique_values": unique,
                "numeric": numeric,
                "excluded_from_model": column in EXCLUDED_FEATURES,
            }

            if numeric:
                item.update({
                    "min": result[offset],
                    "max": result[offset + 1],
                    "mean": result[offset + 2],
                    "std": result[offset + 3],
                })
                offset += EXTRA_STATS_PER_NUMERIC_COLUMN

            columns.append(item)

            if column not in EXCLUDED_FEATURES:
                candidate_features.append(column)

        # The class balance is the single most important fact about a fraud
        # dataset, so it sits at the top of the profile.
        target_distribution = con.execute(
            """
            SELECT
                isFraud,
                COUNT(*) AS count
            FROM fraud_data
            GROUP BY isFraud
            ORDER BY isFraud
            """
        ).fetchall()

        report = {
            "dataset": str(input_path),
            "row_count": row_count,
            "column_count": len(columns),
            "candidate_feature_count": len(candidate_features),
            "excluded_features": sorted(EXCLUDED_FEATURES),
            "target_distribution": [
                {"label": int(label), "count": count}
                for label, count in target_distribution
            ],
            "columns": columns,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, default=str),
            encoding="utf-8",
        )

        return report

    finally:
        con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AtlasML dataset profile")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/fraud_train.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/data_profile.json"),
    )

    args = parser.parse_args()

    report = profile_dataset(args.input, args.output)

    print(f"Rows: {report['row_count']:,}")
    print(f"Columns: {report['column_count']}")
    print(f"Candidate features: {report['candidate_feature_count']}")
    print(f"Profile saved to: {args.output}")
