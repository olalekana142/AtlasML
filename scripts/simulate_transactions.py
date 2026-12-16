"""Replay real transactions against the running API, as a stand-in for live traffic.

Why this exists
---------------
Monitoring, drift detection and retraining can only be shown working if
something is sending the API traffic. This script takes transactions from the
most recent part of the dataset (the test period, which the serving model was
never fitted on), sends them to `/predict/batch`, and then reports their true
labels to `/feedback`, the way chargebacks would arrive later in real life.

Simulating drift
----------------
With `--drift`, the transactions are altered before they are sent, to imitate
an upstream change the model was not built for:

* amounts are multiplied (a currency or pricing change);
* several fields stop being populated (a broken upstream feed).

The monitoring job should then report data drift and ask for retraining.

Usage
-----
    python scripts/simulate_transactions.py --rows 3000
    python scripts/simulate_transactions.py --rows 3000 --drift
    python scripts/simulate_transactions.py --url http://localhost:8000 --no-feedback
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLE = PROJECT_ROOT / "data" / "processed" / "fraud_train.parquet"

# What `--drift` changes.
DRIFT_AMOUNT_MULTIPLIER = 5.0
DRIFT_BLANKED_FIELDS = ["addr1", "dist1", "P_emaildomain", "card2", "D1", "D4", "D10", "D15",
                        "C13", "M4", "M6"]


def load_transactions(table: Path, rows: int, start_fraction: float, seed: int) -> list[dict]:
    """Take a repeatable random sample of rows from the latest part of the table."""
    # The sample size and seed are integers we format ourselves; the file path
    # and the cut-off are passed as query parameters.
    query = f"""
        SELECT * FROM (
            SELECT * FROM read_parquet(?)
            WHERE TransactionDT > (
                SELECT quantile_cont(TransactionDT, ?) FROM read_parquet(?))
        ) USING SAMPLE reservoir({int(rows)} ROWS) REPEATABLE ({int(seed)})
    """
    with duckdb.connect() as connection:
        frame = connection.execute(query, [str(table), start_fraction, str(table)]).df()
    frame = frame.sort_values("TransactionDT")
    # Through JSON so every value is a plain Python type, exactly as an API client sends it.
    return json.loads(frame.to_json(orient="records"))


def to_request(row: dict, accepted_fields: set[str], drift: bool) -> dict:
    """Build the API payload for one row: accepted, non-empty fields only."""
    payload = {k: v for k, v in row.items() if k in accepted_fields and v is not None}
    if drift:
        payload["TransactionAmt"] = round(payload["TransactionAmt"] * DRIFT_AMOUNT_MULTIPLIER, 2)
        for field in DRIFT_BLANKED_FIELDS:
            payload.pop(field, None)
    return payload


def simulate(url: str, rows: list[dict], batch_size: int, drift: bool, feedback: bool) -> dict:
    """Send the rows to the API and return a summary of what came back."""
    flagged = fraud = caught = 0
    versions: set[str] = set()
    started = time.perf_counter()

    with httpx.Client(base_url=url, timeout=120.0) as client:
        schema = client.get("/model/schema")
        schema.raise_for_status()
        accepted = set(schema.json()["accepted_fields"])

        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            response = client.post("/predict/batch", json={
                "transactions": [to_request(row, accepted, drift) for row in batch]})
            if response.status_code != 200:
                raise RuntimeError(f"API returned {response.status_code}: {response.text[:500]}")
            body = response.json()
            versions.add(body["model_version"])

            for row, prediction in zip(batch, body["predictions"]):
                is_fraud = bool(row["isFraud"])
                flagged += prediction["flagged"]
                fraud += is_fraud
                caught += prediction["flagged"] and is_fraud

            if feedback:
                labels = [{"transaction_id": row["TransactionID"], "is_fraud": bool(row["isFraud"])}
                          for row in batch]
                client.post("/feedback", json={"labels": labels}).raise_for_status()

    seconds = time.perf_counter() - started
    return {
        "sent": len(rows),
        "drift_injected": drift,
        "model_versions": sorted(versions),
        "flagged": int(flagged),
        "fraud_in_sample": int(fraud),
        "fraud_caught": int(caught),
        "labels_reported": len(rows) if feedback else 0,
        "seconds": round(seconds, 1),
        "transactions_per_second": round(len(rows) / seconds, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay transactions against the AtlasML API.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--start-fraction", type=float, default=0.8,
                        help="Sample from rows later than this share of the timeline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift", action="store_true", help="Alter the data to imitate drift.")
    parser.add_argument("--no-feedback", action="store_true", help="Do not report true labels.")
    args = parser.parse_args()

    rows = load_transactions(args.table, args.rows, args.start_fraction, args.seed)
    summary = simulate(args.url, rows, args.batch_size, args.drift, not args.no_feedback)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
