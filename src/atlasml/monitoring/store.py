"""The prediction log: a durable record of every decision the API makes.

Why log predictions at all
--------------------------
Once a model is live, the only way to know whether it still works is to keep
what it saw and what it said:

* **Drift detection** compares the logged inputs and scores with the model's
  reference sample.
* **Live performance** joins logged predictions with fraud labels, which arrive
  later (a chargeback can take weeks). Labels are stored in a separate
  `feedback` table for that reason.
* **Audit**: for any transaction, we can show which model version scored it,
  the probability, the threshold in force, and the decision.

Storage
-------
SQLAlchemy lets the same code write to a SQLite file on a laptop and to
PostgreSQL in Docker Compose; only `DATABASE_URL` changes.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    insert,
    select,
)

from atlasml.config import database_url

metadata = MetaData()

predictions = Table(
    "predictions",
    metadata,
    Column("request_id", String(36), primary_key=True),
    Column("transaction_id", BigInteger, index=True, nullable=True),
    Column("created_at", DateTime(timezone=True), index=True, nullable=False),
    Column("model_version", String(32), index=True, nullable=False),
    Column("score", Float, nullable=False),
    Column("flagged", Boolean, nullable=False),
    Column("threshold", Float, nullable=False),
    Column("latency_ms", Float, nullable=False),
    Column("amount", Float, nullable=True),
    # The request as received, as JSON. Kept whole so drift can be measured on
    # any input field later, including ones nobody thought to monitor today.
    Column("features", Text, nullable=False),
)

feedback = Table(
    "feedback",
    metadata,
    Column("transaction_id", BigInteger, primary_key=True),
    Column("is_fraud", Boolean, nullable=False),
    Column("received_at", DateTime(timezone=True), nullable=False),
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PredictionStore:
    """Read and write the prediction log and the feedback labels."""

    def __init__(self, url: str | None = None):
        self.url = url or database_url()
        options = {}
        if self.url.startswith("sqlite"):
            # The API answers requests on several threads that share this engine.
            options["connect_args"] = {"check_same_thread": False}
        self.engine = create_engine(self.url, **options)
        metadata.create_all(self.engine)

    # -------------------------------------------------------------- writes

    def log_predictions(self, records: list[dict]) -> None:
        """Store a batch of predictions.

        Each record needs: request_id, transaction_id, model_version, score,
        flagged, threshold, latency_ms, amount and features (a dict).
        """
        if not records:
            return
        rows = [
            {
                **{k: record[k] for k in (
                    "request_id", "transaction_id", "model_version", "score",
                    "flagged", "threshold", "latency_ms", "amount")},
                "created_at": record.get("created_at") or _now(),
                "features": json.dumps(record["features"], default=str),
            }
            for record in records
        ]
        with self.engine.begin() as connection:
            connection.execute(insert(predictions), rows)

    def record_feedback(self, labels: list[dict]) -> int:
        """Store the true outcome for transactions (`transaction_id`, `is_fraud`).

        A later label for the same transaction replaces the earlier one: an
        investigation can overturn a first verdict.
        """
        if not labels:
            return 0
        ids = [int(label["transaction_id"]) for label in labels]
        rows = [
            {"transaction_id": int(label["transaction_id"]),
             "is_fraud": bool(label["is_fraud"]), "received_at": _now()}
            for label in labels
        ]
        with self.engine.begin() as connection:
            connection.execute(delete(feedback).where(feedback.c.transaction_id.in_(ids)))
            connection.execute(insert(feedback), rows)
        return len(rows)

    # --------------------------------------------------------------- reads

    def count_predictions(self) -> int:
        with self.engine.connect() as connection:
            return int(connection.execute(select(func.count()).select_from(predictions)).scalar())

    def recent_predictions(self, limit: int, model_version: str | None = None) -> pd.DataFrame:
        """The latest predictions, newest first, with the request fields as columns."""
        query = select(predictions).order_by(predictions.c.created_at.desc()).limit(limit)
        if model_version is not None:
            query = query.where(predictions.c.model_version == str(model_version))
        with self.engine.connect() as connection:
            frame = pd.read_sql(query, connection)
        return self._expand_features(frame)

    def labelled_predictions(self, limit: int, model_version: str | None = None) -> pd.DataFrame:
        """The latest predictions whose true outcome is known."""
        query = (
            select(
                predictions.c.transaction_id, predictions.c.created_at,
                predictions.c.model_version, predictions.c.score, predictions.c.flagged,
                predictions.c.threshold, predictions.c.amount, feedback.c.is_fraud,
            )
            .join(feedback, feedback.c.transaction_id == predictions.c.transaction_id)
            .order_by(predictions.c.created_at.desc())
            .limit(limit)
        )
        if model_version is not None:
            query = query.where(predictions.c.model_version == str(model_version))
        with self.engine.connect() as connection:
            return pd.read_sql(query, connection)

    @staticmethod
    def _expand_features(frame: pd.DataFrame) -> pd.DataFrame:
        """Turn the stored JSON of each request back into ordinary columns."""
        if frame.empty:
            return frame
        expanded = pd.DataFrame([json.loads(text) for text in frame["features"]],
                                index=frame.index)
        logged = frame.drop(columns=["features"])
        # If a request field shares a name with a log column, the log column wins.
        expanded = expanded.drop(columns=[c for c in expanded.columns if c in logged.columns])
        return pd.concat([logged, expanded], axis=1)
