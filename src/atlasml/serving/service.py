"""The model behind the API: loading, refreshing, contract checks and scoring.

Versioned inference
-------------------
The service serves whichever model version the registry's `champion` alias
points at. Every so often (see `model_refresh_seconds`) it asks the registry
whether that has changed. When a promotion or rollback moves the alias, the
new version is loaded and swapped in without restarting the API or dropping a
request. Every response names the version that produced it.

This separation matters: *deciding* which model is live happens in the
registry (with gates and an audit trail), and the API simply follows.

Thread safety
-------------
The API answers requests on several threads. A lock ensures only one thread
performs a reload, and the swap itself is a single assignment, so a request
always sees either the old model or the new one, never a mixture.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import ClassVar

import pandas as pd

from atlasml.registry.model_registry import LoadedModel, ModelRegistry

logger = logging.getLogger(__name__)


class ModelNotAvailable(RuntimeError):
    """Raised when a prediction is requested before any model has been promoted."""


class ContractViolation(ValueError):
    """Raised when a request breaks the data contract. Carries every problem found."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


class ModelService:
    """Keeps the champion model loaded and scores transactions with it."""

    # Fields the request schema defines itself; always allowed.
    CORE_FIELDS: ClassVar[set[str]] = {"TransactionID", "TransactionDT", "TransactionAmt", "ProductCD",
                   "card4", "card6"}

    def __init__(self, registry: ModelRegistry, refresh_seconds: float = 30.0):
        self.registry = registry
        self.refresh_seconds = refresh_seconds
        self._loaded: LoadedModel | None = None
        self._last_checked = 0.0
        self._lock = threading.Lock()

    # ------------------------------------------------------------ loading

    @property
    def loaded(self) -> LoadedModel | None:
        return self._loaded

    def refresh(self, force: bool = False) -> bool:
        """Load the champion if it changed. Returns True if a new version was loaded.

        A registry outage does not take the API down: the model already in
        memory keeps serving, and the check is retried on the next cycle.
        """
        if not force and time.monotonic() - self._last_checked < self.refresh_seconds:
            return False

        with self._lock:
            if not force and time.monotonic() - self._last_checked < self.refresh_seconds:
                return False  # another thread refreshed while we waited for the lock
            self._last_checked = time.monotonic()

            try:
                champion = self.registry.champion_version()
                current = self._loaded.version if self._loaded else None
                if champion is None or champion == current:
                    return False
                self._loaded = self.registry.load(champion)
            except Exception:
                logger.exception("Could not refresh the model from the registry.")
                return False

            self._prepare(self._loaded)
            logger.info("Now serving model version %s", self._loaded.version)
            return True

    @staticmethod
    def _prepare(loaded: LoadedModel) -> None:
        """Work out, once per model, which fields it expects and of what kind."""
        features = loaded.model.features
        loaded.numeric_fields = set(features.numeric_columns_)
        loaded.categorical_fields = set(features.categorical_columns_)
        loaded.known_fields = set(features.input_columns_) | ModelService.CORE_FIELDS

    def require_model(self) -> LoadedModel:
        self.refresh()
        if self._loaded is None:
            raise ModelNotAvailable("No model has been promoted yet.")
        return self._loaded

    # --------------------------------------------------------- data contract

    @staticmethod
    def check_contract(record: dict, loaded: LoadedModel) -> None:
        """Check one transaction against the loaded model's expected inputs.

        Raises `ContractViolation` listing every problem, so the caller can fix
        them all in one go.
        """
        problems = []

        unexpected = sorted(set(record) - loaded.known_fields)
        if unexpected:
            shown = ", ".join(unexpected[:10]) + (" ..." if len(unexpected) > 10 else "")
            problems.append(f"unexpected fields: {shown}")

        for name, value in record.items():
            if value is None:
                continue
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if name in loaded.numeric_fields and not is_number:
                problems.append(f"'{name}' must be a number, got {type(value).__name__}")
            elif name in loaded.categorical_fields and is_number:
                problems.append(f"'{name}' must be text or boolean, got a number")

        if problems:
            raise ContractViolation(problems)

    # --------------------------------------------------------------- scoring

    def predict(self, records: list[dict]) -> tuple[list[dict], LoadedModel, float]:
        """Score transactions that have already passed the contract check.

        Returns the predictions, the model that produced them, and the
        inference time in seconds.
        """
        loaded = self.require_model()
        for record in records:
            self.check_contract(record, loaded)

        started = time.perf_counter()
        probabilities = loaded.model.fraud_probability(pd.DataFrame(records))
        seconds = time.perf_counter() - started

        threshold = loaded.threshold
        results = []
        for record, probability in zip(records, probabilities):
            flagged = bool(probability >= threshold)
            results.append({
                "request_id": str(uuid.uuid4()),
                "transaction_id": record.get("TransactionID"),
                "fraud_probability": float(probability),
                "flagged": flagged,
                "decision": "review" if flagged else "approve",
                "threshold": threshold,
                "model_version": loaded.version,
            })
        return results, loaded, seconds

    def schema(self) -> dict:
        """The input fields the serving model accepts, by kind."""
        loaded = self.require_model()
        return {
            "version": loaded.version,
            "accepted_fields": sorted(loaded.known_fields),
            "numeric_fields": sorted(loaded.numeric_fields),
            "categorical_fields": sorted(loaded.categorical_fields),
        }

    def info(self) -> dict:
        loaded = self.require_model()
        policy = loaded.policy
        return {
            "model_name": policy["model_name"],
            "version": loaded.version,
            "candidate": policy["candidate"],
            "threshold": loaded.threshold,
            "trained_at": policy["trained_at"],
            "run_id": loaded.run_id,
            "dataset_sha256": policy["dataset_sha256"],
            "input_fields": len(policy["input_columns"]),
            "test_metrics": policy["test_metrics"],
        }
