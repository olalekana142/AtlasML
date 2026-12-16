"""Request and response shapes for the API: the data contract at the front door.

A transaction has four fields the service cannot work without, plus up to 430
optional ones. Listing every optional field as a typed attribute would create a
430-line class that has to be edited whenever the model's inputs change. So
the contract is enforced in two layers:

1. **Here (Pydantic):** the core fields, their types and their allowed values,
   and the rule that every other value must be a plain number, text, boolean
   or null. This layer does not depend on which model is loaded.

2. **In the service (`ModelService.check_contract`):** the optional fields are
   checked against the *loaded model's* own list of inputs. An unknown field
   name or a wrongly typed value is rejected with a clear message.

Rejecting an unknown field is deliberate. Silently ignoring it would hide the
day an upstream system renames `addr1` to `address1` and the model quietly
starts scoring every transaction with a blank address.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ProductCode = Literal["W", "C", "R", "H", "S"]
CardNetwork = Literal["visa", "mastercard", "american express", "discover"]
CardType = Literal["debit", "credit", "debit or credit", "charge card"]


class Transaction(BaseModel):
    """One transaction to score. Optional model inputs are accepted as extra fields."""

    model_config = ConfigDict(extra="allow")

    TransactionID: int | None = Field(
        default=None, description="Your identifier. Needed to attach a fraud label later.")
    TransactionDT: int = Field(ge=0, description="Seconds from the reference point.")
    TransactionAmt: float = Field(gt=0, description="Transaction amount.")
    ProductCD: ProductCode = Field(description="Product code.")
    card4: CardNetwork | None = None
    card6: CardType | None = None

    @model_validator(mode="after")
    def extra_values_are_scalars(self):
        """Every optional field must hold a single plain value, never a list or object."""
        for name, value in (self.model_extra or {}).items():
            if value is not None and not isinstance(value, (bool, int, float, str)):
                raise ValueError(
                    f"Field '{name}' must be a number, text, boolean or null, "
                    f"not {type(value).__name__}.")
        return self

    def to_record(self) -> dict:
        """The transaction as a flat dictionary, without fields that were not sent."""
        return {k: v for k, v in self.model_dump().items() if v is not None}


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1)


class Prediction(BaseModel):
    request_id: str
    transaction_id: int | None
    fraud_probability: float
    flagged: bool = Field(description="True if the probability is at or above the threshold.")
    decision: Literal["review", "approve"]
    threshold: float
    model_version: str


class BatchResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


class FeedbackItem(BaseModel):
    transaction_id: int
    is_fraud: bool


class FeedbackRequest(BaseModel):
    labels: list[FeedbackItem] = Field(min_length=1)


class ModelInfo(BaseModel):
    model_name: str
    version: str
    candidate: str
    threshold: float
    trained_at: str
    run_id: str
    dataset_sha256: str
    input_fields: int
    test_metrics: dict


class ModelSchema(BaseModel):
    """The optional input fields the serving model accepts."""

    version: str
    accepted_fields: list[str] = Field(description="Every field name a request may contain.")
    numeric_fields: list[str]
    categorical_fields: list[str]


class Health(BaseModel):
    status: Literal["ok", "no_model"]
    model_version: str | None
