"""The prediction log: what goes in must come back out, joined to its labels."""

import pytest

from atlasml.monitoring.store import PredictionStore


@pytest.fixture
def store(tmp_path) -> PredictionStore:
    return PredictionStore(f"sqlite:///{(tmp_path / 'log.db').as_posix()}")


def _prediction(number: int, version: str = "1", score: float = 0.2) -> dict:
    return {
        "request_id": f"request-{number}",
        "transaction_id": 5000 + number,
        "model_version": version,
        "score": score,
        "flagged": score >= 0.5,
        "threshold": 0.5,
        "latency_ms": 3.0,
        "amount": 42.0,
        "features": {"TransactionAmt": 42.0, "ProductCD": "W", "card1": 1234 + number},
    }


def test_logged_predictions_come_back_with_their_request_fields(store):
    store.log_predictions([_prediction(1), _prediction(2)])

    recent = store.recent_predictions(limit=10)

    assert store.count_predictions() == 2
    assert set(recent["ProductCD"]) == {"W"}
    assert sorted(recent["card1"]) == [1235, 1236]
    assert "features" not in recent.columns


def test_predictions_can_be_filtered_by_model_version(store):
    store.log_predictions([_prediction(1, "1"), _prediction(2, "2"), _prediction(3, "2")])

    assert len(store.recent_predictions(10, model_version="2")) == 2
    assert len(store.recent_predictions(10, model_version="9")) == 0


def test_limit_keeps_the_newest_predictions(store):
    store.log_predictions([_prediction(n) for n in range(20)])

    assert len(store.recent_predictions(limit=5)) == 5


def test_feedback_is_joined_to_the_prediction_it_belongs_to(store):
    store.log_predictions([_prediction(1, score=0.9), _prediction(2), _prediction(3)])

    stored = store.record_feedback([
        {"transaction_id": 5001, "is_fraud": True},
        {"transaction_id": 5002, "is_fraud": False},
        {"transaction_id": 9999, "is_fraud": True},      # never scored: no match
    ])
    labelled = store.labelled_predictions(limit=10)

    assert stored == 3
    assert len(labelled) == 2
    by_id = labelled.set_index("transaction_id")
    assert bool(by_id.loc[5001, "is_fraud"]) is True and bool(by_id.loc[5001, "flagged"]) is True
    assert bool(by_id.loc[5002, "is_fraud"]) is False


def test_a_later_label_replaces_an_earlier_one(store):
    store.log_predictions([_prediction(1)])
    store.record_feedback([{"transaction_id": 5001, "is_fraud": False}])
    store.record_feedback([{"transaction_id": 5001, "is_fraud": True}])

    labelled = store.labelled_predictions(limit=10)

    assert len(labelled) == 1 and bool(labelled["is_fraud"].iloc[0]) is True


def test_empty_writes_are_harmless(store):
    store.log_predictions([])

    assert store.record_feedback([]) == 0
    assert store.recent_predictions(10).empty
