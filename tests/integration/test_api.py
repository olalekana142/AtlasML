"""The API end to end: a real model from the test registry, a temporary
prediction log, and requests made through FastAPI's test client."""

import json

import pytest
from fastapi.testclient import TestClient

from atlasml.monitoring.job import run_monitoring
from atlasml.monitoring.service_metrics import ServiceMetrics
from atlasml.monitoring.store import PredictionStore
from atlasml.registry.model_registry import ModelRegistry
from atlasml.serving.app import create_app
from atlasml.serving.service import ModelService

pytestmark = pytest.mark.integration

TRANSACTION = {
    "TransactionID": 77001,
    "TransactionDT": 4_000_000,
    "TransactionAmt": 120.50,
    "ProductCD": "C",
    "card1": 1042,
    "card4": "visa",
    "card6": "debit",
    "C1": 6,
    "P_emaildomain": "gmail.com",
    "M6": True,
}


@pytest.fixture(scope="module")
def registry(first_training_run, test_configs, tracking_uri) -> ModelRegistry:
    name = test_configs["training"]["tracking"]["registered_model_name"]
    return ModelRegistry(name, tracking_uri)


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> PredictionStore:
    path = tmp_path_factory.mktemp("api") / "predictions.db"
    return PredictionStore(f"sqlite:///{path.as_posix()}")


@pytest.fixture(scope="module")
def client(registry, store):
    app = create_app(ModelService(registry, refresh_seconds=3600), store, ServiceMetrics())
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_the_serving_version(client, registry):
    body = client.get("/health").json()

    assert body == {"status": "ok", "model_version": registry.champion_version()}


def test_model_endpoint_describes_the_champion(client, first_training_run):
    body = client.get("/model").json()

    assert body["candidate"] == first_training_run["selected_candidate"]
    assert body["threshold"] == pytest.approx(first_training_run["test_metrics"]["threshold"])
    assert body["test_metrics"]["pr_auc"] == pytest.approx(
        first_training_run["test_metrics"]["pr_auc"])


def test_schema_endpoint_lists_what_a_request_may_contain(client):
    body = client.get("/model/schema").json()

    assert "C1" in body["numeric_fields"]
    assert "ProductCD" in body["categorical_fields"]
    assert "TransactionID" in body["accepted_fields"]
    assert "isFraud" not in body["accepted_fields"]


def test_a_valid_transaction_gets_a_versioned_decision(client, registry):
    response = client.post("/predict", json=TRANSACTION)
    body = response.json()

    assert response.status_code == 200
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["flagged"] == (body["fraud_probability"] >= body["threshold"])
    assert body["decision"] == ("review" if body["flagged"] else "approve")
    assert body["model_version"] == registry.champion_version()
    assert body["transaction_id"] == 77001


def test_only_the_core_fields_are_required(client):
    minimal = {"TransactionDT": 100, "TransactionAmt": 9.99, "ProductCD": "W"}

    assert client.post("/predict", json=minimal).status_code == 200


@pytest.mark.parametrize("change, reason", [
    ({"TransactionAmt": -5}, "negative amount"),
    ({"TransactionAmt": "a lot"}, "amount is not a number"),
    ({"ProductCD": "Z"}, "unknown product code"),
    ({"card4": "diners"}, "unknown card network"),
    ({"TransactionDT": None}, "missing time"),
    ({"C1": [1, 2]}, "a list where one value is expected"),
])
def test_schema_violations_are_rejected(client, change, reason):
    response = client.post("/predict", json={**TRANSACTION, **change})

    assert response.status_code == 422, reason


def test_an_unexpected_field_is_rejected_by_name(client):
    response = client.post("/predict", json={**TRANSACTION, "address1": 100})

    assert response.status_code == 422
    assert "unexpected fields: address1" in response.json()["problems"]


def test_a_wrongly_typed_model_input_is_rejected(client):
    response = client.post("/predict", json={**TRANSACTION, "C1": "six", "P_emaildomain": 7})
    problems = " ".join(response.json()["problems"])

    assert response.status_code == 422
    assert "'C1' must be a number" in problems
    assert "'P_emaildomain' must be text" in problems


def test_the_label_cannot_be_sent_as_an_input(client):
    response = client.post("/predict", json={**TRANSACTION, "isFraud": 1})

    assert response.status_code == 422


def test_batch_scoring_matches_single_scoring(client):
    single = client.post("/predict", json=TRANSACTION).json()
    other = {**TRANSACTION, "TransactionID": 77002, "ProductCD": "W", "C1": 0}

    batch = client.post("/predict/batch", json={"transactions": [TRANSACTION, other]}).json()

    assert len(batch["predictions"]) == 2
    assert batch["predictions"][0]["fraud_probability"] == pytest.approx(
        single["fraud_probability"])
    assert batch["predictions"][1]["transaction_id"] == 77002


def test_one_bad_transaction_rejects_the_whole_batch(client):
    bad = {**TRANSACTION, "mystery": 1}

    response = client.post("/predict/batch", json={"transactions": [TRANSACTION, bad]})

    assert response.status_code == 422


def test_an_oversized_batch_is_refused(client):
    too_many = [{"TransactionDT": 1, "TransactionAmt": 1.0, "ProductCD": "W"}] * 1001

    assert client.post("/predict/batch", json={"transactions": too_many}).status_code == 413


def test_predictions_are_logged_and_can_be_labelled_later(client, store):
    before = store.count_predictions()
    client.post("/predict", json={**TRANSACTION, "TransactionID": 88001})

    response = client.post("/feedback", json={
        "labels": [{"transaction_id": 88001, "is_fraud": True}]})
    labelled = store.labelled_predictions(limit=100)

    assert store.count_predictions() == before + 1
    assert response.json() == {"stored": 1}
    assert 88001 in set(labelled["transaction_id"])
    logged = store.recent_predictions(limit=1)
    assert logged["ProductCD"].iloc[0] == "C"        # the request itself is kept


def test_metrics_endpoint_exposes_prometheus_counters(client, registry):
    client.post("/predict", json=TRANSACTION)
    client.post("/predict", json={**TRANSACTION, "nonsense": 1})

    text = client.get("/metrics").text

    assert "atlasml_predictions_total{" in text
    assert f'model_version="{registry.champion_version()}"' in text
    assert 'atlasml_http_requests_total{endpoint="/predict",status="422"}' in text
    assert "atlasml_rejected_requests_total" in text
    assert "atlasml_model_loaded 1.0" in text


def test_a_promotion_is_picked_up_without_a_restart(client, registry, first_training_run):
    original = registry.champion_version()
    newer = registry.register(f"runs:/{first_training_run['run_id']}/model")
    registry.promote(newer)
    try:
        reloaded = client.post("/admin/reload").json()
        served = client.post("/predict", json=TRANSACTION).json()["model_version"]

        assert reloaded == {"reloaded": True, "model_version": newer}
        assert served == newer
    finally:
        registry.promote(original)
        assert client.post("/admin/reload").json()["model_version"] == original


def test_a_model_found_by_the_periodic_check_is_published_in_the_metrics(
        registry, first_training_run, tmp_path):
    """Regression test: the version metric used to update only on a manual reload."""
    original = registry.champion_version()
    store = PredictionStore(f"sqlite:///{(tmp_path / 'log.db').as_posix()}")
    app = create_app(ModelService(registry, refresh_seconds=0), store, ServiceMetrics())
    newer = registry.register(f"runs:/{first_training_run['run_id']}/model")

    with TestClient(app) as fresh_client:
        assert f'version="{original}"' in fresh_client.get("/metrics").text
        registry.promote(newer)
        try:
            # No reload call: an ordinary request triggers the registry check.
            assert fresh_client.get("/health").json()["model_version"] == newer
            text = fresh_client.get("/metrics").text
            assert f'version="{newer}"' in text
            assert f'version="{original}"' not in text.split("atlasml_model_info")[-1]
        finally:
            registry.promote(original)


def test_monitoring_reads_the_prediction_log(client, registry, store, transactions,
                                             test_configs, tmp_path):
    """Send traffic through the API, then let the monitoring job judge it."""
    accepted = set(client.get("/model/schema").json()["accepted_fields"])
    rows = transactions.tail(300)
    payload = [
        {k: v for k, v in record.items() if k in accepted and v is not None}
        for record in json.loads(rows.to_json(orient="records"))
    ]
    client.post("/predict/batch", json={"transactions": payload}).raise_for_status()
    client.post("/feedback", json={"labels": [
        {"transaction_id": int(row.TransactionID), "is_fraud": bool(row.isFraud)}
        for row in rows.itertuples()]}).raise_for_status()

    configs = {**test_configs, "monitoring": {
        **test_configs["monitoring"],
        "drift": {**test_configs["monitoring"]["drift"], "min_predictions": 200},
        "performance": {"min_labelled": 100, "min_pr_auc_ratio": 0.8},
    }}
    report = run_monitoring(store, registry, configs, report_dir=tmp_path, html_report=False)

    assert report["status"] == "ok"
    assert report["model_version"] == registry.champion_version()
    assert report["data"]["features_monitored"] > 0
    assert report["performance"]["labelled_predictions"] >= 300
    assert report["operations"]["predictions"] >= 300
    assert (tmp_path / "latest.json").is_file()


def test_monitoring_waits_for_enough_predictions(registry, test_configs, tmp_path):
    empty = PredictionStore(f"sqlite:///{(tmp_path / 'empty.db').as_posix()}")

    report = run_monitoring(empty, registry, test_configs, report_dir=tmp_path,
                            html_report=False)

    assert report["status"] == "insufficient_data"
    assert report["retraining"]["triggered"] is False


def test_the_api_answers_honestly_when_no_model_exists(test_configs, tmp_path):
    name = test_configs["training"]["tracking"]["registered_model_name"]
    empty_registry = ModelRegistry(name, f"sqlite:///{(tmp_path / 'none.db').as_posix()}")
    store = PredictionStore(f"sqlite:///{(tmp_path / 'log.db').as_posix()}")
    app = create_app(ModelService(empty_registry), store, ServiceMetrics())

    with TestClient(app) as empty_client:
        assert empty_client.get("/health").json() == {"status": "no_model",
                                                      "model_version": None}
        assert empty_client.post("/predict", json=TRANSACTION).status_code == 503
        assert "atlasml_model_loaded 0.0" in empty_client.get("/metrics").text
