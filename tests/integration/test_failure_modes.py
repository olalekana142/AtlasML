"""The failure cases the design claims to handle, actually exercised.

Three things the README asserts but did not test:

    1. A registry outage does not take the API down: the model already in
       memory keeps serving.
    2. A model whose artifact cannot be loaded does not crash the service; a
       working model keeps serving, and if none was ever loaded the caller gets
       a clean "no model" error, not an exception from deep inside MLflow.
    3. A promotion interrupted between its two alias writes leaves the old
       champion in place, and can be completed on a retry.
"""

from __future__ import annotations

import mlflow
import pytest
from mlflow.exceptions import MlflowException
from sklearn.dummy import DummyClassifier

from atlasml.registry.model_registry import CHAMPION, ModelRegistry
from atlasml.serving.service import ModelNotAvailable, ModelService
from atlasml.tracking.experiments import configure_tracking

pytestmark = pytest.mark.integration

# A contract-valid transaction (core fields only), enough to score.
VALID_RECORD = {
    "TransactionDT": 4_000_000,
    "TransactionAmt": 120.50,
    "ProductCD": "C",
    "card4": "visa",
    "card6": "debit",
}


@pytest.fixture
def registry(first_training_run, test_configs, tracking_uri) -> ModelRegistry:
    """A registry over the shared test store, which already has one champion."""
    name = test_configs["training"]["tracking"]["registered_model_name"]
    return ModelRegistry(name, tracking_uri)


def _raise(exc):
    """Return a function that raises `exc`, for monkeypatching a method to fail."""
    def fail(*args, **kwargs):
        raise exc
    return fail


# --------------------------------------------------------------------------- #
# 1. Registry outage
# --------------------------------------------------------------------------- #
def test_registry_outage_keeps_the_loaded_model_serving(registry, monkeypatch):
    service = ModelService(registry, refresh_seconds=0)
    loaded = service.require_model()           # loads the champion
    assert loaded is not None
    serving_version = service.loaded.version

    # The registry goes down.
    monkeypatch.setattr(service.registry, "champion_version",
                        _raise(MlflowException("registry unreachable")))

    assert service.refresh(force=True) is False    # outage handled, no swap
    assert service.loaded.version == serving_version

    # Scoring still works on the model already in memory.
    results, used, _ = service.predict([VALID_RECORD])
    assert results[0]["model_version"] == serving_version
    assert used.version == serving_version


# --------------------------------------------------------------------------- #
# 2. Missing model artifact
# --------------------------------------------------------------------------- #
def test_missing_artifact_keeps_the_working_model(registry, monkeypatch):
    service = ModelService(registry, refresh_seconds=0)
    service.require_model()
    working_version = service.loaded.version

    # A new champion is announced, but its artifact cannot be loaded.
    monkeypatch.setattr(service.registry, "champion_version", lambda: "9999")
    monkeypatch.setattr(service.registry, "load", _raise(OSError("model artifact missing")))

    assert service.refresh(force=True) is False
    assert service.loaded.version == working_version   # still serving the good one


def test_missing_artifact_with_no_prior_model_raises_a_clean_error(registry, monkeypatch):
    service = ModelService(registry, refresh_seconds=0)
    # A champion exists, but loading its artifact fails, and nothing is loaded yet.
    monkeypatch.setattr(service.registry, "load", _raise(OSError("model artifact missing")))

    with pytest.raises(ModelNotAvailable):
        service.require_model()
    assert service.loaded is None                      # no half-loaded state


# --------------------------------------------------------------------------- #
# 3. Promotion interrupted between its two alias writes
# --------------------------------------------------------------------------- #
@pytest.fixture
def two_version_registry(tmp_path) -> tuple[ModelRegistry, str, str]:
    """An isolated registry with two versions, champion set to the first.

    Uses trivial models so it stays fast and does not touch the shared store;
    the test only exercises alias writes, not the models themselves.
    """
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    configure_tracking(uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)

    registry = ModelRegistry("failure-mode-model", uri)
    model_uris = []
    for _ in range(2):
        with mlflow.start_run():
            estimator = DummyClassifier(strategy="prior").fit([[0], [1]], [0, 1])
            info = mlflow.sklearn.log_model(estimator, name="model")
            model_uris.append(info.model_uri)

    v1 = registry.register(model_uris[0])
    v2 = registry.register(model_uris[1])
    registry.promote(v1)
    return registry, v1, v2


def test_interrupted_promotion_leaves_the_old_champion_and_recovers(
    two_version_registry, monkeypatch
):
    registry, v1, v2 = two_version_registry
    assert registry.champion_version() == v1

    real_set_alias = registry.client.set_registered_model_alias

    def fail_on_champion(name, alias, version):
        # Let the `previous` write succeed, then crash before `champion` moves.
        if alias == CHAMPION:
            raise MlflowException("crashed before the champion alias moved")
        return real_set_alias(name, alias, version)

    monkeypatch.setattr(registry.client, "set_registered_model_alias", fail_on_champion)

    with pytest.raises(MlflowException):
        registry.promote(v2)

    # The half-finished promotion did not put an un-promoted version in service.
    assert registry.champion_version() == v1

    # Retrying after the outage completes the promotion.
    monkeypatch.undo()
    registry.promote(v2)
    assert registry.champion_version() == v2
    assert registry.previous_version() == v1
