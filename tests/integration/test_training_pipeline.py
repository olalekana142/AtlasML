"""The training pipeline end to end, on synthetic data and a throwaway MLflow store.

These tests follow a model through its whole life: trained, gated, promoted,
challenged by a retrain that is no better, replaced, and rolled back.
They run in order and share one registry, the way real history accumulates.
"""

import copy

import mlflow
import pytest

from atlasml.models.training import run_training
from atlasml.registry.model_registry import ModelRegistry

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def registry(first_training_run, test_configs, tracking_uri) -> ModelRegistry:
    name = test_configs["training"]["tracking"]["registered_model_name"]
    return ModelRegistry(name, tracking_uri)


def test_first_model_passes_the_gates_and_is_promoted(first_training_run, registry):
    summary = first_training_run

    assert summary["decision"] == "promoted"
    assert summary["registered_version"] == "1"
    assert registry.champion_version() == "1"
    assert summary["quality_gates"]["passed"]
    assert summary["champion"]["comparison"] == "no champion exists yet"


def test_time_periods_do_not_overlap(first_training_run, transactions):
    boundaries = first_training_run["boundaries"]
    rows = first_training_run["rows"]

    assert boundaries["train_end"] < boundaries["validation_end"] < boundaries["data_end"]
    assert rows["train"] + rows["validation"] + rows["test"] == len(transactions)


def test_every_candidate_was_tracked_and_the_baseline_is_beaten(first_training_run):
    candidates = first_training_run["candidates"]

    assert set(candidates) == {"prior_baseline", "logistic_regression", "lightgbm"}
    best = first_training_run["selected_candidate"]
    assert candidates[best]["validation_pr_auc"] > 2 * candidates["prior_baseline"][
        "validation_pr_auc"]

    runs = mlflow.search_runs(
        search_all_experiments=True,
        filter_string=f"tags.pipeline_id = '{first_training_run['pipeline_id']}'")
    assert len(runs) == 3


def test_the_registered_model_scores_raw_transactions(first_training_run, registry, transactions):
    loaded = registry.load_champion()

    probabilities = loaded.model.fraud_probability(transactions.tail(200))

    assert loaded.version == "1"
    assert probabilities.shape == (200,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert loaded.threshold == pytest.approx(first_training_run["test_metrics"]["threshold"])


def test_policy_and_reference_sample_travel_with_the_model(first_training_run, registry):
    loaded = registry.load_champion()
    reference = registry.load_reference(loaded.run_id)

    assert loaded.policy["boundaries"] == first_training_run["boundaries"]
    assert loaded.policy["costs"]["review_cost"] == 10.0
    assert "TransactionID" not in loaded.policy["input_columns"]
    assert "isFraud" not in loaded.policy["input_columns"]
    assert len(reference) == 500
    assert {"score", "TransactionAmt", "ProductCD"} <= set(reference.columns)


def test_retraining_on_the_same_data_does_not_replace_the_champion(
        first_training_run, registry, transactions, test_configs, tracking_uri, tmp_path):
    summary = run_training(
        configs=test_configs, frame=transactions, tracking_uri=tracking_uri, report_dir=tmp_path)

    assert summary["decision"] == "rejected_not_better_than_champion"
    assert summary["registered_version"] is None
    assert summary["champion"]["comparison"] == "same test period"
    assert any("pr_auc_improvement" in reason for reason in summary["rejection_reasons"])
    assert registry.champion_version() == "1"
    assert (tmp_path / "last_run.json").is_file()


def test_a_model_below_the_quality_bar_is_rejected_and_not_stored(
        first_training_run, registry, transactions, test_configs, tracking_uri, tmp_path):
    strict = copy.deepcopy(test_configs)
    strict["training"]["quality_gates"]["min_pr_auc"] = 0.999
    versions_before = len(registry.status()["versions"])

    summary = run_training(
        configs=strict, frame=transactions, tracking_uri=tracking_uri, report_dir=tmp_path)

    assert summary["decision"] == "rejected_quality_gates"
    assert any(reason.startswith("pr_auc:") for reason in summary["rejection_reasons"])
    assert registry.champion_version() == "1"
    assert len(registry.status()["versions"]) == versions_before


def test_a_model_trained_on_older_data_is_not_compared_unfairly(
        first_training_run, registry, transactions, test_configs, tracking_uri, tmp_path):
    """The champion was fitted on rows inside this run's test period, so comparing
    the two there would flatter the champion. The pipeline must refuse to."""
    # Gates are opened wide so that only the comparison rule can reject this run.
    lenient = copy.deepcopy(test_configs)
    lenient["training"]["quality_gates"].update(
        min_pr_auc=0.0, min_roc_auc=0.0, max_brier_vs_prior_ratio=10.0,
        min_cost_saving_share=-10.0)

    summary = run_training(
        configs=lenient, frame=transactions, as_of_fraction=0.6,
        tracking_uri=tracking_uri, report_dir=tmp_path)

    assert summary["champion"]["comparison"].startswith("skipped")
    assert summary["decision"] == "rejected_not_better_than_champion"
    assert registry.champion_version() == "1"


def test_no_promote_never_changes_the_registry(
        transactions, test_configs, tmp_path):
    uri = f"sqlite:///{(tmp_path / 'separate.db').as_posix()}"

    summary = run_training(
        configs=test_configs, frame=transactions, promote=False,
        tracking_uri=uri, report_dir=tmp_path)

    name = test_configs["training"]["tracking"]["registered_model_name"]
    assert summary["decision"] == "passed_not_promoted"
    assert ModelRegistry(name, uri).champion_version() is None


def test_promotion_and_rollback_move_the_aliases(first_training_run, registry):
    # Register the same model again as a new version, standing in for a later retrain.
    second = registry.register(f"runs:/{first_training_run['run_id']}/model")

    promoted = registry.promote(second)
    assert promoted == {"champion": second, "previous": "1", "changed": True}
    assert registry.load_champion().version == second

    rolled_back = registry.rollback()
    assert rolled_back == {"champion": "1", "previous": second, "changed": True}
    assert registry.champion_version() == "1"

    # Rolling back again undoes the rollback.
    assert registry.rollback()["champion"] == second
    registry.rollback()
    assert registry.champion_version() == "1"


def test_rollback_without_history_is_refused(test_configs, tmp_path):
    name = test_configs["training"]["tracking"]["registered_model_name"]
    empty = ModelRegistry(name, f"sqlite:///{(tmp_path / 'empty.db').as_posix()}")

    assert empty.champion_version() is None
    with pytest.raises(RuntimeError):
        empty.rollback()
