"""Shared test fixtures.

The tests never touch the real dataset, the real MLflow store or the real
prediction log. They use a small synthetic table shaped like the real one
(same column names and kinds, a learnable fraud signal) and write everything
to temporary folders. That keeps the suite fast and runnable in CI, where the
real data does not exist.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from atlasml.config import load_configs

SECONDS_PER_DAY = 86400


def make_transactions(rows: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Build a synthetic transaction table with a learnable fraud signal."""
    rng = np.random.default_rng(seed)

    product = rng.choice(list("WCRHS"), rows, p=[0.60, 0.15, 0.10, 0.10, 0.05])
    amount = np.round(rng.lognormal(4.0, 1.0, rows) + 1.0, 2)
    c1 = rng.poisson(2.0, rows).astype(float)
    d1 = rng.exponential(50.0, rows)
    d1[rng.random(rows) < 0.2] = np.nan
    has_identity = rng.random(rows) < 0.3

    # Fraud is more likely for product C, high C1 counts and a blank D1,
    # mirroring the real data, where missingness itself carries signal.
    logit = -5.0 + 1.5 * (product == "C") + 0.7 * c1 + 1.0 * np.isnan(d1)
    is_fraud = (rng.random(rows) < 1.0 / (1.0 + np.exp(-logit))).astype(int)

    return pd.DataFrame({
        "TransactionID": np.arange(1_000_000, 1_000_000 + rows),
        "isFraud": is_fraud,
        "TransactionDT": np.sort(rng.integers(SECONDS_PER_DAY, 60 * SECONDS_PER_DAY, rows)),
        "TransactionAmt": amount,
        "ProductCD": product,
        "card1": rng.integers(1000, 1100, rows),
        "card4": rng.choice(["visa", "mastercard"], rows),
        "card6": rng.choice(["debit", "credit"], rows),
        "addr1": rng.choice([100.0, 200.0, 300.0, np.nan], rows),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], rows),
        "C1": c1,
        "D1": d1,
        "M6": rng.choice(np.array([True, False, None], dtype=object), rows),
        "id_02": np.where(has_identity, rng.normal(1e5, 3e4, rows), np.nan),
        "DeviceType": np.where(has_identity, rng.choice(["desktop", "mobile"], rows), None),
    })


@pytest.fixture(scope="session")
def transactions() -> pd.DataFrame:
    return make_transactions()


@pytest.fixture(scope="session")
def test_configs() -> dict:
    """The project configs, with small fast models and gates suited to synthetic data."""
    configs = load_configs()
    configs["model"]["candidates"] = {
        "prior_baseline": {"type": "dummy"},
        "logistic_regression": {
            "type": "logistic_regression",
            "params": {"C": 0.1, "max_iter": 200, "class_weight": "balanced"},
        },
        "lightgbm": {
            "type": "lightgbm",
            "params": {"n_estimators": 80, "learning_rate": 0.1, "num_leaves": 15,
                       "min_child_samples": 20, "random_state": 42, "n_jobs": 1},
            "early_stopping_rounds": 20,
        },
    }
    configs["model"]["features"]["rare_category_min_count"] = 5
    configs["training"]["quality_gates"] = {
        "min_pr_auc": 0.15,
        "min_roc_auc": 0.70,
        "min_recall_at_precision": 0.0,
        "max_brier_vs_prior_ratio": 1.0,
        "min_pr_auc_lift_over_baseline": -1.0,
        "min_cost_saving_share": 0.0,
    }
    configs["training"]["reference_sample_rows"] = 500
    return configs


@pytest.fixture(scope="session")
def tracking_uri(tmp_path_factory) -> str:
    """A throwaway MLflow store (runs, registry and artifacts) for the whole session."""
    folder = tmp_path_factory.mktemp("mlflow")
    return f"sqlite:///{(folder / 'mlflow.db').as_posix()}"


@pytest.fixture(scope="session")
def first_training_run(transactions, test_configs, tracking_uri, tmp_path_factory) -> dict:
    """Train once on the synthetic data; the first model has no champion to beat."""
    from atlasml.models.training import run_training

    return run_training(
        configs=test_configs,
        frame=transactions,
        tracking_uri=tracking_uri,
        report_dir=tmp_path_factory.mktemp("training_report"),
    )
