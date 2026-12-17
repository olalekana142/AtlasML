"""The training pipeline as a Prefect flow.

    ingest (optional) -> validate the data contract -> train, evaluate, gate, promote

What Prefect adds
-----------------
The steps themselves are ordinary functions in `src/atlasml`, and each can be
run on its own from the command line. Wrapping them in a flow adds what a
script lacks: every run is recorded with its parameters, each step has a
visible state and duration, a failed step stops the ones after it, and the
same flow can later be put on a schedule without changing its code.

A failed data contract stops the flow before any model is trained. Training on
data that broke its contract would produce a model nobody should trust, and it
would cost ten minutes of compute to find that out.

Usage
-----
    python -m pipelines.training_flow
    python -m pipelines.training_flow --as-of-fraction 0.8
    python -m pipelines.training_flow --reingest --candidates logistic_regression lightgbm
"""

from __future__ import annotations

import argparse

from prefect import flow, get_run_logger, task

from atlasml.config import load_config, resolve_path
from atlasml.data.ingestion import ingest
from atlasml.lineage.manifest import write_manifest
from atlasml.models.training import run_training
from atlasml.validation.validation import validate_parquet


@task(name="ingest-raw-data")
def ingest_data() -> dict:
    """Check and join the raw CSV files into the training table."""
    paths = load_config("data")["paths"]
    return ingest(resolve_path(paths["raw_dir"]), resolve_path(paths["training_table"]))


@task(name="validate-data-contract")
def validate_data() -> dict:
    """Check the training table against the data contract; fail the flow if it breaks."""
    table = resolve_path(load_config("data")["paths"]["training_table"])
    report = validate_parquet(table)
    if report["status"] != "passed":
        raise ValueError(
            f"Data contract failed: {report['failed_batches']} failed batches, "
            f"null-rate violations: {report['null_rate_violations']}")
    return report


@task(name="record-dataset-lineage")
def record_lineage() -> dict:
    """Write the dataset lineage manifest for the table about to be trained on.

    Runs after validation so the manifest can reference the contract verdict. It
    is a standalone, git-tracked artifact rather than a DVC stage: the manifest
    carries a timestamp and git commit by design, so it would always read as
    "changed" in a DVC pipeline. See atlasml.lineage.manifest.
    """
    table = resolve_path(load_config("data")["paths"]["training_table"])
    output = resolve_path("artifacts/dataset_manifest.json")
    return write_manifest(table, output)


@task(name="train-evaluate-promote")
def train_models(
    candidates: list[str] | None, as_of_fraction: float | None, promote: bool
) -> dict:
    """Train every candidate, apply the gates and promote the winner if it earns it."""
    return run_training(candidates=candidates, as_of_fraction=as_of_fraction, promote=promote)


@flow(name="atlasml-training")
def training_flow(
    candidates: list[str] | None = None,
    as_of_fraction: float | None = None,
    promote: bool = True,
    reingest: bool = False,
) -> dict:
    """Run the training pipeline end to end and return the training summary.

    Args:
        candidates: Train only these candidates (all of them if omitted).
        as_of_fraction: Use only the earliest share of the data.
        promote: If False, evaluate and log but never change the champion.
        reingest: Rebuild the training table from the raw CSVs first.
    """
    logger = get_run_logger()

    if reingest:
        ingest_data()
    validation = validate_data()
    logger.info("Data contract passed: %s rows", validation["total_rows"])

    manifest = record_lineage()
    logger.info("Dataset lineage recorded: dvc hash %s (%s)",
                manifest["dvc_output_hash"]["value"], manifest["dvc_output_hash"]["source"])

    summary = train_models(candidates, as_of_fraction, promote)
    logger.info("Decision: %s (selected %s, version %s)", summary["decision"],
                summary["selected_candidate"], summary["registered_version"])
    for reason in summary["rejection_reasons"]:
        logger.info("Not passed: %s", reason)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the AtlasML training flow.")
    parser.add_argument("--candidates", nargs="+", default=None)
    parser.add_argument("--as-of-fraction", type=float, default=None)
    parser.add_argument("--no-promote", action="store_true")
    parser.add_argument("--reingest", action="store_true")
    args = parser.parse_args()

    training_flow(
        candidates=args.candidates,
        as_of_fraction=args.as_of_fraction,
        promote=not args.no_promote,
        reingest=args.reingest,
    )
