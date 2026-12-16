"""Monitoring and automated retraining as a Prefect flow.

    measure drift and live performance -> retraining needed? -> training flow

This closes the loop of the platform:

    train -> promote -> serve -> log predictions -> monitor -> retrain -> ...

Retraining is automatic; replacing the model is not unconditional
------------------------------------------------------------------
A drift alarm starts a training run, but the retrained model goes through
exactly the same quality gates and champion comparison as any other. If it is
not better than the model already serving, the champion stays and the reason
is recorded. Drift is a reason to *look*, not a reason to ship.

Usage
-----
    python -m pipelines.monitoring_flow                 # monitor, retrain if triggered
    python -m pipelines.monitoring_flow --no-retrain    # monitor only
    python -m pipelines.monitoring_flow --every 3600    # repeat hourly (Ctrl+C to stop)
"""

from __future__ import annotations

import argparse

from prefect import flow, get_run_logger, task

from atlasml.monitoring.job import run_monitoring
from pipelines.training_flow import training_flow


@task(name="measure-drift-and-performance")
def monitor() -> dict:
    return run_monitoring()


@flow(name="atlasml-monitoring")
def monitoring_flow(retrain: bool = True) -> dict:
    """Run one monitoring pass and retrain if the rules say so.

    Returns the monitoring report, with the training summary under
    `retraining.outcome` when a retraining run happened.
    """
    logger = get_run_logger()
    report = monitor()
    logger.info("Monitoring status: %s (model version %s)",
                report["status"], report["model_version"])

    decision = report["retraining"]
    if not decision["triggered"]:
        logger.info("No retraining needed.")
        return report

    for reason in decision["reasons"]:
        logger.warning("Retraining trigger: %s", reason)
    if not retrain:
        logger.info("Retraining was triggered but is switched off for this run.")
        return report

    summary = training_flow()
    decision["outcome"] = {
        "decision": summary["decision"],
        "selected_candidate": summary["selected_candidate"],
        "registered_version": summary["registered_version"],
        "rejection_reasons": summary["rejection_reasons"],
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the AtlasML monitoring flow.")
    parser.add_argument("--no-retrain", action="store_true",
                        help="Report only; never start a training run.")
    parser.add_argument("--every", type=int, default=None, metavar="SECONDS",
                        help="Keep running on this interval instead of once.")
    args = parser.parse_args()

    if args.every:
        # `serve` keeps a lightweight scheduler running in this process.
        monitoring_flow.serve(
            name="atlasml-monitoring-schedule",
            interval=args.every,
            parameters={"retrain": not args.no_retrain},
        )
    else:
        monitoring_flow(retrain=not args.no_retrain)
