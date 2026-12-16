"""The monitoring run: read the prediction log, measure drift, decide on retraining.

One run answers four questions about the model that is serving right now:

    1. Have its inputs drifted away from its reference sample?
    2. Has the distribution of its scores drifted?
    3. Where true outcomes are known, is it still performing as it did in testing?
    4. Is the service answering within its latency budget?

and then applies the retraining rules from `configs/monitoring.yaml`.

Outputs
-------
    artifacts/monitoring/latest.json         the most recent report (the API reads
                                             this to publish drift gauges)
    artifacts/monitoring/history/<time>.json every report, kept for the record
    artifacts/monitoring/drift_report.html   Evidently's detailed report for a person

This module only *decides*. Acting on the decision (starting a training run)
is the job of the orchestration flow in `pipelines/monitoring_flow.py`, so the
measurement can be run and tested on its own.

Usage
-----
    python -m atlasml.monitoring.job
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from atlasml.config import load_configs, resolve_path
from atlasml.monitoring.drift import (
    data_drift_report,
    operations_report,
    performance_report,
    retraining_decision,
    save_evidently_report,
)
from atlasml.monitoring.store import PredictionStore
from atlasml.registry.model_registry import ModelRegistry

logger = logging.getLogger(__name__)

REPORT_DIR = "artifacts/monitoring"


def _write_report(report: dict, report_dir: Path) -> None:
    """Save the report as `latest.json` and as a timestamped copy."""
    text = json.dumps(report, indent=2, default=str)
    history = report_dir / "history"
    history.mkdir(parents=True, exist_ok=True)
    stamp = report["generated_at"].replace(":", "").replace("-", "")[:15]
    (history / f"{stamp}.json").write_text(text, encoding="utf-8")
    (report_dir / "latest.json").write_text(text, encoding="utf-8")


def run_monitoring(
    store: PredictionStore | None = None,
    registry: ModelRegistry | None = None,
    configs: dict | None = None,
    report_dir: Path | None = None,
    html_report: bool = True,
) -> dict:
    """Run one monitoring pass and return (and save) the report.

    The report's `status` is one of:
        "no_model"           nothing has been promoted yet;
        "insufficient_data"  too few predictions to judge drift fairly;
        "ok"                 everything was measured.
    Retraining can only be triggered when the status is "ok".
    """
    configs = configs or load_configs()
    settings = configs["monitoring"]
    drift_settings = settings["drift"]
    store = store or PredictionStore()
    registry = registry or ModelRegistry()
    report_dir = Path(report_dir) if report_dir else resolve_path(REPORT_DIR)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "ok",
        "model_version": None,
        # Present in every report so dashboards never meet a missing key.
        "data": {"drifted_share": 0.0, "score_psi": 0.0},
        "retraining": {"triggered": False, "reasons": []},
    }

    champion = registry.champion_version()
    if champion is None:
        report["status"] = "no_model"
        _write_report(report, report_dir)
        return report
    report["model_version"] = champion

    # Only predictions made by the current champion are judged against the
    # champion's reference sample. Mixing versions would blur both.
    current = store.recent_predictions(drift_settings["window_size"], model_version=champion)
    report["window"] = {"predictions": len(current),
                        "minimum_required": drift_settings["min_predictions"]}
    if len(current) < drift_settings["min_predictions"]:
        report["status"] = "insufficient_data"
        _write_report(report, report_dir)
        return report

    details = registry.client.get_model_version(registry.model_name, champion)
    policy = registry.load_policy(details.run_id)
    reference = registry.load_reference(details.run_id)

    report["data"] = data_drift_report(reference, current, drift_settings)
    report["performance"] = performance_report(
        store.labelled_predictions(drift_settings["window_size"], model_version=champion),
        policy, settings["performance"])
    report["operations"] = operations_report(current, settings["operations"])
    report["retraining"] = retraining_decision(
        report["data"], report["performance"], settings["retraining"])

    if html_report:
        report["evidently_report"] = save_evidently_report(
            reference, current, drift_settings["monitored_features"],
            report_dir / "drift_report.html")

    _write_report(report, report_dir)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    argparse.ArgumentParser(description="Run one monitoring pass.").parse_args()

    report = run_monitoring()
    print(f"Status: {report['status']}  (model version {report['model_version']})")
    if report["status"] == "ok":
        data = report["data"]
        print(f"Data drift: {data['features_drifted']} of {data['features_monitored']} "
              f"features drifted (share {data['drifted_share']:.2f})")
        print(f"Score PSI: {data['score_psi']:.4f}")
        performance = report["performance"]
        if performance.get("pr_auc") is not None:
            print(f"Live PR-AUC: {performance['pr_auc']:.4f} on "
                  f"{performance['labelled_predictions']} labelled predictions "
                  f"(expected {performance['expected_pr_auc']:.4f})")
        print(f"p95 latency: {report['operations']['latency_ms_p95']} ms")
    print(f"Retraining triggered: {report['retraining']['triggered']}")
    for reason in report["retraining"]["reasons"]:
        print(f"  because -> {reason}")


if __name__ == "__main__":
    main()
