"""Operational metrics for the API, in the format Prometheus scrapes.

What is measured and why
------------------------
* **Request count and latency**, by endpoint and status code: is the service
  up, fast, and returning errors?
* **Rejected requests**: how often the data contract turns a request away. A
  sudden rise usually means an upstream system changed its payload.
* **Score distribution and decisions**: a cheap, label-free view of model
  behaviour. If the share of flagged transactions doubles overnight, something
  changed, whether or not accuracy has.
* **Serving model version**: so a dashboard can line up a behaviour change with
  a promotion or a rollback.
* **Drift gauges**: the latest drift results, copied from the monitoring job's
  report so they appear on the same dashboard.

Each API instance owns its own registry, so tests can create as many apps as
they like without metric-name collisions.
"""

from __future__ import annotations

import json
from pathlib import Path

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
SCORE_BUCKETS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)


class ServiceMetrics:
    """All Prometheus metrics the API exposes."""

    content_type = CONTENT_TYPE_LATEST

    def __init__(self, drift_report_path: Path | None = None):
        self.registry = CollectorRegistry()
        self.drift_report_path = drift_report_path

        self.requests = Counter(
            "atlasml_http_requests_total", "HTTP requests handled.",
            ["endpoint", "status"], registry=self.registry)
        self.request_latency = Histogram(
            "atlasml_http_request_duration_seconds", "Time to handle an HTTP request.",
            ["endpoint"], buckets=LATENCY_BUCKETS, registry=self.registry)
        self.rejected = Counter(
            "atlasml_rejected_requests_total",
            "Requests rejected by the data contract.", registry=self.registry)
        self.predictions = Counter(
            "atlasml_predictions_total", "Transactions scored.",
            ["decision", "model_version"], registry=self.registry)
        self.scores = Histogram(
            "atlasml_prediction_score", "Distribution of fraud probabilities.",
            buckets=SCORE_BUCKETS, registry=self.registry)
        self.inference_latency = Histogram(
            "atlasml_inference_duration_seconds", "Model inference time per transaction.",
            buckets=LATENCY_BUCKETS, registry=self.registry)
        self.log_failures = Counter(
            "atlasml_prediction_log_failures_total",
            "Predictions that could not be written to the prediction log.",
            registry=self.registry)
        self.model_version = Gauge(
            "atlasml_model_info", "The model version being served (value is always 1).",
            ["version", "candidate"], registry=self.registry)
        self.model_loaded = Gauge(
            "atlasml_model_loaded", "1 if a model is loaded and serving, else 0.",
            registry=self.registry)

        self.drift_share = Gauge(
            "atlasml_drifted_feature_share",
            "Share of monitored features that drifted in the latest monitoring run.",
            registry=self.registry)
        self.score_psi = Gauge(
            "atlasml_score_psi",
            "PSI of the score distribution in the latest monitoring run.",
            registry=self.registry)
        self.retraining_triggered = Gauge(
            "atlasml_retraining_triggered",
            "1 if the latest monitoring run asked for retraining, else 0.",
            registry=self.registry)

    def set_model(self, version: str | None, candidate: str = "unknown") -> None:
        """Record which model version is serving."""
        self.model_version.clear()
        self.model_loaded.set(1 if version else 0)
        if version:
            self.model_version.labels(version=version, candidate=candidate).set(1)

    def observe_predictions(self, results: list[dict], model_version: str,
                            seconds_per_row: float) -> None:
        for result in results:
            decision = "review" if result["flagged"] else "approve"
            self.predictions.labels(decision=decision, model_version=model_version).inc()
            self.scores.observe(result["fraud_probability"])
            self.inference_latency.observe(seconds_per_row)

    def _refresh_drift_gauges(self) -> None:
        """Copy the latest monitoring results into gauges, if a report exists."""
        if self.drift_report_path is None or not self.drift_report_path.is_file():
            return
        try:
            report = json.loads(self.drift_report_path.read_text(encoding="utf-8"))
            self.drift_share.set(report["data"]["drifted_share"])
            self.score_psi.set(report["data"]["score_psi"])
            self.retraining_triggered.set(1 if report["retraining"]["triggered"] else 0)
        except (OSError, ValueError, KeyError):
            # A half-written or older-format report is not worth failing a scrape over.
            return

    def render(self) -> bytes:
        """The current metrics in Prometheus text format."""
        self._refresh_drift_gauges()
        return generate_latest(self.registry)
