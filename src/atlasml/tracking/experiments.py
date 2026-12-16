"""Experiment tracking with MLflow: every training run leaves a complete record.

What "reproducible" means here
------------------------------
For any model in the registry it must be possible to answer, from MLflow alone:

* **Which data?** The SHA-256 hash of the training table and the exact time
  boundaries of the train, validation and test periods.
* **Which settings?** Every hyperparameter, the feature settings, and the cost
  assumptions behind the threshold.
* **How good?** Validation metrics for every candidate, and test metrics for
  the one that was selected.
* **What was decided, and why?** The quality-gate and promotion verdicts,
  including the reasons for a rejection.

Where it is stored
------------------
By default MLflow writes to a SQLite file and a local folder, so nothing needs
to be running. Setting `MLFLOW_TRACKING_URI` to an MLflow server (as Docker
Compose does) switches storage without touching this code.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import mlflow

from atlasml.config import load_config, resolve_path, tracking_uri


def _tolerate_unprintable_output() -> None:
    """Stop a character the console cannot show from crashing a training run.

    When it talks to a tracking server, MLflow prints a line containing an
    emoji at the end of each run. On Windows, with output redirected to a file,
    the default encoding cannot represent it and the run dies with a
    UnicodeEncodeError after all the work is done. Replacing unprintable
    characters with "?" is the right trade.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def configure_tracking(uri: str | None = None, tracking_config: dict | None = None) -> str:
    """Point MLflow at the right store and select the project's experiment.

    Returns the tracking URI in use.
    """
    _tolerate_unprintable_output()
    tracking_config = tracking_config or load_config("training")["tracking"]
    uri = uri or tracking_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)

    name = tracking_config["experiment_name"]
    if mlflow.get_experiment_by_name(name) is None:
        if uri.startswith("http"):
            # A tracking server decides where artifacts go.
            mlflow.create_experiment(name)
        else:
            # A local store: keep artifacts in a known folder next to the
            # database, instead of wherever the command happened to be run from.
            artifact_dir = _local_artifact_dir(uri, tracking_config["default_artifact_dir"])
            artifact_dir.mkdir(parents=True, exist_ok=True)
            mlflow.create_experiment(name, artifact_location=artifact_dir.as_uri())

    mlflow.set_experiment(name)
    return uri


def _local_artifact_dir(uri: str, folder_name: str) -> Path:
    """Choose the artifact folder for a local (non-server) tracking store."""
    prefix = "sqlite:///"
    if uri.startswith(prefix):
        return Path(uri[len(prefix):]).resolve().parent / folder_name
    return resolve_path(folder_name)


def flatten(values: dict, prefix: str = "") -> dict:
    """Turn nested dictionaries into flat `a.b.c` keys, as MLflow params need."""
    flat = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat


def log_metrics(metrics: dict, prefix: str) -> None:
    """Log the numeric entries of a scorecard, for example `test.pr_auc`.

    Values that are not finite numbers are skipped: MLflow would reject them,
    and the full scorecard is saved as a JSON artifact anyway.
    """
    numeric = {
        f"{prefix}.{name}": float(value)
        for name, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
    }
    if numeric:
        mlflow.log_metrics(numeric)


def log_json(payload, artifact_file: str) -> None:
    """Save a JSON document as a run artifact, for example `reports/gates.json`."""
    mlflow.log_text(json.dumps(payload, indent=2, default=str), artifact_file)


def log_table(frame, artifact_file: str) -> None:
    """Save a DataFrame as a Parquet artifact."""
    with tempfile.TemporaryDirectory() as folder:
        local = Path(folder) / Path(artifact_file).name
        frame.to_parquet(local, index=False)
        parent = str(Path(artifact_file).parent.as_posix())
        mlflow.log_artifact(str(local), artifact_path=None if parent == "." else parent)
