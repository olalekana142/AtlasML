"""Project configuration: one place that knows where things live and how they are set.

Settings come from two sources, and the split is deliberate:

* **YAML files in `configs/`** hold decisions about the *project*: how the data
  is split, which models are tried, what the quality gates are. They are
  version-controlled, so a change to a threshold shows up in a diff.

* **Environment variables** hold facts about the *machine it runs on*: where
  MLflow is, which database to log predictions to. That is what lets the same
  code run on a laptop (SQLite files) and in Docker Compose (PostgreSQL and an
  MLflow server) without edits.

Environment variables
---------------------
    ATLASML_HOME          Project root. Defaults to the repository this package lives in.
    MLFLOW_TRACKING_URI   MLflow location. Defaults to a local SQLite file.
    DATABASE_URL          Prediction log database. Defaults to a local SQLite file.
"""

from __future__ import annotations

import copy
import os
from functools import cache
from pathlib import Path

import yaml

CONFIG_NAMES = ("data", "model", "training", "monitoring")


def project_root() -> Path:
    """Return the project root folder.

    Order of preference: the ATLASML_HOME variable, then the repository this
    file sits in (the normal case for an editable install), then the current
    working directory.
    """
    override = os.environ.get("ATLASML_HOME")
    if override:
        return Path(override).resolve()

    repository = Path(__file__).resolve().parents[2]
    if (repository / "configs").is_dir():
        return repository

    return Path.cwd()


def resolve_path(relative: str | Path) -> Path:
    """Turn a path from a config file into an absolute path under the project root."""
    path = Path(relative)
    return path if path.is_absolute() else project_root() / path


@cache
def _read_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_config(name: str) -> dict:
    """Load one config file, for example `load_config("training")`."""
    if name not in CONFIG_NAMES:
        raise ValueError(f"Unknown config '{name}'. Expected one of {CONFIG_NAMES}.")
    # A copy, so a caller that adjusts settings cannot change them for everyone else.
    return copy.deepcopy(_read_yaml(str(project_root() / "configs" / f"{name}.yaml")))


def load_configs() -> dict[str, dict]:
    """Load every config file into one dictionary keyed by name."""
    return {name: load_config(name) for name in CONFIG_NAMES}


def _sqlite_uri_under_root(uri: str) -> str:
    """Anchor a relative SQLite URI at the project root.

    `sqlite:///mlflow.db` means "relative to the current directory", which
    would create a different database depending on where a command is run
    from. Anchoring it keeps every tool pointed at the same file.
    """
    prefix = "sqlite:///"
    if not uri.startswith(prefix):
        return uri
    location = uri[len(prefix):]
    if Path(location).is_absolute() or location.startswith("/"):
        return uri
    absolute = project_root() / location
    absolute.parent.mkdir(parents=True, exist_ok=True)
    return prefix + absolute.as_posix()


def tracking_uri() -> str:
    """Where MLflow stores runs and the model registry."""
    configured = os.environ.get("MLFLOW_TRACKING_URI")
    if configured:
        return configured
    return _sqlite_uri_under_root(load_config("training")["tracking"]["default_tracking_uri"])


def database_url() -> str:
    """Where predictions and feedback labels are logged."""
    configured = os.environ.get("DATABASE_URL")
    if configured:
        return configured
    default = load_config("monitoring")["prediction_log"]["default_database_url"]
    return _sqlite_uri_under_root(default)
