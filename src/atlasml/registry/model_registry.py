"""The model registry: which model is live, which came before, and how to go back.

How versions are tracked
------------------------
Every promoted model becomes a numbered version of one registered model in
MLflow. Two aliases point at versions:

* `champion`: the version the API serves.
* `previous`: the version that was champion immediately before.

Promotion and rollback only move these aliases. No model file is copied or
deleted, so both operations are instant and reversible, and the API picks up
the change on its next refresh without a restart.

What travels with a version
---------------------------
* the model itself (features + estimator + calibration, see `FraudModel`);
* a **decision policy**: the threshold, the cost assumptions behind it, the
  time boundaries of its training data and its test scorecard;
* a **reference sample** of validation-period rows with the model's scores,
  which drift monitoring later compares live traffic against.

Command line
------------
    python -m atlasml.registry.model_registry status
    python -m atlasml.registry.model_registry rollback
    python -m atlasml.registry.model_registry promote --version 3
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from atlasml.config import load_config
from atlasml.tracking.experiments import configure_tracking

CHAMPION = "champion"
PREVIOUS = "previous"

POLICY_ARTIFACT = "policy/decision_policy.json"
REFERENCE_ARTIFACT = "reference/reference.parquet"


@dataclass
class LoadedModel:
    """A model version together with everything needed to use it."""

    version: str
    run_id: str
    model: object            # a FraudModel
    policy: dict

    @property
    def threshold(self) -> float:
        return float(self.policy["threshold"])


class ModelRegistry:
    """A thin, purpose-built layer over the MLflow model registry."""

    def __init__(self, model_name: str | None = None, uri: str | None = None):
        self.uri = configure_tracking(uri)
        self.model_name = model_name or load_config("training")["tracking"]["registered_model_name"]
        self.client = MlflowClient(tracking_uri=self.uri, registry_uri=self.uri)

    def _select_store(self) -> None:
        """Point MLflow's module-level functions at this registry's store.

        `mlflow.register_model` and `mlflow.sklearn.load_model` read a global
        setting. Setting it before each use means two registries in one
        process (as in the tests) can never read or write each other's store.
        """
        mlflow.set_tracking_uri(self.uri)
        mlflow.set_registry_uri(self.uri)

    # ------------------------------------------------------------ lookups

    def _version_for_alias(self, alias: str):
        """Return the model version an alias points at, or None if it is unset."""
        try:
            return self.client.get_model_version_by_alias(self.model_name, alias)
        except MlflowException:
            # Raised both when the model does not exist yet and when the alias is unset.
            return None

    def champion_version(self) -> str | None:
        """The version number currently serving, or None if nothing has been promoted."""
        found = self._version_for_alias(CHAMPION)
        return str(found.version) if found else None

    def previous_version(self) -> str | None:
        found = self._version_for_alias(PREVIOUS)
        return str(found.version) if found else None

    def load_policy(self, run_id: str) -> dict:
        """Read the decision policy that was saved with a training run."""
        local = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=POLICY_ARTIFACT, tracking_uri=self.uri
        )
        return json.loads(Path(local).read_text(encoding="utf-8"))

    def load_reference(self, run_id: str) -> pd.DataFrame:
        """Read the reference sample that was saved with a training run."""
        local = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=REFERENCE_ARTIFACT, tracking_uri=self.uri
        )
        return pd.read_parquet(local)

    def load(self, version: str) -> LoadedModel:
        """Load a specific model version with its decision policy."""
        self._select_store()
        details = self.client.get_model_version(self.model_name, str(version))
        model = mlflow.sklearn.load_model(f"models:/{self.model_name}/{version}")
        return LoadedModel(
            version=str(version),
            run_id=details.run_id,
            model=model,
            policy=self.load_policy(details.run_id),
        )

    def load_champion(self) -> LoadedModel | None:
        """Load the serving model, or return None if nothing has been promoted yet."""
        version = self.champion_version()
        return self.load(version) if version else None

    # ------------------------------------------------------------ changes

    def register(self, model_uri: str, tags: dict | None = None) -> str:
        """Add a model as a new version. It is not served until it is promoted."""
        self._select_store()
        version = mlflow.register_model(
            model_uri, self.model_name, tags={k: str(v) for k, v in (tags or {}).items()}
        )
        return str(version.version)

    def promote(self, version: str) -> dict:
        """Make a version the champion, remembering the one it replaces."""
        version = str(version)
        outgoing = self.champion_version()
        if outgoing == version:
            return {"champion": version, "previous": self.previous_version(), "changed": False}

        if outgoing is not None:
            self.client.set_registered_model_alias(self.model_name, PREVIOUS, outgoing)
        self.client.set_registered_model_alias(self.model_name, CHAMPION, version)
        return {"champion": version, "previous": outgoing, "changed": True}

    def rollback(self) -> dict:
        """Put the previous champion back in service.

        The two aliases are swapped, so a rollback can itself be undone by
        rolling back again.
        """
        current = self.champion_version()
        target = self.previous_version()
        if target is None:
            raise RuntimeError("Nothing to roll back to: no previous champion is recorded.")

        self.client.set_registered_model_alias(self.model_name, CHAMPION, target)
        if current is not None:
            self.client.set_registered_model_alias(self.model_name, PREVIOUS, current)
        return {"champion": target, "previous": current, "changed": True}

    def status(self) -> dict:
        """A summary of every version and which ones the aliases point at."""
        try:
            versions = self.client.search_model_versions(f"name = '{self.model_name}'")
        except MlflowException:
            versions = []
        return {
            "model_name": self.model_name,
            "champion": self.champion_version(),
            "previous": self.previous_version(),
            "versions": [
                {
                    "version": str(v.version),
                    "run_id": v.run_id,
                    "tags": dict(v.tags or {}),
                }
                for v in sorted(versions, key=lambda v: int(v.version))
            ],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or change the serving model.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="Show every version and the current champion.")
    commands.add_parser("rollback", help="Put the previous champion back in service.")
    promote = commands.add_parser("promote", help="Make a specific version the champion.")
    promote.add_argument("--version", required=True)
    args = parser.parse_args()

    registry = ModelRegistry()
    if args.command == "status":
        result = registry.status()
    elif args.command == "rollback":
        result = registry.rollback()
    else:
        result = registry.promote(args.version)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
