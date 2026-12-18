"""Backfill lineage tags onto model versions registered before DVC existed.

The training pipeline now tags every new version with its data and code
lineage (see atlasml.lineage.model_lineage). Versions registered earlier are
missing the split boundaries as tags and a note about their data. This script
fills those gaps from each version's own saved decision policy.

It is deliberately conservative:

    * **Additive and idempotent.** It only sets tags that are absent, so it can
      be run repeatedly and never overwrites a value.
    * **Honest about the data.** The exact Parquet these models were trained on
      predates DVC and was overwritten when the pipeline was re-run, so it
      cannot be recovered or byte-compared. The note says so, and the dataset
      SHA-256 is left exactly as the model recorded it -- never repointed at a
      newer artifact.
    * **Read-only for anything that matters.** It never moves an alias, never
      changes a model, and touches only tags.

Usage
-----
    python scripts/backfill_model_lineage.py            # dry run: show what would change
    python scripts/backfill_model_lineage.py --apply    # write the tags
"""

from __future__ import annotations

import argparse
import json

from atlasml.registry.model_registry import ModelRegistry

PRE_DVC_NOTE = (
    "Trained before DVC data versioning was set up. The exact training Parquet "
    "(see dataset_sha256) predates the versioned pipeline and was overwritten "
    "when it was re-run, so it cannot be recovered or byte-compared. The split "
    "boundaries and dataset hash here come from the model's own saved decision "
    "policy and are not rewritten."
)


def backfill(dry_run: bool = True) -> dict:
    """Add missing lineage tags to every model version from its decision policy."""
    registry = ModelRegistry()
    status = registry.status()

    changes = []
    for version in status["versions"]:
        number, tags = version["version"], version["tags"]
        policy = registry.load_policy(version["run_id"])
        boundaries = policy.get("boundaries", {})

        candidate = {
            "train_end": str(boundaries.get("train_end", "")),
            "validation_end": str(boundaries.get("validation_end", "")),
            "data_end": str(boundaries.get("data_end", "")),
            "dataset_sha256": str(policy.get("dataset_sha256",
                                             tags.get("dataset_sha256", ""))),
            "lineage_note": PRE_DVC_NOTE,
        }
        # Only set what is both missing and known.
        missing = {k: v for k, v in candidate.items() if k not in tags and v}
        if not missing:
            continue

        changes.append({"version": number, "set": sorted(missing)})
        if not dry_run:
            for key, value in missing.items():
                registry.client.set_model_version_tag(registry.model_name, number, key, value)

    return {"model_name": status["model_name"], "dry_run": dry_run, "changes": changes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true",
                        help="Write the tags (the default is a dry run that only reports).")
    args = parser.parse_args()
    print(json.dumps(backfill(dry_run=not args.apply), indent=2))


if __name__ == "__main__":
    main()
