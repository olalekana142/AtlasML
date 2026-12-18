"""Link a registered model version to the exact data and code it was trained on.

Registration already records a model's dataset SHA-256, its candidate and its
test scores. This adds the rest of the provenance needed to audit the chain
from data to model:

    * the DVC hash of the training dataset, which ties the model to its
      ``dataset_manifest.json`` and, through it, to the raw inputs;
    * the git commit the model was trained at (and whether the tree was dirty);
    * the temporal split boundaries, as first-class tags rather than only
      inside the saved decision policy.

Two call sites use this:

    * ``training_lineage_tags()`` is merged into the tags of every newly
      promoted version by the training pipeline.
    * ``scripts/backfill_model_lineage.py`` adds a one-time, additive note to
      versions registered before DVC existed, whose exact training Parquet
      predates versioning and cannot be recovered.

Neither moves an alias nor changes a model. Lineage is metadata: it describes
what happened, and never alters it. In particular, the historical dataset hash
of a pre-DVC model is never rewritten to point at a newer artifact.
"""

from __future__ import annotations

from pathlib import Path

from atlasml.config import project_root
from atlasml.lineage.manifest import dvc_output_hash, git_provenance


def training_lineage_tags(
    dataset_path: Path,
    boundaries: dict,
    dataset_sha256: str,
    root: Path | None = None,
) -> dict[str, str]:
    """Build the data-and-code lineage tags for a model trained on ``dataset_path``.

    Values are strings, because MLflow tags are. Missing provenance is reported
    honestly: no git becomes an empty commit, and a dataset that DVC has not
    recorded is marked by its hash ``source`` rather than passed off as tracked.

    Args:
        dataset_path: The training table the model was fitted on.
        boundaries: The temporal split boundaries (``train_end`` /
            ``validation_end`` / ``data_end``), as ``SplitBoundaries.to_dict()``.
        dataset_sha256: The SHA-256 the training run recorded for the table.
        root: Project root (defaults to the configured project root).
    """
    root = root or project_root()
    git = git_provenance(root)
    dvc = dvc_output_hash(root, dataset_path)
    return {
        "dataset_sha256": str(dataset_sha256),
        "dvc_dataset_md5": str(dvc["value"] or ""),
        "dvc_hash_source": str(dvc["source"]),
        "git_commit": str(git["commit"]) if git.get("available") else "",
        "git_dirty": str(git["dirty"]).lower() if git.get("available") else "",
        "train_end": str(boundaries.get("train_end", "")),
        "validation_end": str(boundaries.get("validation_end", "")),
        "data_end": str(boundaries.get("data_end", "")),
    }
