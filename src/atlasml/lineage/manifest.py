"""Record the lineage of a generated dataset: which raw inputs and which code
produced which Parquet artifact, as one auditable JSON file.

Where this sits
---------------
    data/raw/*.csv.dvc ─┐
    dvc.lock (ingest)   ├─► build_manifest() ─► artifacts/dataset_manifest.json
    fraud_train.parquet ┤
    validation.json ────┘

Why this exists
---------------
A model is only as trustworthy as the record of what it was trained on. DVC
already hashes the data; this manifest brings every strand of that provenance
into one place a person (or a CI job, or a future model card) can read:

    * the exact dataset artifact (DVC/md5 and SHA-256 hashes, row and column
      counts, class balance, and a schema fingerprint),
    * the exact raw inputs it was built from (their DVC hashes and sizes),
    * the exact code and configuration (git commit, dirty flag, pipeline
      version), and
    * the validation verdict that cleared it.

Two deliberate design choices
-----------------------------
* **Identity is deterministic; generation is not.** The ``dataset`` block
  (hashes, counts, schema fingerprint) depends only on the file's bytes, so the
  same Parquet always yields the same identity. The ``generated`` block records
  a timestamp and git commit, which by design change from run to run. The two
  are kept apart so a reader can compare dataset identity without the noise of
  when it was built. This is a lineage record, not a byte-reproducible report
  (unlike ``data_audit.json``, which carries no timestamp on purpose).

* **Hashes are read from the authoritative source, not re-invented.** The DVC
  output hash comes from ``dvc.lock``; the raw-input hashes come from their
  ``.dvc`` pointer files. If DVC has not been run, those fall back to being
  computed directly, and the manifest says which path it took, so a missing DVC
  setup is visible rather than silently papered over.

What this manifest does NOT do
------------------------------
It describes a *dataset*. It does not touch the MLflow model registry and it
never repoints historical model lineage. Linking a specific model version to
the dataset artifact it was trained on is a separate record (see the model
lineage reference), precisely because the already-registered champion models
were trained against an earlier Parquet artifact that must not be rewritten.

Usage
-----
    python -m atlasml.lineage.manifest
    python -m atlasml.lineage.manifest --input data/processed/fraud_train.parquet \
        --output artifacts/dataset_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import yaml

from atlasml.config import project_root

# Bump when the *meaning* of a generated dataset changes (new ingestion logic,
# a changed join, a different column set) so manifests from different pipeline
# generations are not mistaken for one another.
MANIFEST_VERSION = "1.0"
PIPELINE_VERSION = "1.0"

TARGET_COLUMN = "isFraud"

# The pipeline paths this manifest knows how to trace, relative to the root.
PARQUET_PATH = "data/processed/fraud_train.parquet"
RAW_POINTERS = (
    "data/raw/train_transaction.csv.dvc",
    "data/raw/train_identity.csv.dvc",
)
DVC_LOCK = "dvc.lock"
INGEST_STAGE = "ingest"
VALIDATION_REPORT = "data/processed/fraud_train.validation.json"


def _hash_file(path: Path, algorithm: str) -> str:
    """Stream a file through a hash so large Parquet files do not load into memory."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance(root: Path) -> dict:
    """Record the git commit the manifest was generated at, and whether the tree is dirty.

    A dirty tree means the committed code may not match what actually ran, so
    the flag is part of the lineage, not a detail to hide.
    """
    def run(args: list[str]) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args], check=False, cwd=root,
                capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run(["rev-parse", "HEAD"])
    if commit is None:
        return {"available": False}
    status = run(["status", "--porcelain"])
    return {
        "available": True,
        "commit": commit,
        "branch": run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(status),  # uncommitted changes present when non-empty
    }


def dvc_output_hash(root: Path, input_path: Path) -> dict:
    """Read the ingest stage's recorded DVC hash for this dataset from dvc.lock.

    Looks the dataset up by its path relative to the project root. Falls back to
    computing md5 of the actual input if dvc.lock or the entry is absent, and
    reports which source was used, so an un-versioned run is visible rather than
    silently reported as authoritative.
    """
    try:
        rel = input_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = None  # input lives outside the project root

    lock = root / DVC_LOCK
    if rel is not None and lock.exists():
        data = yaml.safe_load(lock.read_text(encoding="utf-8")) or {}
        outs = data.get("stages", {}).get(INGEST_STAGE, {}).get("outs", [])
        for out in outs:
            if out.get("path") == rel and out.get("md5"):
                return {"source": "dvc.lock", "algorithm": "md5", "value": out["md5"]}

    if input_path.exists():
        return {"source": "computed", "algorithm": "md5",
                "value": _hash_file(input_path, "md5")}
    return {"source": "unavailable", "algorithm": "md5", "value": None}


def raw_input_hashes(root: Path) -> list[dict]:
    """Read each raw input's DVC hash and size from its .dvc pointer file."""
    inputs = []
    for pointer in RAW_POINTERS:
        pointer_path = root / pointer
        record: dict = {"pointer": pointer}
        if pointer_path.exists():
            meta = yaml.safe_load(pointer_path.read_text(encoding="utf-8")) or {}
            out = (meta.get("outs") or [{}])[0]
            record.update({
                "path": out.get("path"),
                "algorithm": "md5",
                "md5": out.get("md5"),
                "size_bytes": out.get("size"),
            })
        else:
            record.update({"path": None, "md5": None, "size_bytes": None,
                           "note": "DVC pointer not found"})
        inputs.append(record)
    return inputs


def dataset_identity(input_path: Path) -> dict:
    """Describe the dataset by its content alone: hashes, shape, balance, schema.

    Everything here is a pure function of the file's bytes, so two runs over the
    same Parquet produce the same block.
    """
    con = duckdb.connect(database=":memory:")
    try:
        parquet = str(input_path.resolve()).replace("\\", "/").replace("'", "''")
        con.execute(f"CREATE VIEW data AS SELECT * FROM read_parquet('{parquet}')")

        schema = [(r[0], r[1]) for r in con.execute("DESCRIBE SELECT * FROM data").fetchall()]
        row_count = con.execute("SELECT COUNT(*) FROM data").fetchone()[0]

        # Schema fingerprint: a stable hash of the sorted name:dtype pairs, so a
        # changed, added or dropped column changes the fingerprint.
        schema_text = "\n".join(f"{name}:{dtype}" for name, dtype in sorted(schema))
        schema_fingerprint = hashlib.sha256(schema_text.encode("utf-8")).hexdigest()

        distribution = []
        if TARGET_COLUMN in [n for n, _ in schema]:
            rows = con.execute(
                f'SELECT "{TARGET_COLUMN}", COUNT(*) FROM data '
                f'GROUP BY 1 ORDER BY 1'
            ).fetchall()
            total = sum(n for _, n in rows) or 1
            distribution = [
                {"label": int(label) if label is not None else None,
                 "count": n, "share": round(n / total, 6)}
                for label, n in rows
            ]
    finally:
        con.close()

    return {
        "file": input_path.name,
        "sha256": _hash_file(input_path, "sha256"),
        "size_bytes": input_path.stat().st_size,
        "row_count": row_count,
        "column_count": len(schema),
        "schema_fingerprint_sha256": schema_fingerprint,
        "target_column": TARGET_COLUMN,
        "target_distribution": distribution,
    }


def validation_reference(root: Path) -> dict:
    """Summarise the validation verdict that cleared this dataset, by reference.

    The full report stays in its own file; the manifest records just enough to
    show the dataset passed, and points to where the detail lives.
    """
    report_path = root / VALIDATION_REPORT
    if not report_path.exists():
        return {"report": VALIDATION_REPORT, "available": False}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "report": VALIDATION_REPORT,
        "available": True,
        "status": report.get("status"),
        "total_rows": report.get("total_rows"),
        "fraud_rate": report.get("fraud_rate"),
        "failed_batches": report.get("failed_batches"),
    }


def build_manifest(input_path: Path, root: Path | None = None) -> dict:
    """Assemble the full lineage manifest for a generated dataset.

    Args:
        input_path: The Parquet dataset to describe.
        root: Project root (defaults to the configured project root).

    Returns:
        The manifest dictionary.
    """
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    root = root or project_root()

    return {
        "manifest_version": MANIFEST_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "generated": {
            "at_utc": datetime.now(timezone.utc).isoformat(),
            "git": git_provenance(root),
        },
        "dataset": dataset_identity(input_path),
        "dvc_output_hash": dvc_output_hash(root, input_path),
        "raw_inputs": raw_input_hashes(root),
        "validation": validation_reference(root),
    }


def write_manifest(input_path: Path, output_path: Path, root: Path | None = None) -> dict:
    """Build the manifest and write it as formatted JSON. Shared by the CLI and the flow."""
    manifest = build_manifest(input_path, root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    """Command-line entry point. Returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path,
                        default=Path(PARQUET_PATH))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/dataset_manifest.json"))
    args = parser.parse_args()

    root = project_root()
    input_path = args.input if args.input.is_absolute() else root / args.input
    output_path = args.output if args.output.is_absolute() else root / args.output

    manifest = write_manifest(input_path, output_path, root)

    ds, git = manifest["dataset"], manifest["generated"]["git"]
    print(f"Dataset:  {ds['file']}  {ds['row_count']:,} rows x {ds['column_count']} cols")
    print(f"DVC hash: {manifest['dvc_output_hash']['value']} "
          f"({manifest['dvc_output_hash']['source']})")
    print(f"Schema:   {ds['schema_fingerprint_sha256'][:16]}...")
    if git["available"]:
        dirty = " (dirty tree)" if git["dirty"] else ""
        print(f"Git:      {git['commit'][:12]}{dirty}")
    else:
        print("Git:      not available")
    print(f"Manifest saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
