"""The dataset lineage manifest must describe a dataset's identity and provenance faithfully.

Identity (hashes, shape, schema fingerprint) is a pure function of the file's
bytes; provenance (DVC hash, raw inputs, validation) is read from the project,
with honest fallbacks when DVC has not been run.
"""

import pandas as pd

from atlasml.lineage.manifest import build_manifest, dataset_identity


def _write_parquet(path, rows=10, fraud=3, extra_column=False):
    data = {
        "TransactionID": range(rows),
        "isFraud": [1] * fraud + [0] * (rows - fraud),
        "TransactionDT": range(rows),
        "TransactionAmt": [10.0] * rows,
    }
    if extra_column:
        data["extra"] = [1] * rows
    pd.DataFrame(data).to_parquet(path)


def test_dataset_identity_reports_shape_and_class_balance(tmp_path):
    path = tmp_path / "d.parquet"
    _write_parquet(path, rows=10, fraud=3)

    identity = dataset_identity(path)

    assert identity["row_count"] == 10
    assert identity["column_count"] == 4
    balance = {d["label"]: d["count"] for d in identity["target_distribution"]}
    assert balance == {0: 7, 1: 3}
    assert identity["target_distribution"][1]["share"] == 0.3


def test_schema_fingerprint_is_stable_for_same_schema(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    _write_parquet(a, rows=10)
    _write_parquet(b, rows=50)  # same columns, different rows

    assert (dataset_identity(a)["schema_fingerprint_sha256"]
            == dataset_identity(b)["schema_fingerprint_sha256"])


def test_schema_fingerprint_changes_when_columns_change(tmp_path):
    a, c = tmp_path / "a.parquet", tmp_path / "c.parquet"
    _write_parquet(a)
    _write_parquet(c, extra_column=True)

    assert (dataset_identity(a)["schema_fingerprint_sha256"]
            != dataset_identity(c)["schema_fingerprint_sha256"])


def test_manifest_is_honest_when_dvc_and_validation_are_absent(tmp_path):
    # tmp_path is a bare directory: no dvc.lock, no .dvc pointers, no validation report.
    path = tmp_path / "d.parquet"
    _write_parquet(path)

    manifest = build_manifest(path, root=tmp_path)

    # DVC hash falls back to a computed md5, and says so.
    assert manifest["dvc_output_hash"]["source"] == "computed"
    assert manifest["dvc_output_hash"]["value"]
    # Missing provenance is reported, not faked.
    assert manifest["validation"]["available"] is False
    assert all(raw["md5"] is None for raw in manifest["raw_inputs"])
    # Identity is still fully populated.
    assert manifest["dataset"]["row_count"] == 10
    assert manifest["manifest_version"]
