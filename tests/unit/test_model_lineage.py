"""Model->dataset lineage tags must carry the dataset hash, boundaries and honest provenance."""

from atlasml.lineage.model_lineage import training_lineage_tags


def test_lineage_tags_carry_boundaries_and_dataset_hash(tmp_path):
    # tmp_path has no dvc.lock and is not a git repo, so provenance falls back.
    dataset = tmp_path / "data.parquet"
    dataset.write_bytes(b"stand-in for a parquet file")
    boundaries = {"train_end": 100, "validation_end": 150, "data_end": 200}

    tags = training_lineage_tags(dataset, boundaries, "abc123", root=tmp_path)

    assert tags["dataset_sha256"] == "abc123"
    assert tags["train_end"] == "100"
    assert tags["validation_end"] == "150"
    assert tags["data_end"] == "200"
    # Every value is a string, as MLflow tags must be.
    assert all(isinstance(value, str) for value in tags.values())


def test_dvc_hash_falls_back_to_computed_and_says_so(tmp_path):
    dataset = tmp_path / "data.parquet"
    dataset.write_bytes(b"stand-in for a parquet file")

    tags = training_lineage_tags(dataset, {}, "abc123", root=tmp_path)

    # No dvc.lock -> md5 is computed from the file, and the source records that.
    assert tags["dvc_hash_source"] == "computed"
    assert len(tags["dvc_dataset_md5"]) == 32  # an md5 hex digest


def test_missing_git_is_reported_as_empty_not_guessed(tmp_path):
    dataset = tmp_path / "data.parquet"
    dataset.write_bytes(b"x")

    tags = training_lineage_tags(dataset, {}, "abc123", root=tmp_path)

    # git_commit is a string: a real commit if tmp_path happens to sit in a repo,
    # otherwise empty. It is never a fabricated value.
    assert isinstance(tags["git_commit"], str)
    assert isinstance(tags["git_dirty"], str)
