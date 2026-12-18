"""The thread cap must lower n_jobs when set, never raise it, and never fire on the host."""

import pytest

from atlasml.models.candidates import _apply_thread_limit, thread_limit


def test_no_env_means_no_cap(monkeypatch):
    monkeypatch.delenv("ATLASML_MAX_THREADS", raising=False)
    assert thread_limit() is None
    params = {"n_jobs": 8, "num_leaves": 127}
    # Params are returned unchanged, so the host reproduces published results.
    assert _apply_thread_limit(params) == params


@pytest.mark.parametrize("raw", ["0", "-3", "not-a-number", ""])
def test_invalid_or_nonpositive_values_mean_no_cap(monkeypatch, raw):
    monkeypatch.setenv("ATLASML_MAX_THREADS", raw)
    assert thread_limit() is None
    assert _apply_thread_limit({"n_jobs": 8})["n_jobs"] == 8


def test_cap_lowers_a_configured_thread_count(monkeypatch):
    monkeypatch.setenv("ATLASML_MAX_THREADS", "2")
    assert thread_limit() == 2
    assert _apply_thread_limit({"n_jobs": 8})["n_jobs"] == 2


def test_cap_never_raises_a_smaller_thread_count(monkeypatch):
    monkeypatch.setenv("ATLASML_MAX_THREADS", "4")
    assert _apply_thread_limit({"n_jobs": 1})["n_jobs"] == 1


def test_cap_replaces_all_cores_and_leaves_other_params_alone(monkeypatch):
    monkeypatch.setenv("ATLASML_MAX_THREADS", "2")
    # -1 and "unset" both mean all cores; the cap replaces them.
    assert _apply_thread_limit({"n_jobs": -1})["n_jobs"] == 2
    result = _apply_thread_limit({"num_leaves": 127})
    assert result["n_jobs"] == 2
    assert result["num_leaves"] == 127


def test_the_original_params_are_not_mutated(monkeypatch):
    monkeypatch.setenv("ATLASML_MAX_THREADS", "2")
    original = {"n_jobs": 8}
    _apply_thread_limit(original)
    assert original["n_jobs"] == 8  # a copy was modified, not the caller's dict
