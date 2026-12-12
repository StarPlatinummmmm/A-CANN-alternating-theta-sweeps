"""Verify that simulation and analysis provenance both control cache reuse."""

import json
from pathlib import Path

import pytest

from sweeps import BASE, artifact_hashes, run_identity, verify_cache


def test_cached_run_requires_matching_fingerprints_and_artifacts(tmp_path):
    identity = run_identity("straight", BASE, 12)
    for name in ("cycles.csv", "traces.npz"):
        (tmp_path / name).touch()
    (tmp_path / "summary.json").write_text(json.dumps(dict(identity, artifact_sha256=artifact_hashes(tmp_path))))
    verify_cache(tmp_path, identity)
    for key in ("simulation_sha256", "cycle_analysis_sha256", "software", "seed"):
        with pytest.raises(ValueError, match="provenance"):
            verify_cache(tmp_path, dict(identity, **{key: "different"}))
    (tmp_path / "traces.npz").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="artifact hashes"):
        verify_cache(tmp_path, identity)
    (tmp_path / "traces.npz").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        verify_cache(tmp_path, identity)
