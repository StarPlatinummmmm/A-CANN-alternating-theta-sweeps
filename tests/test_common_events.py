"""Exercise the shared archived/recomputed cycle contract without running a model."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from analysis import cycle_readouts as readouts


@pytest.fixture
def run_folder(tmp_path):
    folder = tmp_path / "probe_seed7"
    folder.mkdir()
    t = np.arange(1051)
    xy = np.column_stack((t * 0.001, np.zeros(len(t))))
    np.savez(
        folder / "traces.npz",
        xy=xy,
        decoded=xy,
        phase=xy,
        gc_peak=np.ones(len(t)),
        hd_rates=np.ones((len(t), 1)),
        internal_hd=np.zeros(len(t)),
        heading=np.zeros(len(t)),
    )
    info = {
        "protocol": "probe",
        "seed": 7,
        "sample_clock": "pre-step-v1",
        "parameters": {
            "ratio": 1,
            "geometry": "square",
            "fixed_travel_distance": False,
        },
    }
    (folder / "summary.json").write_text(json.dumps(info))
    return folder


def test_missing_cycles_and_output_safety(run_folder, tmp_path):
    result = readouts.common_events(run_folder)
    assert [int(row["start_ms"]) for row in result.rows] == [600, 700, 800, 900]
    assert result.metrics["windows"] == 4
    assert result.metrics["valid"] == result.metrics["adjacent"] == 0
    assert result.metrics["coverage"] == 0
    assert (
        result.metrics["same_side_fraction"]
        is result.metrics["switch_fraction"]
        is None
    )
    assert all(row["valid"] == "0" for row in result.rows)
    out = tmp_path / "common-events.csv"
    readouts.write_events([result], out)
    before = out.read_bytes()
    with pytest.raises(ValueError, match="No population"):
        readouts.write_events([], out)
    assert out.read_bytes() == before
    source = run_folder / "summary.json"
    with pytest.raises(ValueError, match="different artifact"):
        readouts.write_events([result], source)


def test_archive_identity_and_fallback(run_folder, tmp_path, monkeypatch):
    reference = readouts.common_events(run_folder)
    info = json.loads((run_folder / "summary.json").read_text())
    data = tmp_path / "archive"
    data.mkdir()
    run = {
        "protocol": "probe",
        "seed": 7,
        "parameters": json.dumps(info["parameters"]),
        "law": "{}",
        "sha256": reference.identity["trace_sha256"],
        **{k: reference.metrics[k] for k in readouts.COUNTS + readouts.ANGLES},
    }
    with (data / "archive-runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=run)
        writer.writeheader()
        writer.writerow({k: ("nan" if v is None else v) for k, v in run.items()})
    with gzip.open(data / "archive-events.csv.gz", "wt", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["protocol", "seed", *reference.rows[0]]
        )
        writer.writeheader()
        writer.writerows(
            {"protocol": "probe", "seed": 7, **row} for row in reference.rows
        )
    monkeypatch.setattr(readouts, "AUDIT", data)
    readouts.archive.cache_clear()
    try:
        archived = readouts.common_events(run_folder)
        assert archived.identity["event_source"] == "archive-events.csv.gz"
        assert archived.metrics == reference.metrics and archived.rows == reference.rows
        for changed in (
            dict(info, seed=8),
            dict(info, input_law={"shift": 1}),
            dict(info, parameters=dict(info["parameters"], ratio=2)),
        ):
            assert (
                readouts.common_events(run_folder, changed).identity["event_source"]
                == "events.py:summarize"
            )
        # Same identity and parameters, different trace bytes.
        with np.load(run_folder / "traces.npz") as src:
            arrays = dict(src)
        np.savez(run_folder / "traces.npz", **arrays, sample=np.arange(2))
        assert (
            readouts.common_events(run_folder).identity["event_source"]
            == "events.py:summarize"
        )
        with pytest.raises(ValueError, match="checksum"):
            readouts.common_events(
                run_folder, dict(info, artifact_sha256={"traces.npz": run["sha256"]})
            )
    finally:
        readouts.archive.cache_clear()


def test_plates_keep_missing_pairs_out_of_the_scatter(run_folder):
    from plates import Results

    # Results loads each summary with the same path convention as the real plates CLI.
    folder = run_folder.rename(run_folder.parent / "probe_seed0")
    info = json.loads((folder / "summary.json").read_text())
    info["seed"] = 0
    (folder / "summary.json").write_text(json.dumps(info))
    hd, gc, report = Results(folder.parent).cycle_angles("probe")
    assert report["windows"] == 4 and report["paired_hd_gc"] == len(hd) == len(gc) == 0
    (folder / "cycles.csv").write_text("hd_deg,gc_deg\n12,28\n")
    hd, gc, report = Results(folder.parent, "legacy-window").cycle_angles("probe")
    assert report["readout"] == "legacy-window"
    assert hd.tolist() == [12] and gc.tolist() == [28]
