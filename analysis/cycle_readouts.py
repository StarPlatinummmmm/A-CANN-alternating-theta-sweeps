"""Read the common 100-ms event table from the audited archive or its estimator."""

import csv
import gzip
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

AUDIT = Path(__file__).resolve().parents[1] / "reference"
DEFINITION = "common-bracketed-100ms"
COUNTS = (
    "windows",
    "valid",
    "paired_hd_gc",
    "same_side",
    "adjacent",
    "switches",
    "multiple",
    "coverage_10pct",
    "coverage_50pct",
)
ANGLES = (
    "hd_deg",
    "signed_hd_deg",
    "gc_deg",
    "path_deg",
    "relative_chord_deg",
    "mean_chord",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@cache
def archive():
    run_path = AUDIT / "archive-runs.csv"
    event_path = AUDIT / "archive-events.csv.gz"
    if not run_path.exists() and not event_path.exists():
        return {}, {}, {}
    grouped = defaultdict(list)
    with gzip.open(event_path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row.pop("protocol"), int(row.pop("seed"))
            grouped[key].append(row)
    with run_path.open(newline="") as stream:
        runs = {(r["protocol"], int(r["seed"])): r for r in csv.DictReader(stream)}
    provenance = {
        "event_source": "archive-events.csv.gz",
        "event_source_sha256": sha256(event_path),
        "run_index_sha256": sha256(run_path),
    }
    return grouped, runs, provenance


@dataclass
class CycleReadout:
    identity: dict
    rows: list
    metrics: dict

    def report(self):
        return {**self.identity, **self.metrics}


def common_events(folder, info=None):
    """Resolve by trace bytes, run identity and effective settings; never update the input."""
    info = (
        info if info is not None else json.loads((folder / "summary.json").read_text())
    )
    trace_path = folder / "traces.npz"
    digest = sha256(trace_path)
    recorded_hash = info.get("artifact_sha256", {}).get("traces.npz")
    if recorded_hash is not None and recorded_hash != digest:
        raise ValueError(f"Trace checksum differs from summary at {folder}")
    key = info["protocol"], info["seed"]
    if info.get("sample_clock", "pre-step-v1") != "pre-step-v1":
        raise ValueError(f"Unsupported sample clock at {folder}")
    groups, runs, archive_provenance = archive()
    saved = runs.get(key)
    if (
        saved
        and saved["sha256"] == digest
        and json.loads(saved["parameters"]) == info["parameters"]
        and json.loads(saved["law"]) == info.get("input_law", {})
    ):
        rows = groups[key]
        stats = saved
        provenance = archive_provenance
        if len(rows) != int(stats["windows"]):
            raise ValueError(f"Incomplete audited event table for {key}")
    else:
        from analysis import events as estimator
        with np.load(trace_path) as trace:
            measured, stats = estimator.summarize(trace, info)
        rows = [{k: str(v) for k, v in row.items()} for row in measured]
        provenance = {
            "event_source": "events.py:summarize",
            "event_source_sha256": sha256(Path(estimator.__file__)),
            "run_index_sha256": "",
        }
    identity = {
        "protocol": key[0],
        "seed": key[1],
        "readout": DEFINITION,
        "trace_sha256": digest,
        **provenance,
    }
    metrics = {name: int(stats[name]) for name in COUNTS}
    for name in ANGLES:
        value = float(stats[name])
        metrics[name] = value if np.isfinite(value) else None
    for name, numerator, denominator in (
        ("coverage", "valid", "windows"),
        ("same_side_fraction", "same_side", "paired_hd_gc"),
        ("switch_fraction", "switches", "adjacent"),
    ):
        metrics[name] = (
            metrics[numerator] / metrics[denominator] if metrics[denominator] else None
        )
    return CycleReadout(identity, rows, metrics)


def write_events(readouts, out):
    """Publish only a complete CSV, including provenance on every row."""
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        with out.open(newline="") as existing:
            header = next(csv.reader(existing), [])
        if header[:4] != ["protocol", "seed", "readout", "trace_sha256"]:
            raise ValueError(
                f"Destination already contains a different artifact: {out}"
            )
    fd, name = tempfile.mkstemp(dir=out.parent)
    tmp = Path(name)
    try:
        writer = None
        with os.fdopen(fd, "w", newline="") as stream:
            for result in readouts:
                for row in result.rows:
                    record = {**result.identity, **row}
                    if writer is None:
                        writer = csv.DictWriter(
                            stream, fieldnames=list(record), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(record)
        if writer is None:
            raise ValueError("No population cycle rows to export")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def export_root(root, out):
    folders = (
        path.parent
        for path in sorted(root.glob("*_seed*/summary.json"))
        if path.parent.name != "steady-exploration_seed0"
    )
    write_events((common_events(folder) for folder in folders), out)
