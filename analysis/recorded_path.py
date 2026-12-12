"""Drive the unchanged coupled model with a held-out rat trajectory in place of a simulated walk."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from simulation import run
from sweeps import BASE
from analysis.paired_readouts import paired
from dataclasses import asdict


def replay(source, prefix, out):
    with np.load(source) as data:
        t = data[prefix + "_time"].astype(float)
        cm = data[prefix + "_animal"].astype(float)
    if not np.allclose(np.diff(t), 0.005, atol=2e-5, rtol=0):
        raise ValueError("Expected contiguous 200 Hz behavior")
    t -= t[0]
    clock = np.arange(int(round(t[-1] * 1000)) + 1) / 1000
    observed = np.column_stack([np.interp(clock, t, cm[:, i]) for i in (0, 1)])
    velocity = np.gradient(observed, 0.001, axis=0)
    speed = np.linalg.norm(velocity, axis=1)
    if np.any(speed <= 0):
        raise ValueError(
            "The selected running epoch must have a defined movement heading"
        )
    # Keep the recorded speed fluctuations and path curvature; map mean speed
    # to the shared reference gain, since these data have no model-unit calibration.
    cm_per_unit = speed.mean() / (BASE.speed * np.sqrt(2) * np.pi)
    xy = (observed - observed[0]) / cm_per_unit - np.pi
    heading = np.arctan2(velocity[:, 1], velocity[:, 0])
    gains = speed / (cm_per_unit * np.sqrt(2) * np.pi)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in (0, 1, 2):
        data = run(BASE, steps=len(clock), seed=seed, motion=(xy, heading, gains))
        np.savez_compressed(
            out / f"replay-{seed}.npz", time_s=clock, observed_cm=observed, **data
        )
        rows.append(dict(seed=seed, **paired(data, asdict(BASE))))
    report = dict(
        source=source.name,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        segment=prefix,
        model_units_cm=cm_per_unit,
        duration_s=clock[-1],
        heading="movement tangent",
        units="mean recorded speed mapped to reference model speed",
        rows=rows,
    )
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prefix", default="f1_gt20_1")
    a = p.parse_args()
    replay(a.source, a.prefix, a.out)
