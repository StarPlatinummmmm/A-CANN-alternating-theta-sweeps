"""Recheck a frozen baseline on unseen seeds and intermediate behavior conditions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from analysis.paired_readouts import paired
from sweeps import BASE, reproduce

CONDITIONS = {
    "straight": BASE,
    "turn-cw": replace(BASE, path="turn", turn_rate=-75),
    "turn-ccw": replace(BASE, path="turn", turn_rate=75),
    "spacing": replace(BASE, ratio=1 / 1.16),
    "speed": replace(BASE, speed=0.72, fixed_travel_distance=True),
    "random": replace(BASE, path="random"),
}
SEEDS = (870551, 870552, 870553)


def trial(job):
    name, seed, out = job
    folder = out / f"{name}_seed{seed}"
    reproduce(name, CONDITIONS[name], seed, folder)
    record = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "traces.npz") as trace:
        record["paired"] = paired(trace, record["parameters"])
        if name.startswith("turn"):
            diff = trace["internal_hd"] - trace["heading"]
            mean = np.angle(np.mean(np.exp(1j * diff[len(diff) // 2 :])))
            record["signed_anticipation_deg"] = float(
                np.rad2deg(mean) * np.sign(CONDITIONS[name].turn_rate)
            )
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    jobs = [(name, seed, args.out) for name in CONDITIONS for seed in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(trial, jobs))
    (args.out / "holdout.json").write_text(
        json.dumps(results, indent=2, allow_nan=False, default=lambda value: value.item()) + "\n"
    )
