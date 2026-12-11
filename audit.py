"""Audit protocol coverage and summarize numerical comparisons from unrounded results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import linregress

from measurements import measure
from sweeps import protocols
from validate import compare


def summarize(results, out):
    out.mkdir(exist_ok=True, parents=True)
    expected = [
        (name, seed)
        for name, _ in protocols()
        for seed in range(
            10 if name.startswith(("speed-", "spacing-", "table-speed-")) else 1
        )
    ]
    rows = []
    missing = []
    for name, seed in expected:
        folder = results / f"{name}_seed{seed}"
        if not all(
            (folder / file).is_file()
            for file in ["summary.json", "traces.npz", "cycles.csv"]
        ):
            missing.append(folder.name)
            continue
        raw = json.loads((folder / "summary.json").read_text())
        if name != raw["protocol"] or raw["seed"] != seed:
            raise ValueError(f"Run identity mismatch: {folder}")
        derived = (
            measure(folder)
            if name.startswith(
                (
                    "speed-",
                    "table-speed-",
                    "spacing-",
                    "hd_adaptation-",
                    "gc_adaptation-",
                )
            )
            else {}
        )
        rows.append(dict(protocol=name, seed=seed, **raw["metrics"], **derived))
    if missing:
        raise ValueError(f"{len(missing)} incomplete runs; first: {missing[:10]}")
    with (out / "population.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    def curve(prefix, key):
        curves = {}
        for row in rows:
            if row["protocol"].startswith(prefix):
                idx = int(row["protocol"].removeprefix(prefix))
                curves.setdefault(idx, []).append(row[key])
        return np.array([np.mean(curves[i]) for i in sorted(curves)])

    def trend(x, y):
        fit = linregress(x, y)
        return {
            "first": float(y[0]),
            "last": float(y[-1]),
            "minimum": float(min(y)),
            "maximum": float(max(y)),
            "slope": float(fit.slope),
            "r_squared": float(fit.rvalue**2),
        }

    report = {
        "expected_runs": len(expected),
        "complete_runs": len(rows),
        "straight": compare(
            results / "straight_seed0/traces.npz",
            Path(__file__).parent / "validation/author-straight-seed0.npz",
        ),
    }
    speed = np.linspace(0.3, 1.5, 10)
    report["speed"] = {
        key: trend(speed, curve("speed-", key))
        for key in [
            "published_alternation",
            "published_angle_variance",
            "published_gc_deg",
            "published_reach",
        ]
    }
    report["tables_S1_S2_speed"] = {
        key: trend(np.linspace(0.1, 1.0, 5), curve("table-speed-", key))
        for key in [
            "published_alternation",
            "published_angle_variance",
            "published_gc_deg",
            "published_reach",
        ]
    }
    report["tables_S1_S2_baseline"] = measure(results / "table-baseline_seed0")
    spacing = np.linspace(0.3, 1.5, 13)
    report["spacing"] = {
        key: trend(spacing, curve("spacing-", key))
        for key in ["excursion_physical", "excursion_phase"]
    }
    adapt = np.linspace(7, 18, 13)
    report["adaptation"] = {
        "HD_angle": trend(adapt, curve("hd_adaptation-", "published_hd_deg")),
        "GC_angle": trend(adapt, curve("gc_adaptation-", "published_gc_deg")),
        "GC_reach": trend(adapt, curve("gc_adaptation-", "published_reach")),
    }
    report["sensitivity_ranges"] = {
        key: float(np.ptp(curve("sensitivity-" + key + "-", "alternation")))
        for key in [
            "speed",
            "theta_hd",
            "theta_gc",
            "hd_adaptation",
            "gc_adaptation",
            "phase_offset",
            "gc_connection_noise",
            "hd_connection_noise",
        ]
    }
    report["joint_septal_loss"] = {}
    for name in ["smooth", "strong"]:
        with np.load(results / f"{name}_seed0/traces.npz") as d:
            v = (d["decoded"] - d["xy"])[2000:]
            turns = np.ptp(np.unwrap(np.arctan2(v[:, 1], v[:, 0]))) / (2 * np.pi)
            report["joint_septal_loss"][name] = {
                "mean_radius": float(np.linalg.norm(v, axis=1).mean()),
                "turns_in_two_seconds": float(turns),
            }
    (out / "population.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(f"Verified {len(rows)} population runs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/audit"))
    a = p.parse_args()
    summarize(a.results, a.out)
