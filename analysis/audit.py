"""Audit protocol coverage and summarize numerical comparisons from unrounded results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import linregress

from analysis.cycle_readouts import common_events
from analysis.measurements import source_measure
from sweeps import (
    ORBIT_GAINS,
    THETA_PERIOD_MS,
    ADAPTATION_GAINS,
    BASE,
    SPACINGS,
    SPEED_GAINS,
    SAMPLE_CLOCK,
    protocols,
)
from dataclasses import asdict
from validate import REFERENCE, compare


def summarize(results, out):
    out.mkdir(exist_ok=True, parents=True)
    expected = [
        (name, seed)
        for name, _ in protocols()
        for seed in range(
            10 if name.startswith(("speed-", "spacing-", "table-speed-")) else 1
        )
    ]
    conditions = dict(protocols())
    rows = []
    common_straight = None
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
        if raw.get("sample_clock") != SAMPLE_CLOCK or raw["parameters"] != asdict(
            conditions[name]
        ):
            raise ValueError(f"Unexpected parameters in {folder}")
        derived = (
            source_measure(folder)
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
        common = common_events(folder, raw).report()
        if (name, seed) == ("straight", 0):
            common_straight = common
        changed = [k for k, v in raw["parameters"].items() if v != getattr(BASE, k)]
        rows.append(
            dict(
                protocol=name,
                seed=seed,
                changed_parameters=",".join(changed),
                legacy_metrics_readout="legacy-window",
                **{f"common_{k}": v for k, v in common.items() if k not in ("protocol", "seed")},
                **raw["metrics"],
                **derived,
            )
        )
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
            "maximum_at": float(x[np.argmax(y)]),
            "nondecreasing": bool(np.all(np.diff(y) >= 0)),
            "slope": float(fit.slope),
            "r_squared": float(fit.rvalue**2),
        }

    report = {
        "expected_runs": len(expected),
        "complete_runs": len(rows),
        "shared_baseline": asdict(BASE),
        "common_straight": common_straight,
        "source_peaks_straight": source_measure(results / "straight_seed0"),
        "author_straight": compare(
            results / "author-straight_seed0/traces.npz",
            REFERENCE,
        ),
    }
    cycles = np.genfromtxt(
        results / "straight_seed0/cycles.csv", delimiter=",", names=True
    )
    report["legacy_window_straight"] = dict(
        same_side_fraction=float(np.mean(cycles["hd_deg"] * cycles["gc_deg"] > 0)),
        alternating_pairs=int(np.sum(np.diff(np.sign(cycles["gc_deg"])) != 0)),
        adjacent_pairs=len(cycles) - 1,
        outward_mean_rate=float(cycles["outward_rate"].mean()),
        inward_mean_rate=float(cycles["inward_rate"].mean()),
    )
    # Preserve the mixed view read by older reports.
    report["primary_straight"] = {
        **report["source_peaks_straight"], **report["legacy_window_straight"]
    }
    # Positive values denote a lead in the animal's direction of rotation.
    report["turn_lead_deg"] = {}
    for name in ("turn-rate--90", "turn-rate-90"):
        with np.load(results / f"{name}_seed0/traces.npz") as trace:
            keep = slice(len(trace["heading"]) // 2, None)
            heading = trace["heading"][keep]
            rotation = np.sign(np.diff(np.unwrap(heading)).mean())
            offset = trace["internal_hd"][keep] - heading
            report["turn_lead_deg"][name] = float(
                rotation * np.degrees(np.angle(np.exp(1j * offset).mean()))
            )
    speed = SPEED_GAINS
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
    report["tables_S1_S2_baseline"] = source_measure(results / "table-baseline_seed0")
    spacing = SPACINGS
    report["spacing"] = {
        key: trend(spacing, curve("spacing-", key))
        for key in ["excursion_physical", "excursion_phase"]
    }
    adapt = ADAPTATION_GAINS
    report["adaptation"] = {
        "HD_angle": trend(adapt, curve("hd_adaptation-", "published_hd_deg")),
        "HD_rate_weighted_rms": trend(
            adapt, curve("hd_adaptation-", "hd_rate_weighted_rms_deg")
        ),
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
    for name in [
        "smooth",
        "strong",
        *(f"low-{label}-{g}" for g in ORBIT_GAINS for label in ("on", "off")),
    ]:
        with np.load(results / f"{name}_seed0/traces.npz") as d:
            v = (d["decoded"] - d["xy"])[2000:]
            turns = np.unwrap(np.arctan2(v[:, 1], v[:, 0])) / (2 * np.pi)
            report["joint_septal_loss"][name] = {
                "mean_radius": float(np.linalg.norm(v, axis=1).mean()),
                "angular_range_turns": float(np.ptp(turns)),
                "net_turns": float(turns[-1] - turns[0]),
                "median_abs_turns_per_cycle": float(
                    np.median(np.abs(np.diff(turns[::THETA_PERIOD_MS])))
                ),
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
