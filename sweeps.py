"""Run the population protocols and retain per-cycle measurements plus source traces."""

import argparse
import hashlib
import inspect
import platform
from importlib.metadata import version
import json
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from analysis.cycle_readouts import common_events, sha256, write_events
from simulation import Condition, SAMPLE_CLOCK, THETA_PERIOD_MS, run

# Reconstruction baseline selected across the straight, spacing and HD-class tests.
# HD gain 15 corresponds to m = 1.5 at tau/tau_a = 0.1; theta gain 0.28 is
# the common septal coefficient. The archived protocols below preserve their own values.
BASE = Condition()

# Square-torus controls reproduce the original scripts for regression.
# GridcellSweeps_basic.py uses a stronger GC adaptation and a 3 + 2v cue.
AUTHOR_STRAIGHT = replace(
    BASE,
    geometry="square",
    hd_adaptation=12.0,
    theta_hd=0.4,
    speed=1.0,
    hd_noise=0.01,
    gc_noise=0.1,
    theta_initial_phase=np.pi / 2,
    phase_speed_slope=0.0,
    gc_adaptation=20.0,
    theta_gc=0.6,
    gc_input_slope=2.0,
)
TABLE = replace(AUTHOR_STRAIGHT, theta_hd=0.8, theta_gc=1.0, gc_adaptation=10.0)
# Network_simulation.py at 17676f4 applies (1 + v/3) to phase shift and cue.
AUTHOR_SPEED = replace(
    BASE,
    geometry="square",
    hd_adaptation=12.0,
    theta_hd=0.4,
    speed=1.0,
    fixed_travel_distance=True,
)

# Relative adaptation gains (m times tau_a/tau), spanning Table S2's 0.7–1.8.
ADAPTATION_GAINS = np.linspace(7.0, 18.0, 13)
SPEED_GAINS = np.linspace(0.3, 1.5, 10)  # Speed_Modulation.py
SPACINGS = np.linspace(0.3, 1.5, 13)  # Table S2, relative module spacing
# Fig. 7E–H removes both theta inputs; retain the same animal speed and cue law.
INACTIVATION = replace(BASE, theta_hd=0.0, theta_gc=0.0)
S7_NOISE_FRACTION = (
    0.01  # Reference SD as fraction of peak weight, unspecified in Table S1.
)


# Fig. 7 discussion predicts orbiting at low running speed. Use the lowest
# Table S2 speed for matched theta-on/off trials. The two highest gains extend
# the reported adaptation range to locate the transition to sustained orbits.
LOW_SPEED = 0.1
ORBIT_GAINS = (10, 18, 20, 35, 45)


def protocols():
    yield "straight", BASE
    yield "author-straight", AUTHOR_STRAIGHT
    yield "author-speed", AUTHOR_SPEED
    table = TABLE
    yield "table-baseline", table
    for i, gain in enumerate(np.linspace(0.1, 1.0, 5)):
        yield f"table-speed-{i}", replace(table, speed=float(gain))
    for path in ["random", "turn", "v", "u", "circle", "accelerate", "decelerate"]:
        yield path, replace(BASE, path=path)
    for rate in [-180, -90, -45, 0, 45, 90, 180]:
        yield f"turn-rate-{rate}", replace(BASE, path="turn", turn_rate=rate)
    for i, speed in enumerate(SPEED_GAINS):
        # Speed_Modulation.py compares the same path length at each speed.
        yield (
            f"speed-{i}",
            replace(BASE, speed=float(speed), fixed_travel_distance=True),
        )
    for i, spacing in enumerate(SPACINGS):
        yield (
            f"spacing-{i}",
            replace(BASE, ratio=1 / spacing),
        )
    for key in ["hd_adaptation", "gc_adaptation"]:
        for i, m in enumerate(ADAPTATION_GAINS):
            yield f"{key}-{i}", replace(BASE, **{key: float(m)})
    # Fig. 4F couples the dorsal-to-ventral increases in grid spacing and adaptation.
    for label, spacing, adaptation in [
        ("dorsal", 0.5, 7.0),
        ("middle", 1.0, 12.5),
        ("ventral", 1.5, 18.0),
    ]:
        yield (
            f"module-{label}",
            replace(
                BASE,
                ratio=1 / spacing,
                gc_adaptation=adaptation,
            ),
        )
    yield "adaptation-off", replace(BASE, gc_adaptation=0, hd_adaptation=0)
    for name, strength in [("smooth", BASE.gc_adaptation), ("strong", 20)]:
        yield name, replace(INACTIVATION, gc_adaptation=strength)
    for gain in ORBIT_GAINS:
        for label, preset in [("on", BASE), ("off", INACTIVATION)]:
            yield (
                f"low-{label}-{gain}",
                replace(preset, speed=LOW_SPEED, gc_adaptation=gain),
            )
    for key in [
        "hd_adaptation",
        "gc_adaptation",
        "theta_hd",
        "theta_gc",
        "speed",
        "phase_offset",
        "hd_connection_noise",
        "gc_connection_noise",
    ]:
        # S7 does not specify an absolute synaptic-noise SD in Table S1.
        # Explicit reconstruction convention: 1% of the peak kernel weight.
        ref = {
            "hd_connection_noise": S7_NOISE_FRACTION * 0.8 / (2 * np.pi * 0.4**2),
            "gc_connection_noise": S7_NOISE_FRACTION
            * 0.005
            / (np.sqrt(2 * np.pi) * 0.8),
        }.get(key, getattr(BASE, key))
        for i, factor in enumerate(np.linspace(0.1, 2, 11)):
            yield f"sensitivity-{key}-{i}", replace(BASE, **{key: float(ref * factor)})


def cycles(data):
    rows = []
    for start in range(
        len(data["xy"]) // 2, len(data["xy"]) - THETA_PERIOD_MS + 1, THETA_PERIOD_MS
    ):
        s = slice(start, start + THETA_PERIOD_MS)
        xy = data["xy"][s]
        angle = data["heading"][s][0]
        forward = np.array([np.cos(angle), np.sin(angle)])
        left = np.array([-forward[1], forward[0]])
        loc = data["decoded"][s]
        hd_i = np.argmax(data["hd_rates"][s].max(axis=1))
        hd = data["internal_hd"][start + hd_i] - data["heading"][start + hd_i]
        delta = loc - loc[0]
        tip = np.argmax(delta @ forward)
        displacement = delta[tip]
        gc = np.arctan2(displacement @ left, displacement @ forward)
        rate = data["gc_peak"][s]
        rel = np.linalg.norm(loc - xy, axis=1)
        outward = np.gradient(rel) > 0
        phase = np.unwrap(data["phase"][s], axis=0)
        rows.append(
            [
                start,
                np.degrees(np.angle(np.exp(1j * hd))),
                np.degrees(gc),
                np.linalg.norm(displacement),
                np.linalg.norm(phase[tip] - phase[0]),
                np.mean(rate[outward]) if outward.any() else np.nan,
                np.mean(rate[~outward]) if not outward.all() else np.nan,
            ]
        )
    return np.asarray(rows)


def metrics(rows):
    hd, gc = rows[:, 1:3].T
    d = np.angle(np.exp(1j * np.diff(np.deg2rad(gc))))
    denom = 2 * np.maximum(abs(d[:-1]), abs(d[1:]))
    scores = np.divide(
        abs(np.diff(d)), denom, out=np.full_like(denom, np.nan), where=denom > 0
    )
    return {
        "hd_deg": float(abs(hd).mean()),
        "gc_deg": float(abs(gc).mean()),
        "gc_variance": float(abs(gc).var()),
        "reach": float(rows[:, 3].mean()),
        "phase_reach": float(rows[:, 4].mean()),
        "same_side": float(np.mean(hd * gc > 0)),
        "alternation": float(np.nanmean(scores)),
        "outward_rate": float(np.nanmean(rows[:, 5])),
        "inward_rate": float(np.nanmean(rows[:, 6])),
    }


def run_identity(name, condition, seed):
    """Fingerprints distinguish simulation changes from saved-event analysis changes."""
    return {
        "sample_clock": SAMPLE_CLOCK,
        "protocol": name,
        "seed": seed,
        "parameters": asdict(condition),
        "simulation_sha256": hashlib.sha256(
            Path(__file__).with_name("simulation.py").read_bytes()
        ).hexdigest(),
        "cycle_analysis_sha256": hashlib.sha256(
            (inspect.getsource(cycles) + inspect.getsource(metrics)).encode()
        ).hexdigest(),
        "software": {
            p: version(p)
            for p in (
                "canns",
                "canns-lib",
                "brainpy",
                "jax",
                "jaxlib",
                "numpy",
                "scipy",
            )
        },
        "python": platform.python_version(),
    }


def artifact_hashes(directory):
    hashes = {}
    for name in ("cycles.csv", "traces.npz"):
        with (directory / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def verify_cache(directory, identity):
    record = json.loads((directory / "summary.json").read_text())
    if any(record.get(k) != v for k, v in identity.items()) or not all(
        (directory / f).is_file() for f in ("cycles.csv", "traces.npz")
    ):
        raise ValueError(
            f"Run provenance differs or is incomplete at {directory}. "
            "Choose a fresh output directory for simulation. "
            "Archived traces remain readable with the readouts command."
        )
    if record.get("artifact_sha256") != artifact_hashes(directory):
        raise ValueError(f"Missing or mismatched artifact hashes at {directory}. "
                         "Use a fresh output directory to regenerate the run.")

    if "common_readout" in record:
        common_path = directory / "common-events.csv"
        if not common_path.is_file() or record["common_readout"].get("table_sha256") != sha256(common_path):
            raise ValueError(f"Missing or mismatched common event table at {directory}")


def reproduce(name, condition, seed, directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    identity = run_identity(name, condition, seed)
    if (directory / "summary.json").is_file():
        verify_cache(directory, identity)
        return
    with tempfile.TemporaryDirectory(prefix=".run-", dir=directory.parent) as temporary:
        work = Path(temporary) / "complete"
        work.mkdir()
        export(name, condition, seed, work, identity)
        try:
            work.rename(directory)
        except OSError:
            if not (directory / "summary.json").is_file():
                raise
            verify_cache(directory, identity)


def export(name, condition, seed, directory, identity=None):
    data = run(condition, seed=seed)
    np.savez_compressed(directory / "traces.npz", **data)
    rows = cycles(data)
    np.savetxt(
        directory / "cycles.csv",
        rows,
        delimiter=",",
        comments="",
        header="start_ms,hd_deg,gc_deg,length,phase_length,outward_rate,inward_rate",
    )
    record = {
        **(identity or run_identity(name, condition, seed)),
        "changes_from_baseline": {
            key: value
            for key, value in asdict(condition).items()
            if value != getattr(BASE, key)
        },
        "artifact_sha256": artifact_hashes(directory),
        "metrics": metrics(rows),
    }
    common = common_events(directory, record)
    write_events([common], directory / "common-events.csv")
    record["common_readout"] = {
        **common.report(), "table": "common-events.csv", "table_sha256": sha256(directory / "common-events.csv")
    }
    record["metrics_readout"] = "legacy-window"
    (directory / "summary.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=["list", "all", *dict(protocols())])
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for name, condition in protocols():
        if args.protocol == "list":
            print(name)
        elif args.protocol in ["all", name]:
            reproduce(name, condition, args.seed, args.out / f"{name}_seed{args.seed}")
