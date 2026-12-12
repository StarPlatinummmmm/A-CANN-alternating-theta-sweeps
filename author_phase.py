"""Fig. 5/7 post-update HD spike samples and Fig. 7D circular-linear readout."""

import argparse
import csv
import gzip
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.optimize import fminbound

TAU = 2 * np.pi
THETA = (0.28, 0.23, 0.18, 0.13, 0.08)
KEY = ("condition", "theta", "adaptation", "seed", "direction")
AUDIT = Path(__file__).resolve().parent / "reference"


def fit(heading, phase):
    """CircularLinearReg.cl_corr(..., return_pval=True), coefficient and fit."""
    x, phi = np.asarray(heading, float), np.asarray(phase, float)
    if x.ndim != 1 or x.shape != phi.shape or len(x) < 2:
        raise ValueError("Expected paired 1-D occupied-bin samples (at least two)")
    if not np.isfinite(x).all() or not np.isfinite(phi).all():
        raise ValueError("Non-finite heading or phase")

    def residual(s):
        return np.exp(1j * (phi - TAU * s * x)).mean()

    slope = fminbound(lambda s: -abs(residual(s)), 0, 1 / TAU)
    vector = residual(slope)
    u = (TAU * abs(slope) * x) % TAU

    def center_and_rayleigh(v):
        z = np.exp(1j * v).sum()
        n = len(v)
        p = np.exp(np.sqrt(1 + 4 * n + 4 * (n * n - abs(z) ** 2)) - (1 + 2 * n))
        return np.sin(v - np.angle(z)), p

    a, px = center_and_rayleigh(u)
    b, py = center_and_rayleigh(phi)
    uniform = px > 0.5 or py > 0.5
    numerator = np.dot(a, b)
    if uniform:
        numerator = (
            abs(np.exp(1j * (u - phi)).sum()) - abs(np.exp(1j * (u + phi)).sum())
        ) / 2
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return {
        "occupied_ms": len(x),
        "slope_cycles_per_rad": slope,
        "slope_rad_per_rad": TAU * slope,
        "offset_rad": np.angle(vector) % TAU,
        "resultant": abs(vector),
        "rayleigh_x": px,
        "rayleigh_phase": py,
        "uniform_branch": uniform,
        "clcc": numerator / denominator if denominator else np.nan,
    }


def record_events(out, seeds):
    from hd_cells import GROUPS, SPIKE_MEAN_PER_BIN, record

    settings = [("skipping", gain, GROUPS["skipping"][1]) for gain in THETA]
    settings.extend((name, *GROUPS[name]) for name in ("classic", "rhythmic"))
    with gzip.open(out, "wt", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow([*KEY, "ms", "heading_rad", "phase_rad"])
        for seed in seeds:
            for direction, sign in [("CCW", 1), ("CW", -1)]:
                for condition, gain, adaptation in settings:
                    h, phi, _, _, post_rate = record(
                        gain,
                        adaptation,
                        True,
                        seed,
                        turn_sign=sign,
                        with_post_probe=True,
                    )
                    occupied = (
                        np.random.default_rng(seed).poisson(
                            SPIKE_MEAN_PER_BIN * post_rate
                        )
                        > 0
                    )
                    w.writerows(
                        (condition, gain, adaptation, seed, direction, i, h[i], phi[i])
                        for i in np.flatnonzero(occupied)
                    )


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def analyze(events, out):
    fits = []
    with gzip.open(events, "rt") as stream:
        reader = csv.DictReader(stream)
        for key, group in groupby(reader, lambda r: tuple(r[k] for k in KEY)):
            x, phi = np.array(
                [(float(r["heading_rad"]), float(r["phase_rad"])) for r in group]
            ).T
            frames = [("physical", x)]
            if key[-1] == "CW":
                frames.append(("turn-aligned", -x))
            for frame, h in frames:
                fits.append(dict(zip(KEY, key)) | {"frame": frame} | fit(h, phi))
    identities = [tuple(r[k] for k in (*KEY, "frame")) for r in fits]
    if len(set(identities)) != len(fits):
        raise ValueError("Each run must be a single contiguous block in the event file")
    write_rows(out / "fits.csv", fits)
    groups = defaultdict(list)
    for r in fits:
        groups[
            "shared", r["condition"], float(r["theta"]), r["direction"], r["frame"]
        ].append(r["clcc"])
    for series, file, col in [
        ("author-notebook", "history-phase.csv", "clcc"),
        ("historical-ring-replay", "source-phase-replay.csv", "source_clcc"),
    ]:
        with (AUDIT / file).open() as stream:
            for r in csv.DictReader(stream):
                if r.get("series", "population") == "population":
                    groups[
                        series,
                        "skipping",
                        round(float(r["theta"]), 2),
                        "CCW",
                        "physical",
                    ].append(float(r[col]))
    summary = [
        {
            "series": s,
            "condition": c,
            "theta": g,
            "direction": d,
            "frame": f,
            "n": len(v),
            "mean_clcc": np.mean(v),
            "sd_clcc": np.std(v),
        }
        for (s, c, g, d, f), v in groups.items()
    ]
    write_rows(out / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/hd/author-phase"))
    p.add_argument(
        "--events", type=Path, help="Refit a grouped events.csv.gz without simulating"
    )
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        p.error("Seeds must be distinct")
    a.out.mkdir(parents=True, exist_ok=True)
    events = a.events or a.out / "events.csv.gz"
    if not a.events:
        record_events(events, a.seeds)
    analyze(events, a.out)
