"""Compare phase estimators on complete preferred-direction crossings (cell 50)."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from hd_cells import PROBE_INDEX, SLOPE_LIMIT, SPIKE_MEAN_PER_BIN, record
from sweeps import BASE


def fit(x, phi, w, bounds=(-SLOPE_LIMIT, SLOPE_LIMIT)):
    """Screen local optima on a coarse slope grid, refine on the original samples."""
    w = np.asarray(w, float)
    if len(w) < 3 or w.sum() <= 0 or np.ptp(x) < 1e-9:
        return [np.nan] * 7
    w = w / w.sum()
    z = w * np.exp(1j * phi)

    def strength(s):
        return abs(np.sum(z * np.exp(-1j * s * x)))

    # Bin only for locating candidates. Boundaries and final fits use every sample.
    edges = np.linspace(x.min(), x.max(), 257)
    centers = (edges[1:] + edges[:-1]) / 2
    sums = np.histogram(x, edges, weights=z)[0]
    grid = np.linspace(*bounds, 101)
    coarse = abs(np.exp(-1j * grid[:, None] * centers) @ sums)
    candidates = [(s, strength(s)) for s in bounds]
    for i in find_peaks(coarse)[0]:
        s = minimize_scalar(
            lambda v: -strength(v), bounds=(grid[i - 1], grid[i + 1]), method="bounded"
        ).x
        candidates.append((s, strength(s)))
    candidates.sort(key=lambda item: -item[1])
    s, r = candidates[0]
    if r <= 32 * np.finfo(float).eps:
        return [np.nan, r, strength(0.0), np.nan, False, 0, 0.0]
    a = abs(s) * x

    def residual(y):
        return np.sin(y - np.angle(np.sum(w * np.exp(1j * y))))

    u, v = residual(a), residual(phi)
    denom = np.sqrt(np.sum(w * u * u) * np.sum(w * v * v))
    return [
        s,
        r,
        strength(0.0),
        np.sum(w * u * v) / denom if denom > 0 else np.nan,
        s in bounds,
        len(candidates) - 2,
        r - candidates[1][1],
    ]


def validate():
    x = np.linspace(-1.0, 1.0, 101)
    for slope in (-2.0, 0.0, 2.0):
        for offset in (0.1, 6.1):
            phi = (slope * x + offset) % (2 * np.pi)
            np.testing.assert_allclose(
                fit(x, phi, np.ones_like(x))[0], slope, atol=1e-5
            )
    x = np.repeat(x, 4)
    null = np.tile(np.arange(4) * np.pi / 2, len(x) // 4)
    slope, resultant, *_ = fit(x, null, np.ones(len(x)))
    assert np.isnan(slope) and resultant < 1e-12


def analyze(out, seeds):
    validate()
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "seed",
                "turn_sign",
                "theta",
                "pass",
                "method",
                "range",
                "samples",
                "slope",
                "R",
                "R0",
                "clcc",
                "boundary",
                "interior_modes",
                "next_R_gap",
            ]
        )
        for seed in seeds:
            for sign in (-1, 1):
                for alpha in np.linspace(0, BASE.theta_hd, 8):
                    h, phi, _, rates = record(
                        alpha, BASE.hd_adaptation, True, seed, turn_sign=sign
                    )
                    rate = rates[:, PROBE_INDEX]
                    z = sign * h
                    progress = np.unwrap(z)
                    # Identify complete passes about multiples of 2pi in unwrapped angle.
                    branch = np.rint(progress / (2 * np.pi)).astype(int)
                    groups = []
                    for k in np.unique(branch):
                        region = np.flatnonzero(branch == k)
                        if (
                            min(progress[region] - 2 * np.pi * k) <= -np.pi / 2
                            and max(progress[region] - 2 * np.pi * k) >= np.pi / 2
                        ):
                            groups.append(region[abs(z[region]) < np.pi / 2])
                    spikes = (
                        np.random.default_rng(seed).poisson(rate * SPIKE_MEAN_PER_BIN)
                        > 0
                    )
                    peaks = np.arange(0, len(h), 100) + rate.reshape(-1, 100).argmax(
                        axis=1
                    )
                    for index, ids in [
                        ("pooled", np.concatenate(groups)),
                        *enumerate(groups),
                    ]:
                        for method, t, w in [
                            ("occupied", ids[spikes[ids]], None),
                            ("weighted", ids, rate[ids]),
                            ("cycle-peak", np.intersect1d(ids, peaks), None),
                        ]:
                            if w is None:
                                w = np.ones(len(t))
                            row = fit(z[t], phi[t], w)
                            writer.writerow(
                                [
                                    seed,
                                    sign,
                                    alpha,
                                    index,
                                    method,
                                    "symmetric",
                                    len(t),
                                    *row,
                                ]
                            )
                    # Source notebook fits all occupied bins, including those outside the display.
                    ids = np.flatnonzero(spikes)
                    for mode, bounds in [
                        ("source-range", (0.0, 1.0)),
                        ("symmetric", (-SLOPE_LIMIT, SLOPE_LIMIT)),
                    ]:
                        writer.writerow(
                            [
                                seed,
                                sign,
                                alpha,
                                "full-ring",
                                "occupied",
                                mode,
                                len(ids),
                                *fit(z[ids], phi[ids], np.ones(len(ids)), bounds),
                            ]
                        )
                    stream.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()
    analyze(a.out, a.seeds)
