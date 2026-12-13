"""Single-cell HD protocols for Figs. 5 and 7, using the author's 100-cell ring."""

import argparse
import csv
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import brainpy.math as bm
import numpy as np
from scipy.optimize import curve_fit, minimize_scalar
from scipy.signal import correlate

from author_phase import fit as author_fit
from avn import skipping
from simulation import THETA_PERIOD_MS, make_hd_ring
from sweeps import BASE

# HDcell_autocorrelation_precession.ipynb: example neuron and Poisson mean
# per 1-ms bin per unit of model firing rate.
PROBE_INDEX = 50
SPIKE_MEAN_PER_BIN = 2.0
GROUPS = {
    "classic": (0.0, BASE.hd_adaptation),
    "rhythmic": (BASE.theta_hd, 0.0),
    "skipping": (BASE.theta_hd, BASE.hd_adaptation),
    "classic-width-control": (0.0, 0.0),
}
wrap = lambda x: np.angle(np.exp(1j * x))


@lru_cache(maxsize=4)
def _hd_trial(adaptation, with_post_probe):
    """Reuse the compiled ring across seeds, headings and theta amplitudes."""
    hd = make_hd_ring(replace(BASE, hd_adaptation=adaptation))

    def step(i, angle, modulation):
        incoming = hd.r.value
        hd.step_run(i, angle, modulation)
        sample = (hd.center.value[0], incoming)
        if with_post_probe:
            return (*sample, hd.r.value[PROBE_INDEX])
        return sample

    @bm.jit
    def integrate(steps, heading, modulation):
        hd.u[:] = 0.
        hd.v[:] = 0.
        hd.r[:] = 0.
        return bm.for_loop(step, (steps, heading, modulation))

    return integrate


def record(alpha, adaptation, rotating, seed, *, turn_sign=1, with_post_probe=False):
    """Record tuning rates and internal direction on the incoming (pre-step) population.

    step_run decodes hd.center from incoming rates before advancing them.
    Fig. 5C/7D sample Poisson events from the updated probe rate, 1 ms later.
    Both observations are indexed by the heading and theta input on this step.
    """
    if turn_sign not in (-1, 1):
        raise ValueError("turn_sign must be +1 or -1")
    # Notebook HDcell_autocorrelation_precession uses ten revolutions, 180°/s,
    # multiplicative angular-velocity noise and a 100 ms theta period.
    rng = np.random.default_rng(seed)
    bm.random.seed(seed)
    bm.set_dt(1.0)
    steps = np.arange(20000 if rotating else 4000)
    heading = (
        wrap(-np.pi + np.cumsum(turn_sign * np.pi / 1000 * (1 + rng.standard_normal(len(steps)))))
        if rotating
        else np.full(len(steps), -0.08 * np.pi)
    )
    phase = 2 * np.pi * (steps % THETA_PERIOD_MS) / THETA_PERIOD_MS
    # The isolated-HD assay prescribes head rotation and a septal sinusoid
    # at unit speed gain, as in the source notebook (no translational path).
    integrate = _hd_trial(adaptation, with_post_probe)
    recorded = integrate(steps, heading, 1 + alpha * np.cos(phase))
    return (heading, phase, *map(np.asarray, recorded))


def tuning(heading, rates):
    edges = np.linspace(-np.pi, np.pi, 101)
    angles = (edges[:-1] + edges[1:]) / 2
    dwell = np.histogram(heading, edges)[0]
    curves = []
    widths = []

    def gaussian(x, height, center, sigma, base):
        return base + height * np.exp(-0.5 * (wrap(x - center) / sigma) ** 2)

    for cell in rates.T:
        curve = np.histogram(heading, edges, weights=cell.astype(float))[
            0
        ] / np.maximum(dwell, 1)
        pars, _ = curve_fit(
            gaussian,
            angles,
            curve,
            p0=[curve.max(), angles[curve.argmax()], 0.5, 0.0],
            bounds=([0, -2 * np.pi, 0.01, -np.inf], [np.inf, 2 * np.pi, np.pi, np.inf]),
        )
        curves.append(curve)
        widths.append(np.rad2deg(4 * pars[2]))
    return angles, np.array(curves), np.array(widths)


def acg(rate):
    correlation = correlate(rate.astype(float), rate.astype(float), method="fft")
    center = len(rate) - 1
    values = correlation[center - 500 : center + 501]
    return np.clip(values / values[550:751].max(), 0, 1)


SLOPE_LIMIT = 4 * np.pi  # Two phase cycles per radian, analysis search range.


def phase_slope(angle, phase, limit=SLOPE_LIMIT):
    angle, phase = np.asarray(angle), np.asarray(phase)
    if angle.shape != phase.shape or limit <= 0:
        raise ValueError("Incompatible phase samples or slope bound")
    if len(angle) < 3 or np.ptp(angle) == 0:
        return np.nan, np.nan
    # Kempter circular-linear regression. Search ±2 cycles/radian and use the
    # best local maximum before calculating circular correlation.
    def loss(s):
        return -abs(np.exp(1j * (phase - s * angle)).mean())

    slopes = np.linspace(-limit, limit, 101)
    best = slopes[np.argmin([loss(s) for s in slopes])]
    dx = slopes[1] - slopes[0]
    lo, hi = max(-limit, best - dx), min(limit, best + dx)
    interior = minimize_scalar(loss, bounds=(lo, hi), method="bounded").x
    s = min((lo, interior, hi), key=loss)
    pred = abs(s) * angle

    def centered(x):
        return np.sin(x - np.angle(np.exp(1j * x).mean()))

    a, b = centered(pred), centered(phase)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return s, np.dot(a, b) / denom if denom > 0 else np.nan


def analyze(out, seed=0):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    settings = {
        **GROUPS,
        **{
            f"septal-{i}": (float(a), BASE.hd_adaptation)
            for i, a in enumerate(np.linspace(0, BASE.theta_hd, 8))
        },
    }
    lag = np.arange(-500, 501) / 1000
    for name, (alpha, adaptation) in settings.items():
        heading, phase, center, rates, post_rate = record(
            alpha, adaptation, True, seed, with_post_probe=True
        )
        angles, curves, width = tuning(heading, rates)
        spikes = (
            np.random.default_rng(seed).poisson(
                post_rate * SPIKE_MEAN_PER_BIN
            )
            > 0
        )
        keep = spikes & (abs(heading) < np.pi / 2)
        phase_fit = author_fit(heading[spikes], phase[spikes])
        fixed, _, fixed_center, firing = record(alpha, adaptation, False, seed)
        preferred = np.linspace(-np.pi, np.pi, 100, endpoint=False)
        # Rotational symmetry exposes all offsets in one simultaneous recording.
        cells = np.array(
            [
                np.argmin(abs(wrap(preferred - fixed[0] - off)))
                for off in np.arange(5) * 0.1 * np.pi
            ]
        )
        correlations = np.array([acg(firing[:, i]) for i in cells])
        tsi = [skipping(lag, ac) for ac in correlations]
        probe_ac = acg(firing[:, PROBE_INDEX])
        np.savez_compressed(
            out / f"{name}.npz",
            angle=angles,
            tuning=curves,
            width_deg=width,
            heading=heading,
            phase=phase[keep],
            occupied_ms=np.flatnonzero(spikes),
            spike_ms=np.flatnonzero(keep),
            spike_hd=heading[keep],
            internal=center,
            fixed_hd=fixed,
            fixed_internal=fixed_center,
            lag=lag,
            ac=probe_ac,
            offsets_deg=np.rad2deg(wrap(preferred[cells] - fixed[0])),
            skipping=tsi,
        )
        rows.append(
            (
                name,
                alpha,
                adaptation,
                width.mean(),
                skipping(lag, probe_ac),
                tsi[2],
                phase_fit["clcc"],
                phase_fit["slope_rad_per_rad"],
            )
        )
    # Fig. 5F repeats the offset experiment 20 times per cell class.
    for name in ("rhythmic", "skipping"):
        alpha, adaptation = GROUPS[name]
        index = []
        for trial in range(20):
            fixed, _, _, firing = record(alpha, adaptation, False, seed + trial)
            index.append([skipping(lag, acg(firing[:, i])) for i in cells])
        np.savez_compressed(
            out / f"{name}-offset-scan.npz", index=index, offsets_deg=np.arange(5) * 18
        )
    with (out / "cells.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "type",
                "septal_gain",
                "adaptation",
                "mean_4sigma_deg",
                "tsi",
                "tsi_at_36_deg",
                "clcc",
                "slope_rad_per_rad",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/hd"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    analyze(args.out, args.seed)
