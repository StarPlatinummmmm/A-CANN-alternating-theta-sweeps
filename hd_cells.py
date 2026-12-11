"""Single-cell HD protocols for Figs. 5 and 7, using the author's 100-cell ring."""

import argparse
import csv
from pathlib import Path

import brainpy.math as bm
import numpy as np
from scipy.optimize import curve_fit, minimize_scalar
from scipy.signal import correlate

from avn import skipping
from simulation import PaperHD

GROUPS = {
    "classic": (0.0, 20.0),
    "rhythmic": (2.5, 0.0),
    "skipping": (0.28, 20.0),
    "classic-width-control": (0.0, 0.0),
}
wrap = lambda x: np.angle(np.exp(1j * x))


def record(alpha, adaptation, rotating, seed):
    # Notebook HDcell_autocorrelation_precession uses ten revolutions, 180°/s,
    # multiplicative angular-velocity noise and a 100 ms theta period.
    rng = np.random.default_rng(seed)
    bm.random.seed(seed)
    bm.set_dt(1.0)
    steps = np.arange(20000 if rotating else 4000)
    heading = (
        wrap(-np.pi + np.cumsum(np.pi / 1000 * (1 + rng.standard_normal(len(steps)))))
        if rotating
        else np.full(len(steps), -0.08 * np.pi)
    )
    phase = 2 * np.pi * (steps % 100) / 100
    hd = PaperHD(
        num=100,
        tau=10,
        tau_v=100,
        a=0.5,
        A=3,
        k=0.2,
        J0=0.8 / (np.sqrt(2 * np.pi) * 0.5),
        adaptation_strength=adaptation,
        noise_strength=0.1,
    )

    def step(i, angle, modulation):
        hd.step_run(i, angle, modulation)
        return hd.center.value[0], hd.r.value

    center, rates = bm.for_loop(step, (steps, heading, 1 + alpha * np.cos(phase)))
    return heading, phase, np.asarray(center), np.asarray(rates)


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


def phase_slope(angle, phase):
    # Kempter circular-linear regression. Search ±2 cycles/radian and use the
    # best local maximum before calculating circular correlation.
    def loss(s):
        return -abs(np.exp(1j * (phase - s * angle)).mean())

    slopes = np.linspace(-4 * np.pi, 4 * np.pi, 101)
    best = slopes[np.argmin([loss(s) for s in slopes])]
    dx = slopes[1] - slopes[0]
    s = minimize_scalar(loss, bounds=(best - dx, best + dx), method="bounded").x
    pred = abs(s) * angle

    def centered(x):
        return np.sin(x - np.angle(np.exp(1j * x).mean()))

    a, b = centered(pred), centered(phase)
    return s, np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b))


def analyze(out, seed=0):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    settings = {
        **GROUPS,
        **{
            f"septal-{i}": (float(a), 20.0)
            for i, a in enumerate(np.linspace(0, 0.28, 8))
        },
    }
    lag = np.arange(-500, 501) / 1000
    for name, (alpha, adaptation) in settings.items():
        heading, phase, center, rates = record(alpha, adaptation, True, seed)
        angles, curves, width = tuning(heading, rates)
        spikes = np.random.default_rng(seed).poisson(rates[:, 50] * 2) > 0
        keep = spikes & (abs(heading) < np.pi / 2)
        slope, clcc = phase_slope(heading[keep], phase[keep])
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
        probe_ac = acg(firing[:, 50])
        np.savez_compressed(
            out / f"{name}.npz",
            angle=angles,
            tuning=curves,
            width_deg=width,
            heading=heading,
            phase=phase[keep],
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
                clcc,
                slope,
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
        writer = csv.writer(stream)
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
