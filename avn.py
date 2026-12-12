"""Reanalyze the Light 1 sessions in the six Figshare 22802861 archives."""

import argparse
import csv
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
from scipy.signal import correlate
from scipy.stats import mannwhitneyu, pearsonr


def autocorrelation(spikes, duration, dt):
    # The authors bin spikes at the nearest sample of the interpolated position clock.
    clock = np.arange(0, duration, dt)
    right = np.clip(np.searchsorted(clock, spikes, side="right"), 0, len(clock) - 1)
    left = np.maximum(right - 1, 0)
    bins = np.where(abs(clock[left] - spikes) < abs(clock[right] - spikes), left, right)
    counts = np.bincount(bins, minlength=len(clock)).astype(float)
    n = int(0.5 / dt)
    lags = np.arange(-n, n + 1) * dt
    ac = correlate(counts, counts, method="fft")
    ac = np.rint(ac[len(clock) - 1 - n : len(clock) + n])
    peak = ac[(lags >= 0.05) & (lags <= 0.25)].max()
    if peak <= 0:
        return lags, np.full_like(lags, np.nan)
    return lags, np.minimum(ac / peak, 1)


def skipping(lags, ac, *, specification="author"):
    """Fit Eq. 15 and evaluate Eq. 16 at one and two fitted periods."""
    if specification not in {"author", "paper"}:
        raise ValueError("Unknown Eq. 15 fit specification")
    gaussian_factor, width_limit, initial_width = (
        (2.0, 0.005, 0.0025) if specification == "paper" else (1.0, 0.05, 0.01)
    )

    def model(t, a, b, c, d, omega, tau, width):
        return (
            a * (1 + np.cos(omega * t)) + b * (1 + np.cos(0.5 * omega * t)) + c
        ) * np.exp(-np.abs(t) / tau) + d * np.exp(
            -(t**2) / (gaussian_factor * width**2)
        )

    if not np.isfinite(ac).all():
        return np.nan
    try:
        pars, _ = curve_fit(
            model,
            lags,
            ac,
            p0=[0.5, 0.5, 0.1, 0.1, 16 * np.pi, 0.01, initial_width],
            bounds=(
                [0, 0, 0, -1, 10 * np.pi, 0, 0],
                [1, 1, 1, 1, 18 * np.pi, 5, width_limit],
            ),
        )
    except (ValueError, RuntimeError):
        return np.nan
    period = 2 * np.pi / pars[4]
    first, second = model(np.array([period, 2 * period]), *pars)
    return (second - first) / max(first, second)


def cell_group(label):
    """Map the deposited phenotypes before comparing the three paper groups."""
    if "ThetaxHD" in label:
        return "skipping" if "skip" in label else "non-skipping"
    return "classic" if label.strip() == "HDC" else "other-label"


def analyze(folder, out):
    out.mkdir(parents=True, exist_ok=False)
    rows, examples, acs, failed = [], {}, [], []
    archives = sorted(folder.glob("DATA r*.zip"))
    if len(archives) != 6:
        raise ValueError("Expected all six DATA r*.zip files from Figshare 22802861")
    for path in archives:
        with ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith("_sdata.mat") or "__MACOSX" in name:
                    continue
                with h5py.File(BytesIO(z.read(name))) as f:
                    s = f["sdata"]
                    if "light1" not in s:
                        continue
                    t = s["light1/pot"][()].ravel()
                    dt = np.diff(t).mean()
                    for cell in sorted(s):
                        if (
                            Path(name).name.split("_")[0] not in cell
                            or "light1" not in s[cell]
                        ):
                            continue
                        g = s[cell]["light1"]
                        if not g["pval"][()].item() < 0.05:
                            continue
                        label = "".join(map(chr, g["thetacell_type"][()].ravel()))
                        group = cell_group(label)
                        width = g["tuning_width"][()].item()
                        spikes = g["spt"][()].ravel()
                        angles = g["sph"][()].ravel()
                        preferred = g["hd_mean"][()].item()
                        lag, ac = autocorrelation(spikes, t[-1], dt / 2)
                        tsi = skipping(lag, ac) if "ThetaxHD" in label else np.nan
                        offsets = np.abs((angles - preferred + 180) % 360 - 180)
                        bins = []
                        for start in (0, 20, 40, 60):
                            subset = spikes[(offsets > start) & (offsets <= start + 20)]
                            bins.append(
                                skipping(*autocorrelation(subset, t[-1], dt))
                                if group == "skipping" or "Strong ThetaxHD" in label
                                else np.nan
                            )
                        rows.append((cell, group, width, tsi, *bins))
                        if "ThetaxHD" in label and np.isfinite(tsi):
                            acs.append(
                                (tsi, np.interp(np.linspace(-0.49, 0.49, 99), lag, ac))
                            )
                        elif "ThetaxHD" in label:
                            failed.append(cell)
                        if group not in examples:
                            edges = np.linspace(0, 360, 61)
                            dwell = (
                                np.histogram(s["light1/poh"][()].ravel() % 360, edges)[
                                    0
                                ]
                                * dt
                            )
                            firing = np.histogram(angles % 360, edges)[0] / np.maximum(
                                dwell, dt
                            )
                            examples[group] = (edges[:-1] + 3, firing, lag, ac)
    with (out / "avn-cells.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cell",
                "group",
                "width_deg",
                "skipping_index",
                "0-20",
                "20-40",
                "40-60",
                "60-80",
            ]
        )
        w.writerows(rows)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 8})
    fig, ax = plt.subplots(2, 3, figsize=(8.27, 4.9), layout="constrained")
    groups = ["classic", "non-skipping", "skipping"]
    for group in groups:
        angle, rate, lag, ac = examples[group]
        ax[0, 0].plot(angle, rate / max(rate), label=group)
        ax[0, 1].plot(lag * 1000, ac)
    ax[0, 0].set(xlabel="Head direction (°)", ylabel="Normalized firing rate")
    ax[0, 0].legend()
    ax[0, 1].set(xlabel="Lag (ms)", ylabel="Autocorrelation")
    ordered = np.stack([v for _, v in sorted(acs, key=lambda x: -x[0])])
    ax[0, 2].imshow(
        gaussian_filter(ordered, 1), aspect="auto", extent=[-490, 490, len(acs), 0]
    )
    ax[0, 2].set(xlabel="Lag (ms)", ylabel="Theta-modulated cell")
    widths = [np.array([r[2] for r in rows if r[1] == g]) for g in groups]
    ax[1, 0].boxplot(widths, tick_labels=groups)
    ax[1, 0].set_ylabel("Tuning width (°)")
    xy = np.array([(r[2], r[3]) for r in rows if np.isfinite(r[3])])
    r, p = pearsonr(*xy.T)
    ax[1, 1].scatter(*xy.T, s=6)
    ax[1, 1].set(xlabel="Tuning width (°)", ylabel="Skipping index")
    for group in groups[1:]:
        values = np.array([row[4:] for row in rows if row[1] == group])
        ax[1, 2].plot([10, 30, 50, 70], np.nanmean(values, axis=0), "o-", label=group)
    ax[1, 2].set(xlabel="Heading offset (°)", ylabel="Skipping index")
    from plates import save

    save(fig, ax, out, "figure6")
    summary = {
        "n": len(xy),
        "r": float(r),
        "p": float(p),
        "counts": {
            g: sum(row[1] == g for row in rows)
            for g in sorted({row[1] for row in rows})
        },
        "failed_full_fits": failed,
        "pairwise_p": {
            f"{groups[i]} vs {groups[j]}": float(
                mannwhitneyu(widths[i], widths[j]).pvalue
            )
            for i, j in [(0, 1), (0, 2), (1, 2)]
        },
    }
    (out / "statistics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.archives, args.output)
