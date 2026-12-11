"""Five-fold held-out position decoding for Figure S6, starting at Gardner's public spike times."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter
from scipy.sparse import csr_matrix

# Figshare file 35078602. Module counts identify the two recordings used in the paper.
SESSIONS = [("rat_q", 27826, 31223, 30), ("rat_r_day2", 10617, 13004, 24)]
BIN_CM = 4.0
DT = 0.005


def fit_rates(xy, spikes, selected, shape):
    # Evaluate the 3 cm Gaussian KDE at bin centers using continuous recorded
    # positions. K(x,z) factors over x/y, and spike trains are sparse.
    centers = [(np.arange(n, dtype=np.float32) + 0.5) * BIN_CM for n in shape]
    bins = np.floor(xy[selected] / BIN_CM).astype(int)
    occupancy_hist = np.bincount(
        np.ravel_multi_index(bins.T, shape), minlength=np.prod(shape)
    ).reshape(shape)
    valid = binary_fill_holes(binary_closing(occupancy_hist > 0))
    mass = np.zeros(np.prod(shape))
    events = np.zeros((spikes.shape[1], mass.size))
    idx = np.flatnonzero(selected)
    for first in range(0, len(idx), 2048):
        block = idx[first : first + 2048]
        pos = xy[block].astype(np.float32)
        kx = np.exp(-0.5 * ((pos[:, 0, None] - centers[0]) / 3.0) ** 2)
        ky = np.exp(-0.5 * ((pos[:, 1, None] - centers[1]) / 3.0) ** 2)
        kernel = (kx[:, :, None] * ky[:, None, :]).reshape(len(block), -1)
        mass += kernel.sum(axis=0, dtype=float)
        # The sorted-spikes KDE estimates the mean of a binary indicator per bin.
        events += csr_matrix((spikes[block] > 0).astype(np.float32)).T @ kernel
    expected = (events / np.maximum(mass, 1e-12)).T.reshape((*shape, spikes.shape[1]))
    return np.maximum(expected, 1e-12), valid


def smooth_posterior(observation, expected, valid, sigma):
    # Gaussian random walk, normalized per source bin at the arena boundary.
    norm = gaussian_filter(valid.astype(float), sigma, mode="constant")
    prior = valid.astype(float) / valid.sum()
    log_rates = np.log(expected)
    predicted = []
    filtered = []
    for counts in observation:
        log_l = np.tensordot(log_rates, counts, axes=1) - expected.sum(axis=-1)
        prediction = valid * gaussian_filter(
            prior / np.maximum(norm, 1e-12), sigma, mode="constant"
        )
        prior = prediction * np.exp(log_l - log_l[valid].max())
        prior /= prior.sum()
        predicted.append(prediction)
        filtered.append(prior)
    smooth = np.asarray(filtered)
    for i in range(len(smooth) - 2, -1, -1):
        ratio = smooth[i + 1] / np.maximum(predicted[i + 1], 1e-30)
        smooth[i] *= gaussian_filter(ratio, sigma, mode="constant") / np.maximum(
            norm, 1e-12
        )
        smooth[i] /= smooth[i].sum()
    return smooth


def decode(raw, session, rng):
    _rat, start, stop, threshold = session
    source = np.load(io.BytesIO(raw), allow_pickle=True)
    take = (source["t"] >= start) & (source["t"] < stop)
    t = source["t"][take]
    times = np.arange(t[0], t[-1], DT)
    xy = np.stack(
        [np.interp(times, t, source[k][take]) * 100 for k in ["x", "y"]], axis=1
    )
    xy -= xy.min(axis=0)
    step_speed = (
        100
        * np.hypot(np.diff(source["x"][take]), np.diff(source["y"][take]))
        / np.diff(t)
    )
    speed = np.interp(times, t, np.r_[step_speed[0], step_speed])
    cells = [
        s
        for k in source.files
        if k.startswith("spikes_mod")
        for s in source[k].item().values()
    ]
    counts = np.zeros((len(times), len(cells)), dtype=np.uint16)
    for i, s in enumerate(cells):
        idx = np.rint((np.asarray(s) - times[0]) / DT).astype(int)
        counts[:, i] = np.bincount(
            idx[(idx >= 0) & (idx < len(times))], minlength=len(times)
        )
    shape = tuple((xy.max(axis=0) / BIN_CM).astype(int) + 1)
    # Author notebook: RandomWalk(movement_var=10*sqrt(estimate_movement_var(...)[0,0])).
    variance_per_second = np.var(np.diff(xy[:, 0]), ddof=1) / DT
    sigma = np.sqrt(10 * np.sqrt(variance_per_second)) / BIN_CM
    examples = []
    folds = np.array_split(np.arange(len(times)), 5)
    candidates = []
    for fold, test in enumerate(folds):
        active = speed[test] > threshold
        edges = np.diff(np.r_[False, active, False].astype(int))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if b - a > 400:
                candidates.append((fold, a, b))
    picks = sorted(rng.choice(len(candidates), 5, replace=False))
    active_fold = None
    for index in picks:
        fold, a, b = candidates[index]
        test = folds[fold]
        if fold != active_fold:
            train = speed > 4
            train[test] = False
            rates, valid = fit_rates(xy, counts, train, shape)
            active_fold = fold
        segment = test[a:b]
        posterior = smooth_posterior(counts[segment], rates, valid, sigma)
        maxima = np.argmax(posterior.reshape(len(segment), -1), axis=1)
        decoded = (np.array(np.unravel_index(maxima, shape)).T + 0.5) * BIN_CM
        examples.append((fold, times[segment], xy[segment], decoded))
    return len(cells), examples


def main(archive, out, seed):
    if (
        hashlib.file_digest(archive.open("rb"), "md5").hexdigest()
        != "379bfdca61cd54d5f58cab9d3ba477de"
    ):
        raise ValueError("Expected Gardner Figshare file 35078602")
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    report = {}
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8})
    fig, ax = plt.subplots(
        2, 5, figsize=(8.27, 3.4), layout="constrained", squeeze=False
    )
    with ZipFile(archive) as z:
        for row, session in enumerate(SESSIONS):
            rat = session[0]
            (name,) = [n for n in z.namelist() if f"/{rat}_grid" in n]
            n_cells, examples = decode(z.read(name), session, rng)
            report[rat] = {
                "cells": n_cells,
                "folds_with_fast_runs": [e[0] for e in examples],
            }
            for panel in ax[row]:
                panel.set_axis_off()
            for example, (fold, t, xy, decoded) in enumerate(examples):
                np.savez_compressed(
                    out / f"{rat}-run{example}.npz",
                    time=t,
                    animal_cm=xy,
                    decoded_cm=decoded,
                )
                panel = ax[row, example]
                panel.plot(*xy.T, color=".5", lw=1)
                panel.plot(*decoded.T, color="#166aa2", lw=0.8)
                panel.set_aspect("equal")
                panel.set_title(f"{rat}, fold {fold + 1}", fontsize=8)
    from plates import save

    save(fig, ax, out, "S6")
    (out / "sessions.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    main(a.archive, a.output, a.seed)
