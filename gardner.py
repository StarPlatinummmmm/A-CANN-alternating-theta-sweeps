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


def log_likelihood(observation, expected):
    rates = expected.reshape(-1, expected.shape[-1])
    # Most 5 ms bins contain spikes from only a few cells.
    return (csr_matrix(observation) @ np.log(rates).T - rates.sum(axis=1)).reshape(
        len(observation), *expected.shape[:2]
    )


def posterior_pair(log_l, valid, sigma):
    """Forward filter and fixed-interval smoother, reset at each segment."""
    norm = gaussian_filter(valid.astype(float), sigma, mode="constant")
    norm = np.maximum(norm, 1e-12)
    prior = valid.astype(float) / valid.sum()
    predicted = np.empty_like(log_l)
    filtered = np.empty_like(log_l)
    for i, likelihood in enumerate(log_l):
        predicted[i] = valid * gaussian_filter(prior / norm, sigma, mode="constant")
        prior = predicted[i] * np.exp(likelihood - likelihood[valid].max())
        prior /= prior.sum()
        filtered[i] = prior
    smooth = filtered.copy()
    for i in range(len(smooth) - 2, -1, -1):
        ratio = smooth[i + 1] / np.maximum(predicted[i + 1], 1e-30)
        smooth[i] *= gaussian_filter(ratio, sigma, mode="constant") / norm
        smooth[i] /= smooth[i].sum()
    return filtered, smooth


def smooth_posterior(observation, expected, valid, sigma):
    return posterior_pair(log_likelihood(observation, expected), valid, sigma)[1]


def recording(raw, session):
    """Split tracking first so interpolation and speed never cross a test boundary."""
    _, start, stop, _ = session
    with np.load(io.BytesIO(raw), allow_pickle=True) as source:
        track = source["t"]
        take = (track >= start) & (track < stop)
        t = track[take]
        pos = np.column_stack([source[k][take] * 100 for k in ("x", "y")])
        modules = [source[k].item() for k in source.files if k.startswith("spikes_mod")]
    if not np.allclose(np.diff(t), 2 * DT, rtol=0, atol=1e-7):
        raise ValueError("Expected continuous 100 Hz open-field tracking")
    cells = [np.asarray(s) for module in modules for s in module.values()]
    times, xy, speed, counts, folds = [], [], [], [], []
    offset = 0
    for indices in np.array_split(np.arange(len(t)), 5):
        native = t[indices]
        steps = np.arange(2 * len(indices) - 1) * 0.5
        clock = native[0] + steps * (2 * DT)
        coordinates = pos[indices]
        v = np.linalg.norm(np.diff(coordinates, axis=0), axis=1) / np.diff(native)
        grid = np.arange(len(indices))
        xy.append(
            np.column_stack([np.interp(steps, grid, col) for col in coordinates.T])
        )
        speed.append(np.interp(steps, grid, np.r_[v[0], v]))
        times.append(clock)
        spikes = np.zeros((len(clock), len(cells)), dtype=np.uint16)
        for i, events in enumerate(cells):
            keep = (events >= max(start, clock[0] - DT / 2)) & (
                events < min(stop, clock[-1] + DT / 2)
            )
            bins = np.floor((events[keep] - clock[0]) / DT + 0.5).astype(int)
            bins = bins[(bins >= 0) & (bins < len(clock))]
            spikes[:, i] = np.bincount(bins, minlength=len(clock))
        counts.append(spikes)
        folds.append(slice(offset, offset + len(clock)))
        offset += len(clock)
    return (
        np.concatenate(times),
        np.concatenate(xy),
        np.concatenate(speed),
        np.concatenate(counts),
        folds,
        [len(m) for m in modules],
    )


def fit_fold(xy, speed, counts, test, times):
    train = np.ones(len(xy), dtype=bool)
    train[test] = False
    # Only physically adjacent training samples contribute to the movement variance.
    adjacent = train[1:] & train[:-1] & np.isclose(np.diff(times), DT)
    variance = np.var(np.diff(xy[:, 0])[adjacent], ddof=1) / DT
    origin = xy[train].min(axis=0)
    shifted = xy - origin
    shape = tuple((shifted[train].max(axis=0) / BIN_CM).astype(int) + 1)
    encoding = train & (speed > 4)
    expected, valid = fit_rates(shifted, counts, encoding, shape)
    return expected, valid, origin, variance, int(encoding.sum())


def intervals(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [
        (int(a), int(b))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
        if b - a > 400
    ]


def map_positions(posterior, origin):
    shape = posterior.shape[1:]
    maxima = np.argmax(posterior.reshape(len(posterior), -1), axis=1)
    return origin + (np.column_stack(np.unravel_index(maxima, shape)) + 0.5) * BIN_CM


def decode(raw, session, rng):
    times, xy, speed, counts, folds, modules = recording(raw, session)
    candidates = [
        (i, slice(test.start + a, test.start + b))
        for i, test in enumerate(folds)
        for a, b in intervals(speed[test] > session[3])
    ]
    picks = sorted(rng.choice(len(candidates), 5, replace=False))
    examples = []
    active_fold = None
    for index in picks:
        fold, segment = candidates[index]
        if fold != active_fold:
            rates, valid, origin, variance, _ = fit_fold(
                xy, speed, counts, folds[fold], times
            )
            sigma = np.sqrt(10 * np.sqrt(variance)) / BIN_CM
            active_fold = fold
        posterior = smooth_posterior(counts[segment], rates, valid, sigma)
        # Keep both example arrays in the same local, centimetre coordinate system.
        examples.append(
            (
                fold,
                times[segment],
                xy[segment] - origin,
                map_positions(posterior, np.zeros(2)),
            )
        )
    return sum(modules), examples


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
