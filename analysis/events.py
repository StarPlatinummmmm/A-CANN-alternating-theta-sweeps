"""Measure archived simulations on one absolute 100-ms clock with explicit missing events."""

import argparse
import csv
import gzip
import hashlib
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, periodogram
from scipy.spatial import ConvexHull

from analysis.measurements import TRACE_SIGMA_MS, measure
from analysis.paired_readouts import lattice_delta, polar

P = 100
NAN = np.nan


def continuous(phase, xy, ratio, geometry, first):
    """Anchor once at first active frame and then integrate shortest lattice increments."""
    anchor = (
        lattice_delta(phase[first : first + 1], xy[first : first + 1], ratio, geometry)[
            0
        ]
        / ratio
        + xy[first]
    )
    step = np.diff(phase[first:], axis=0)
    offsets = lattice_delta(step, np.zeros_like(step), ratio, geometry) / ratio
    return np.vstack([anchor, anchor + np.cumsum(offsets, axis=0)])


def duration(flags):
    return max((len(list(g)) for v, g in groupby(flags) if v), default=0) * P


def summarize(trace, info):
    conf = info["parameters"]
    xy, loc, hd, phase, rate, gc = (
        trace[k] for k in ("xy", "decoded", "heading", "phase", "hd_rates", "gc_peak")
    )
    n = len(xy)
    first = np.flatnonzero(gc > 0)[0]
    path = continuous(phase, xy, conf["ratio"], conf["geometry"], first)
    diff = np.linalg.norm(path - loc[first:], axis=1)
    start = ((n // 2 + P - 1) // P) * P
    end = (n // P) * P
    keep = slice(start, end)
    rel = loc - xy
    rad = np.linalg.norm(rel, axis=1)
    axis = trace.get("movement_heading", hd)
    forward = np.array([np.cos(axis), np.sin(axis)]).T
    front = np.sum(rel * forward, axis=1)
    smooth = gaussian_filter1d(front, TRACE_SIGMA_MS)
    peaks = find_peaks(smooth)[0]
    troughs = find_peaks(-smooth)[0]
    pop = rate.max(axis=1)
    filtered = gaussian_filter1d(pop, 20 if conf["fixed_travel_distance"] else 10)
    hdpeaks = find_peaks(filtered)[0]
    offsets = np.angle(np.exp(1j * (trace["internal_hd"] - hd)))
    rows = []
    for t in range(start, end, P):
        inside = peaks[(peaks >= t) & (peaks < t + P) & (front[peaks] > 0)]
        hp = hdpeaks[(hdpeaks >= t) & (hdpeaks < t + P)]
        h = int(hp[np.argmax(filtered[hp])]) if len(hp) else -1
        p = int(inside[np.argmax(smooth[inside])]) if len(inside) else -1
        j = np.searchsorted(troughs, p)
        lo = int(troughs[j - 1]) if p >= 0 and j else -1
        hi = int(troughs[j]) if p >= 0 and j < len(troughs) else -1
        valid = lo >= start and hi < end and hi > p >= 0 and gc[p] > 0
        delta = loc[p] - loc[lo] if valid else np.full(2, NAN)

        def angle(d, heading=axis[p]):
            return np.degrees(polar(d, heading)) if np.linalg.norm(d) > 1e-12 else NAN

        rows.append(
            {
                "start_ms": t,
                "hd_ms": h,
                "gc_ms": p,
                "trough_ms": lo,
                "next_trough_ms": hi,
                "positive_peaks": len(inside),
                "hd_peaks": len(hp),
                "valid": int(valid),
                "hd_deg": np.degrees(offsets[h]) if h >= 0 and pop[h] > 0 else NAN,
                "hd_rate": pop[h] if h >= 0 else NAN,
                "gc_rate": gc[p] if p >= 0 else NAN,
                "gc_deg": angle(rel[p]) if valid else NAN,
                "path_deg": angle(delta),
                "relative_chord_deg": angle(rel[p] - rel[lo]) if valid else NAN,
                "window_chord_deg": angle(loc[p] - loc[t]) if valid else NAN,
                "chord_length": np.linalg.norm(delta),
                "projection_rise": smooth[p] - smooth[lo] if valid else NAN,
                "animal_displacement": np.linalg.norm(xy[t + P - 1] - xy[t]),
            }
        )
    g = np.array([r["gc_deg"] for r in rows])
    h = np.array([r["hd_deg"] for r in rows])
    v = np.isfinite(g)
    pair = v & np.isfinite(h) & (g != 0) & (h != 0)
    adjacent = v[:-1] & v[1:] & (g[:-1] != 0) & (g[1:] != 0)
    rotation = np.unwrap(np.arctan2(rel[keep, 1], rel[keep, 0]))
    # Include the interval to the next window when it exists.
    cut = np.append(rotation[::P], rotation[-1])
    turns = np.diff(cut) / (2 * np.pi)
    frequency, power = periodogram(rel[keep], fs=1000, axis=0)
    power = power.sum(axis=1)

    def avg(a):
        return float(np.nanmean(a)) if np.isfinite(a).any() else NAN

    side = g * h > 0

    def coverage_at(frac):
        # Sensitivity to relative peak firing of each population in this run.
        return sum(
            r["valid"]
            and r["gc_rate"] >= frac * gc[keep].max()
            and r["hd_rate"] >= frac * pop[keep].max()
            for r in rows
        )

    area = (
        ConvexHull(loc[keep]).volume
        if np.linalg.matrix_rank(loc[keep] - loc[start]) == 2
        else 0.0
    )
    summary = {
        "windows": len(rows),
        "valid": int(v.sum()),
        "multiple": sum(r["positive_peaks"] > 1 for r in rows),
        "paired_hd_gc": int(pair.sum()),
        "same_side": int(sum(side & pair)),
        "adjacent": int(adjacent.sum()),
        "switches": int(sum((g[:-1] * g[1:] < 0) & adjacent)),
        "coverage_10pct": coverage_at(0.1),
        "coverage_50pct": coverage_at(0.5),
        "hd_deg": avg(abs(h)),
        "signed_hd_deg": avg(h),
        "gc_deg": avg(abs(g)),
        "path_deg": avg(abs(np.array([r["path_deg"] for r in rows]))),
        "relative_chord_deg": avg(
            abs(np.array([r["relative_chord_deg"] for r in rows]))
        ),
        "mean_chord": avg(np.array([r["chord_length"] for r in rows])),
        "hd_peak_min": pop[keep].min(),
        "hd_peak_mean": pop[keep].mean(),
        "gc_peak_min": gc[keep].min(),
        "gc_peak_mean": gc[keep].mean(),
        "radius": rad[keep].mean(),
        "net_turns": turns.sum(),
        "turns_per_window": turns.mean(),
        "longest_orbit_ms": max(duration(turns > 0.5), duration(turns < -0.5)),
        "observed_ms": end - start,
        "dominant_rel_hz": frequency[1 + np.argmax(power[1:])],
        "hull_area": area,
        "decoder_max": diff[start - first : end - first].max(),
        "decoder_image_frames": int(
            sum(diff[start - first : end - first] > np.pi / conf["ratio"])
        ),
        "norm_phase_span": np.ptp(rad[keep]) * conf["ratio"],
    }
    return rows, summary


def analyze(root, out, prefix):
    out.mkdir(parents=True, exist_ok=True)
    with (
        gzip.open(out / f"{prefix}-events.csv.gz", "wt", newline="") as events,
        (out / f"{prefix}-runs.csv").open("w", newline="") as runs,
    ):
        ew = rw = None
        for f in sorted(root.glob("*_seed*/summary.json")):
            if f.parent.name == "steady-exploration_seed0":
                continue
            info = json.loads(f.read_text())
            path = f.with_name("traces.npz")
            with np.load(path) as tr:
                rows, summary = summarize(tr, info)
            key = {"protocol": info["protocol"], "seed": info["seed"]}
            run = dict(
                **key,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                parameters=json.dumps(info["parameters"], sort_keys=True),
                law=json.dumps(info.get("input_law", {}), sort_keys=True),
                **summary,
                **measure(f.parent),
            )
            if ew is None:
                ew = csv.DictWriter(
                    events, fieldnames=[*key, *rows[0]], lineterminator="\n"
                )
                rw = csv.DictWriter(runs, fieldnames=run, lineterminator="\n")
                ew.writeheader()
                rw.writeheader()
            ew.writerows(dict(**key, **r) for r in rows)
            rw.writerow(run)
        if ew is None:
            raise ValueError("No simulation archives")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix", required=True)
    a = p.parse_args()
    analyze(a.root, a.out, a.prefix)
