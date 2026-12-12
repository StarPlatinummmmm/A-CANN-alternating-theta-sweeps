"""Apply the authors' published analysis scripts to exported traces.

The original GC angle uses the peak forward projection in the animal's frame.
Distances for S3 are peak-to-trough excursions relative to the moving animal.
"""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from analysis.cycle_readouts import common_events


# Gaussian widths (1-ms samples) in the authors' straight and speed readouts.
TRACE_SIGMA_MS = 10
SPEED_RATE_SIGMA_MS = 20


def source_measure(folder):
    info = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "traces.npz") as trace:
        take = slice(len(trace["xy"]) // 2, None)
        xy = trace["xy"][take]
        loc = trace["decoded"][take]
        delta = loc - xy
        psi = trace["heading"][take]
        relative = np.angle(np.exp(1j * (trace["internal_hd"][take] - psi)))
        front = delta[:, 0] * np.cos(psi) + delta[:, 1] * np.sin(psi)
        left = -delta[:, 0] * np.sin(psi) + delta[:, 1] * np.cos(psi)
        reach = np.linalg.norm(delta, axis=1)
        projection = gaussian_filter1d(front, TRACE_SIGMA_MS)
        hi = find_peaks(projection)[0]
        lo = find_peaks(-projection)[0]
        count = max(0, min(len(hi), len(lo) - 1))
        peak_hd = find_peaks(
            gaussian_filter1d(
                trace["hd_rates"][take].max(axis=1),
                SPEED_RATE_SIGMA_MS
                if info["parameters"].get("fixed_travel_distance")
                else TRACE_SIGMA_MS,
            )
        )[0]
        gc = np.rad2deg(np.arctan2(left[hi[:count]], front[hi[:count]]))
        hd = np.rad2deg(gaussian_filter1d(relative, TRACE_SIGMA_MS)[peak_hd])
        d = np.diff(gc)
        if len(d) > 1:
            denom = 2 * np.maximum(abs(d[:-1]), abs(d[1:]))
            alternation = np.nanmean(
                np.divide(
                    abs(np.diff(d)),
                    denom,
                    out=np.full_like(denom, np.nan),
                    where=denom > 0,
                )
            )
        else:
            alternation = np.nan
        ratio = info["parameters"]["ratio"]
        animal_phase = xy * ratio
        if info["parameters"]["geometry"] == "hex":
            animal_phase = (
                animal_phase @ np.array([[1, -1 / np.sqrt(3)], [0, 2 / np.sqrt(3)]]).T
            )
        phase_error = np.angle(np.exp(1j * (trace["phase"][take] - animal_phase)))
        dist = gaussian_filter1d(reach, TRACE_SIGMA_MS)
        # Independent of the rate-peak estimator: extent of the HD trajectory
        # and per-cycle extremes identify missed sweeps when HD firing is minimal.
        degrees = np.rad2deg(relative)
        # RMS offset for a spike sampled from the HD population: an instant
        # contributes in proportion to its summed rate. This also reports
        # excursions between rate peaks without counting silent frames equally.
        total_hd_rate = trace["hd_rates"][take].sum(axis=1)
        weighted_rms = np.sqrt(np.average(degrees**2, weights=total_hd_rate))
        return {
            "hd_half_range_deg": float(np.ptp(degrees) / 2),
            "hd_rate_weighted_rms_deg": float(weighted_rms),
            "hd_rms_deg": float(np.sqrt(np.mean(degrees**2))),
            "published_hd_deg": float(abs(hd).mean()) if hd.size else np.nan,
            "published_gc_deg": float(abs(gc).mean()) if gc.size else np.nan,
            "published_angle_variance": float(abs(gc).var()) if gc.size else np.nan,
            "published_alternation": float(alternation),
            "published_reach": float(dist[hi].mean() - dist[lo].mean())
            if hi.size and lo.size
            else np.nan,
            "excursion_phase": float(np.ptp(np.linalg.norm(phase_error, axis=1))),
            "excursion_physical": float(np.ptp(reach)),
        }


# Historical import used by the published estimator and archived audit scripts.
measure = source_measure


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from analysis.cycle_readouts import write_events

    parser = argparse.ArgumentParser(description="Inspect the cycle definition and denominators of one saved run.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--readout", choices=("common", "legacy-window", "source-peaks"), default="common")
    parser.add_argument("--events-out", type=Path, help="Write the common per-cycle rows to a separate CSV.")
    args = parser.parse_args()
    if args.events_out and args.readout != "common":
        parser.error("--events-out requires --readout common")
    if args.readout == "common":
        result = common_events(args.folder)
        if args.events_out:
            write_events([result], args.events_out)
        report = result.report()
    elif args.readout == "legacy-window":
        report = {"readout": args.readout, **json.loads((args.folder / "summary.json").read_text())["metrics"]}
    else:
        report = {"readout": args.readout, **source_measure(args.folder)}
    print(json.dumps({k: None if isinstance(v, float) and not np.isfinite(v) else v
                      for k, v in report.items()}, indent=2, allow_nan=False))
