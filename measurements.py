"""Apply the authors' published analysis scripts to exported traces.

The original GC angle uses the peak forward projection in the animal's frame.
Distances for S3 are peak-to-trough excursions relative to the moving animal.
"""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def measure(folder):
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
        projection = gaussian_filter1d(front, 10)
        hi = find_peaks(projection)[0]
        lo = find_peaks(-projection)[0]
        count = max(0, min(len(hi), len(lo) - 1))
        peak_hd = find_peaks(
            gaussian_filter1d(trace["hd_rates"][take].max(axis=1), 10)
        )[0]
        gc = np.rad2deg(np.arctan2(left[hi[:count]], front[hi[:count]]))
        hd = np.rad2deg(gaussian_filter1d(relative, 10)[peak_hd])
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
        dist = gaussian_filter1d(reach, 10)
        return {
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
