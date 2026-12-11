"""Compare a fresh straight run with the archived authors' run on the common clock."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

REFERENCE = Path(__file__).parent / "validation/author-straight-seed0.npz"


def discrepancy(a, b):
    delta = np.abs(np.angle(np.exp(1j * (a - b))))
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite trajectory in comparison")
    return {"mean": float(delta.mean()), "maximum": float(delta.max())}


def compare(current, reference):
    with np.load(reference) as old, np.load(current) as new:
        n = len(old["center_HD"])
        if len(new["internal_hd"]) < n:
            raise ValueError("Incomplete straight trajectory")
        # The published script truncates N*pi/speed to 3999 samples in float32.
        sl = slice(n // 2, n)
        wrap = lambda x: np.angle(np.exp(1j * x))
        dg = wrap(new["decoded"][sl] - new["xy"][sl])
        front = (dg[:, 0] + dg[:, 1]) / np.sqrt(2)
        right = (dg[:, 0] - dg[:, 1]) / np.sqrt(2)
        projection = gaussian_filter1d(front, 10)
        peaks = find_peaks(projection)[0]
        count = len(find_peaks(-projection)[0]) - 1
        grid = np.arctan(right[peaks[:count]] / front[peaks[:count]])
        head = gaussian_filter1d(wrap(new["internal_hd"][sl] - new["heading"][sl]), 10)
        hp = find_peaks(gaussian_filter1d(new["hd_rates"][sl].max(axis=1), 10))[0]

        def angles(h, g):
            return {
                "HD_deg": float(np.degrees(abs(h).mean())),
                "GC_deg": float(np.degrees(abs(g).mean())),
            }

        report = {
            "samples": n,
            "HD_rad": discrepancy(new["internal_hd"][:n], old["center_HD"].ravel()),
            "GC_phase_rad": discrepancy(new["phase"][:n], old["center_grid"]),
            "paper_deg": {"HD_deg": 17.0, "GC_deg": 24.6},
            "original_estimator_on_author": angles(
                old["hd_sweep_angle"], old["gc_sweep_angle"]
            ),
            "original_estimator_on_canns": angles(head[hp], grid),
        }
        # The ring and torus are periodic: a wrap at ±π is not a displacement.
        if report["HD_rad"]["mean"] > 0.001 or report["GC_phase_rad"]["mean"] > 0.01:
            raise AssertionError(report)
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    args = p.parse_args()
    print(json.dumps(compare(args.traces, args.reference), indent=2))
