"""Compare a fresh straight run with the archived authors' run on the common clock."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

REFERENCE = Path(__file__).parent / "reference/author-straight-seed0.npz"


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

        rates = new["hd_rates"]
        angles_hd = np.linspace(-np.pi, np.pi, rates.shape[1], endpoint=False)
        reconstructed = np.angle(rates @ np.exp(1j * angles_hd))
        same_frame = discrepancy(new["internal_hd"][1:], reconstructed[1:])
        if same_frame["maximum"] > 1e-4:
            raise AssertionError(f"HD rates and decoded centers disagree: {same_frame}")
        report = {
            "HD_same_frame_rad": same_frame,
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


def check_grid_clock(condition):
    """Re-decode two theta periods from all grid rates on the configured torus."""
    from simulation import THETA_PERIOD_MS, run

    trial = run(condition, steps=2 * THETA_PERIOD_MS, record_grid=True)
    rates = trial["grid_rates"]
    maxima = rates.max(axis=1)
    np.testing.assert_array_equal(maxima, trial["gc_peak"])
    # get_unique_activity_bump retains cells above 10% of each frame's peak.
    active = np.where(rates > 0.1 * maxima[:, None], rates, 0)
    side = int(np.sqrt(rates.shape[1]))
    bins = np.linspace(-np.pi, np.pi, side, endpoint=False)
    grid = np.stack(np.meshgrid(bins, bins), axis=-1).reshape(-1, 2)
    phase = np.angle(active @ np.exp(1j * grid))
    basis = (
        np.eye(2)
        if condition.geometry == "square"
        else np.array([[1, 0.5], [0, np.sqrt(3) / 2]])
    )
    target_phase = trial["xy"] @ np.linalg.inv(basis).T * condition.ratio
    nearest_period = np.rint((target_phase - phase) / (2 * np.pi))
    # On an oblique lattice the nearest physical image may occupy a neighboring tile.
    neighbors = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1]), axis=-1).reshape(-1, 2)
    images = phase[:, None, :] + 2 * np.pi * (nearest_period[:, None, :] + neighbors)
    candidates = images @ basis.T / condition.ratio
    closest = np.linalg.norm(candidates - trial["xy"][:, None, :], axis=-1).argmin(
        axis=1
    )
    location = candidates[np.arange(len(rates)), closest]
    # The all-zero initial frame has no unique nearest population center.
    valid = maxima > 0
    phase_error = discrepancy(phase[valid], trial["phase"][valid])
    position_error = float(np.max(np.abs(location[valid] - trial["decoded"][valid])))
    if max(phase_error["maximum"], position_error) > 1e-4:
        raise AssertionError((phase_error, position_error))
    return dict(
        frames=len(rates),
        active_frames=int(valid.sum()),
        phase_max_rad=phase_error["maximum"],
        position_max=position_error,
        peak_rate_max_error=0.0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "traces",
        type=Path,
        nargs="?",
        default=Path("results/author-straight_seed0/traces.npz"),
        help="Archived-parameter author-straight trajectory for regression",
    )
    p.add_argument("--reference", type=Path, default=REFERENCE)
    args = p.parse_args()
    from sweeps import BASE, AUTHOR_STRAIGHT

    report = compare(args.traces, args.reference)
    report["GC_same_frame"] = {
        "shared": check_grid_clock(BASE),
        "author": check_grid_clock(AUTHOR_STRAIGHT),
    }
    print(json.dumps(report, indent=2))
