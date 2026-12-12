"""Evaluate every eligible held-out Gardner run and its radial excursions."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import platform
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from gardner import (
    BIN_CM,
    DT,
    SESSIONS,
    fit_fold,
    intervals,
    log_likelihood,
    map_positions,
    posterior_pair,
    recording,
)

MD5 = "379bfdca61cd54d5f58cab9d3ba477de"


def write_rows(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def excursions(path, animal):
    """Interior radial maxima with flanking troughs, measured on the raw MAP path."""
    distance = np.linalg.norm(path - animal, axis=1)
    peaks, _ = find_peaks(distance, prominence=8, distance=12)
    troughs = [a + np.argmin(distance[a : b + 1]) for a, b in itertools.pairwise(peaks)]
    for left, peak, right in zip(troughs, peaks[1:-1], troughs[1:]):
        # A prominence base can lie beyond another peak. Require local amplitude too.
        if min(distance[peak] - distance[left], distance[peak] - distance[right]) < 8:
            continue
        for leg, a, b in [("out", left, peak), ("return", peak, right)]:
            steps = np.linalg.norm(np.diff(path[a : b + 1], axis=0), axis=1)
            length = steps.sum()
            yield {
                "peak_bin": int(peak),
                "leg": leg,
                "start_bin": int(a),
                "end_bin": int(b),
                "radial_change_cm": float(abs(distance[b] - distance[a])),
                "duration_ms": float((b - a) * DT * 1000),
                "path_cm": float(length),
                "largest_step_cm": float(steps.max()),
                "largest_step_share": float(steps.max() / length) if length else None,
                "moving_steps": int(np.count_nonzero(steps)),
            }


def score(key, path, animal, fields, leg_rows):
    error = np.linalg.norm(path - animal, axis=1)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    legs = list(excursions(path, animal))
    leg_rows.extend(dict(**fields, trajectory=key, **row) for row in legs)
    return dict(
        **fields,
        trajectory=key,
        bins=len(path),
        sum_error_cm=float(error.sum()),
        median_error_cm=float(np.median(error)),
        stationary_steps=int((steps == 0).sum()),
        gt_diagonal_steps=int((steps > BIN_CM * np.sqrt(2) + 1e-8).sum()),
        excursion_pairs=len(legs) // 2,
    )


def aggregate(results, legs):
    groups = {}
    leg_groups = {}

    def group(row):
        return tuple(row[k] for k in ("rat", "speed_rule", "prior_scale", "posterior"))

    for row in results:
        groups.setdefault(group(row), []).append(row)
    for row in legs:
        leg_groups.setdefault((*group(row), row["leg"]), []).append(row)
    summary = []
    for key, rows in groups.items():
        bins = sum(r["bins"] for r in rows)
        unit = dict(zip(("rat", "speed_rule", "prior_scale", "posterior"), key))
        unit.update(
            segments=len(rows),
            folds=len({r["fold"] for r in rows}),
            bins=bins,
            mean_position_error_cm=sum(r["sum_error_cm"] for r in rows) / bins,
            stationary_step_fraction=sum(r["stationary_steps"] for r in rows)
            / (bins - len(rows)),
            gt_diagonal_step_fraction=sum(r["gt_diagonal_steps"] for r in rows)
            / (bins - len(rows)),
            excursion_pairs=sum(r["excursion_pairs"] for r in rows),
            segments_with_pairs=sum(r["excursion_pairs"] > 0 for r in rows),
        )
        for leg in ("out", "return"):
            subset = leg_groups.get((*key, leg), [])
            shares = [r["largest_step_share"] for r in subset if r["moving_steps"]]
            unit[leg + "_stationary_legs"] = len(subset) - len(shares)
            unit[leg + "_median_largest_step_share"] = (
                np.median(shares) if shares else None
            )
            unit[leg + "_one_step_legs"] = sum(r["moving_steps"] == 1 for r in subset)
            unit[leg + "_median_ms"] = (
                np.median([r["duration_ms"] for r in subset]) if subset else None
            )
        summary.append(unit)
    return summary


def decoded_paths(ll, valid, origin, variance, rule):
    # Uniform independent prior in every bin, followed by the random-walk controls.
    yield "independent", 0, map_positions(np.where(valid, ll, -np.inf), origin)
    scales = (10, 30) if rule == "slow6to10" else (5, 10, 20)
    for scale in scales:
        sigma = np.sqrt(scale * np.sqrt(variance)) / BIN_CM
        filtered, smoothed = posterior_pair(ll, valid, sigma)
        yield "causal", scale, map_positions(filtered, origin)
        yield "bidirectional", scale, map_positions(smoothed, origin)


def run(archive, output, sources):
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != MD5:
            raise ValueError("Gardner archive checksum mismatch")
    output.mkdir(parents=True, exist_ok=False)
    coverage, fits, scores, legs = [], [], [], []
    manifest = {
        "archive_md5": MD5,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sources_sha256": {},
        "sessions": {},
    }
    for name in ("statespacedecoder_cv.py", "gardner_utils.py"):
        manifest["sources_sha256"][name] = hashlib.sha256(
            (sources / name).read_bytes()
        ).hexdigest()
    with ZipFile(archive) as z:
        for session in SESSIONS:
            rat, start, stop, main_threshold = session
            (name,) = [n for n in z.namelist() if f"/{rat}_grid" in n]
            times, xy, speed, counts, folds, modules = recording(z.read(name), session)
            manifest["sessions"][rat] = {
                "member": name,
                "open_field_s": [start, stop],
                "native_frames": (stop - start) * 100,
                "module_cells": modules,
                "analyzed_bins": len(times),
                "main_speed_gt_cm_s": main_threshold,
            }
            traces = {}
            for i, test in enumerate(folds, 1):
                print(f"{rat} fold {i}/5", flush=True)
                rates, valid, origin, variance, n_fit = fit_fold(
                    xy, speed, counts, test, times
                )
                fits.append(
                    {
                        "rat": rat,
                        "fold": i,
                        "test_first_s": times[test.start],
                        "test_last_s": times[test.stop - 1],
                        "test_bins": test.stop - test.start,
                        "train_bins": len(times) - (test.stop - test.start),
                        "encoding_bins": n_fit,
                        "x_origin_cm": origin[0],
                        "y_origin_cm": origin[1],
                        "x_bins": valid.shape[0],
                        "y_bins": valid.shape[1],
                        "valid_bins": int(valid.sum()),
                        "training_var_x_cm2_s": variance,
                        "sigma_cm_scale10": np.sqrt(10 * np.sqrt(variance)),
                    }
                )
                v = speed[test]
                slow = gaussian_filter1d(v, 50)
                rules = {f"gt{threshold}": v > threshold for threshold in (20, 24, 30)}
                rules["slow6to10"] = (slow > 6) & (slow < 10)
                for rule, mask in rules.items():
                    runs = intervals(mask)
                    selected = sum(b - a for a, b in runs)
                    coverage.append(
                        {
                            "rat": rat,
                            "fold": i,
                            "speed_rule": rule,
                            "test_bins": len(v),
                            "speed_mask_bins": int(mask.sum()),
                            "eligible_segments": len(runs),
                            "eligible_bins": selected,
                            "eligible_seconds": selected * DT,
                            "fraction_test": selected / len(v),
                        }
                    )
                    for j, (a, b) in enumerate(runs, 1):
                        seg = slice(test.start + a, test.start + b)
                        base = f"f{i}_{rule}_{j}"
                        animal = xy[seg]
                        traces[base + "_time"] = times[seg]
                        traces[base + "_animal"] = animal
                        fields = {
                            "rat": rat,
                            "fold": i,
                            "speed_rule": rule,
                            "segment": j,
                            "start_s": times[seg.start],
                            "last_s": times[seg.stop - 1],
                        }
                        ll = log_likelihood(counts[seg], rates)

                        for mode, scale, path in decoded_paths(
                            ll, valid, origin, variance, rule
                        ):
                            key = f"{base}_{mode}_{scale}"
                            traces[key] = path.astype(np.float32)
                            fields_model = dict(
                                **fields, prior_scale=scale, posterior=mode
                            )
                            scores.append(score(key, path, animal, fields_model, legs))
            np.savez_compressed(output / f"{rat}-paths.npz", **traces)
    write_rows(output / "folds.csv", fits)
    write_rows(output / "coverage.csv", coverage)
    write_rows(output / "segments.csv", scores)
    write_rows(output / "excursion-legs.csv.gz", legs)
    write_rows(output / "summary.csv", aggregate(scores, legs))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument(
        "--sources", type=Path, required=True, help="Author source directory"
    )
    args = parser.parse_args()
    run(args.archive, args.output, args.sources)
