"""Trace light-1 selection and compare two documented skipping-index protocols."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.stats import pearsonr

from avn import autocorrelation, cell_group, skipping


def audit_archive(path):
    cells, fits, sessions = [], [], []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith("_sdata.mat") or "__MACOSX" in name:
                continue
            session = Path(name).stem.removesuffix("_sdata")
            animal = session.split("_")[0]
            with h5py.File(BytesIO(archive.read(name))) as f:
                data = f["sdata"]
                available = "light1" in data
                sessions.append(dict(animal=animal, session=session, light1=available))
                if available:
                    clock = data["light1/pot"][()].ravel()
                    dt = np.diff(clock).mean()
                for cell in sorted(k for k in data if animal in k):
                    row = dict(
                        animal=animal, session=session, cell=cell, status="no light1"
                    )
                    cells.append(row)
                    if not available or "light1" not in data[cell]:
                        continue
                    g = data[cell]["light1"]
                    p = g["pval"][()].item()
                    label = "".join(map(chr, g["thetacell_type"][()].ravel()))
                    group = (
                        "skipping"
                        if "skip" in label
                        else "non-skipping"
                        if "Strong ThetaxHD" in label
                        else "other-theta"
                        if "ThetaxHD" in label
                        else "classic"
                    )
                    row["paper_group"] = cell_group(label)
                    width = g["tuning_width"][()].item()
                    row.update(label=label, group=group, p=p, width=width, dt_s=dt)
                    if not p < 0.05:
                        row["status"] = "Rayleigh p >= 0.05 or missing"
                        continue
                    row["status"] = "included"
                    if group == "classic":
                        continue
                    spikes = g["spt"][()].ravel()
                    offsets = abs(
                        (g["sph"][()].ravel() - g["hd_mean"][()].item() + 180) % 360
                        - 180
                    )
                    subsets = [("all", spikes, dt / 2)]
                    if group in ("skipping", "non-skipping"):
                        subsets.extend(
                            (str(lo), spikes[(lo < offsets) & (offsets <= lo + 20)], dt)
                            for lo in (0, 20, 40, 60)
                        )
                    for band, times, script_dt in subsets:
                        for spec, step in (("author", script_dt), ("paper", 0.005)):
                            index = skipping(
                                *autocorrelation(times, clock[-1], step),
                                specification=spec,
                            )
                            fits.append(
                                dict(
                                    animal=animal,
                                    session=session,
                                    cell=cell,
                                    group=group,
                                    width=width,
                                    offset_lower_deg=band,
                                    specification=spec,
                                    dt_s=step,
                                    n_spikes=len(times),
                                    index=index,
                                )
                            )
    return cells, fits, sessions


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def run(folder, out, workers):
    entries = json.loads((Path(__file__).resolve().parents[1] / "data-sources.json").read_text())
    paths = []
    for entry in entries:
        if entry["dataset"] == "avn":
            p = folder / entry["name"]
            with p.open("rb") as f:
                if hashlib.file_digest(f, "md5").hexdigest() != entry["md5"]:
                    raise ValueError(f"Archive mismatch: {p}")
            paths.append(p)
    with ProcessPoolExecutor(workers) as pool:
        batches = list(pool.map(audit_archive, paths))
    cells, fits, sessions = (
        [r for group in batches for r in group[i]] for i in range(3)
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cells", cells), ("sessions", sessions), ("fits", fits)):
        write_csv(out / f"{name}.csv", rows)
    included = [r for r in cells if r["status"] == "included"]
    summary = dict(
        groups=dict(Counter(r["group"] for r in included)),
        sessions=len(sessions),
        selection=dict(Counter(r["status"] for r in cells)),
    )
    summary["paper_groups"] = dict(Counter(r["paper_group"] for r in included))
    widths = defaultdict(list)
    for r in included:
        widths[r["paper_group"]].append(r["width"])
    summary["mean_width_deg"] = {k: float(np.nanmean(v)) for k, v in widths.items()}
    for spec in ("author", "paper"):
        full = [
            r
            for r in fits
            if r["specification"] == spec and r["offset_lower_deg"] == "all"
        ]
        finite = [r for r in full if np.isfinite([r["index"], r["width"]]).all()]
        corr = pearsonr([r["width"] for r in finite], [r["index"] for r in finite])
        offsets = defaultdict(list)
        for r in fits:
            if (
                r["specification"] == spec
                and r["offset_lower_deg"] != "all"
                and np.isfinite(r["index"])
            ):
                offsets[f"{r['group']} {r['offset_lower_deg']}"].append(r["index"])
        summary[spec] = dict(
            attempted=len(full),
            valid=len(finite),
            r=corr.statistic,
            p=corr.pvalue,
            offset_means={
                k: dict(n=len(v), mean=np.mean(v)) for k, v in offsets.items()
            },
        )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.archives, a.out, a.workers)
