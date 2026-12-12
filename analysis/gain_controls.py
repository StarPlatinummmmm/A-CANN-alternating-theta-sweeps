"""Isolate the upstream septal gain in the published and archived parameter sets."""

import argparse
from dataclasses import replace
from pathlib import Path
import json
import numpy as np

from analysis.measurements import measure
from sweeps import reproduce, AUTHOR_STRAIGHT, TABLE


def run(root):
    rows = {}
    for name, conf in [
        ("author-straight", AUTHOR_STRAIGHT),
        ("table-baseline", TABLE),
        ("table-hd04", replace(TABLE, theta_hd=AUTHOR_STRAIGHT.theta_hd)),
        ("author-hd08", replace(AUTHOR_STRAIGHT, theta_hd=TABLE.theta_hd)),
    ]:
        d = root / (name + "_seed0")
        reproduce(name, conf, 0, d)
        with np.load(d / "traces.npz") as data:
            keep = slice(len(data["hd_rates"]) // 2, None)
            rates = data["hd_rates"][keep]
            offset = abs(
                np.degrees(
                    np.angle(
                        np.exp(1j * (data["internal_hd"][keep] - data["heading"][keep]))
                    )
                )
            )
            peak = rates.max(axis=1)
            high = peak >= np.median(peak)
            rows[name] = dict(
                angle_deg=measure(d)["published_hd_deg"],
                active_half_rms_deg=float(np.sqrt((offset[high] ** 2).mean())),
                weak_half_rms_deg=float(np.sqrt((offset[~high] ** 2).mean())),
                peak_rate_min=float(peak.min()),
                peak_rate_max=float(peak.max()),
            )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
