"""Compare rate and Poisson count ACGs using the experimental 5-ms Eq. 15 fit."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import correlate

from avn import skipping
from hd_cells import GROUPS, SPIKE_MEAN_PER_BIN, record, wrap


def index(counts):
    counts = counts.reshape(-1, 5).sum(axis=1)
    acg = correlate(counts, counts, method="fft")
    center = len(counts) - 1
    lags = np.arange(-100, 101) * 0.005
    acg = acg[center - 100 : center + 101]
    scale = acg[(lags >= 0.05) & (lags <= 0.25)].max()
    if scale <= 0:
        return np.nan
    return skipping(lags, np.minimum(acg / scale, 1), specification="paper")


def run(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "phenotype",
                "seed",
                "cell",
                "offset_deg",
                "spikes",
                "rate_index",
                "spike_index",
            ]
        )
        for seed in range(3):
            for name in ("classic", "rhythmic", "skipping"):
                heading, _, _, rates = record(*GROUPS[name], False, seed)
                angles = np.linspace(-np.pi, np.pi, rates.shape[1], endpoint=False)
                for offset in (10, 30, 50, 70):
                    i = int(
                        np.argmin(abs(wrap(angles - heading[0] - np.deg2rad(offset))))
                    )
                    expected = rates[:, i].astype(float) * SPIKE_MEAN_PER_BIN
                    rng = np.random.default_rng([seed, i])
                    counts = rng.poisson(expected)
                    w.writerow(
                        [
                            name,
                            seed,
                            i,
                            np.rad2deg(wrap(angles[i] - heading[0])),
                            counts.sum(),
                            index(expected),
                            index(counts),
                        ]
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
