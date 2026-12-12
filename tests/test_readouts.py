"""Regression controls for lattice crossings, missing sweeps and phase seams."""

import numpy as np
from analysis.events import continuous, summarize
from analysis.phase_passes import fit, validate

from analysis.paired_readouts import HEX_BASIS, lattice_delta


def test_continuous_crossing():
    n = 801
    for name, basis in [("hex", HEX_BASIS), ("square", np.eye(2))]:
        q = np.linspace(0, 4 * np.pi, n)
        lifted = np.c_[q, 0.2 * q]
        wrapped = (lifted + np.pi) % (2 * np.pi) - np.pi
        expected = lifted @ basis.T / 2
        xy = np.zeros_like(expected)
        path = continuous(wrapped, xy, 2, name, 0)
        np.testing.assert_allclose(path, expected, atol=1e-12)
        nearest = lattice_delta(wrapped, xy, 2, name) / 2
        assert np.linalg.norm(path[-1] - nearest[-1]) >= 2 * np.pi - 1e-9


def test_phase_conventions():
    validate()
    h = np.linspace(-1, 1, 101)
    phi = (2 * h + 6.0) % (2 * np.pi)
    for sign in (-1, 1):
        slope = fit(sign * h, phi + 0.8, np.ones(len(h)))[0]
        np.testing.assert_allclose(sign * slope, 2.0, atol=1e-5)


def test_missing_sweep():
    n = 1051
    t = np.arange(n)
    xy = np.c_[t * 0.01, np.zeros(n)]
    # The decoded position tracks the animal exactly despite sustained firing.
    tr = {
        "xy": xy,
        "decoded": xy,
        "heading": np.zeros(n),
        "phase": (xy + np.pi) % (2 * np.pi) - np.pi,
        "hd_rates": np.ones((n, 1)),
        "gc_peak": np.ones(n),
        "internal_hd": np.zeros(n),
    }
    # Collinear paths are possible in the absence of transverse sweeps.
    rows, r = summarize(
        tr,
        {
            "parameters": {
                "geometry": "square",
                "ratio": 1,
                "fixed_travel_distance": False,
            }
        },
    )
    assert r["valid"] == r["adjacent"] == r["hull_area"] == 0
    assert [row["start_ms"] for row in rows] == [600, 700, 800, 900]
