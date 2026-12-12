"""Regression tests for fold isolation, interval endpoints, and posterior direction."""

import io
from pathlib import Path

import numpy as np

from gardner import DT, fit_fold, intervals, log_likelihood, posterior_pair, recording
from analysis.gardner_audit import excursions


def fake_recording(x, y, events):
    stream = io.BytesIO()
    np.savez(stream, t=np.arange(len(x)) * 2 * DT, x=x, y=y, spikes_mod1={0: events})
    return recording(stream.getvalue(), ("fake", 0, len(x) * 2 * DT, 30))


def test_held_out_tracking_and_spikes_do_not_change_fit():
    rng = np.random.default_rng(6)
    x, y = rng.uniform(-0.2, 0.2, (2, 200))
    spikes = np.arange(0.010, 1.990, 0.035)
    clock, xy, speed, counts, folds, _ = fake_recording(x, y, spikes)
    test = folds[2]
    base = fit_fold(xy, speed, counts, test, clock)
    x[80:120] += 20
    y[80:120] *= -10
    changed_spikes = np.r_[spikes, np.arange(0.800, 1.191, 0.002)]
    clock2, xy2, speed2, counts2, _, _ = fake_recording(x, y, changed_spikes)
    train = np.ones(len(clock), dtype=bool)
    train[test] = False
    for a, b in [(xy, xy2), (speed, speed2), (counts, counts2)]:
        np.testing.assert_array_equal(a[train], b[train])
    changed = fit_fold(xy2, speed2, counts2, test, clock2)
    for a, b in zip(base, changed):
        np.testing.assert_array_equal(a, b)


def test_filter_and_smoother_against_dense_transition():
    # The Gaussian kernel truncation radius at sigma=1 covers this entire small arena.
    valid = np.array([[False, True, True], [True, True, True], [False, True, True]])
    coords = np.argwhere(valid)
    delta = coords[:, None, :] - coords[None, :, :]
    kernel = np.exp(-np.sum(delta**2, axis=2) / 2)
    kernel /= kernel.sum(axis=1, keepdims=True)
    ll = np.random.default_rng(4).normal(size=(15, *valid.shape))
    f, s = posterior_pair(ll, valid, 1)
    fp = []
    prior = np.ones(len(coords)) / len(coords)
    for likelihood in ll[:, valid]:
        prior = (prior @ kernel) * np.exp(likelihood)
        prior /= prior.sum()
        fp.append(prior)
    sp = np.array(fp)
    for i in reversed(range(len(ll) - 1)):
        sp[i] *= kernel @ (sp[i + 1] / (fp[i] @ kernel))
    np.testing.assert_allclose(f[:, valid], fp)
    np.testing.assert_allclose(s[:, valid], sp)
    np.testing.assert_array_equal(f[:, ~valid], 0)
    altered = ll.copy()
    altered[7:] *= -4
    f2, s2 = posterior_pair(altered, valid, 1)
    np.testing.assert_array_equal(f[:7], f2[:7])
    assert np.max(abs(s[6] - s2[6])) > 0.01


def test_future_spikes_leave_earlier_filter_unchanged():
    rates = np.array([[[0.1], [0.75]], [[0.2], [0.05]]])
    observations = np.zeros((20, 1), dtype=int)
    mask = np.ones((2, 2), dtype=bool)
    f, s = posterior_pair(log_likelihood(observations, rates), mask, 0.5)
    observations[10:] = 2
    f2, s2 = posterior_pair(log_likelihood(observations, rates), mask, 0.5)
    np.testing.assert_array_equal(f[:10], f2[:10])
    assert np.max(abs(s[9] - s2[9])) > 0.01


def test_segmentation_and_radial_legs():
    mask = np.r_[np.ones(401), 0, np.ones(400), 0, np.ones(402)]
    assert intervals(mask) == [(0, 401), (803, 1205)]
    radius = np.tile(np.r_[np.arange(0, 20, 2), np.arange(20, 0, -2)], 5)
    path = np.column_stack([radius, np.zeros(len(radius))])
    legs = list(excursions(path, np.zeros_like(path)))
    assert [r["leg"] for r in legs] == ["out", "return"] * 3
    assert all(r["moving_steps"] == 10 and r["largest_step_share"] == 0.1 for r in legs)
    assert all(r["moving_steps"] == 0 for r in excursions(np.zeros_like(path), path))
