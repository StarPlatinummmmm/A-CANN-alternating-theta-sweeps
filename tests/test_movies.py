"""The README movies preserve the simulation scale and recorded sweep sides."""

from dataclasses import replace

import numpy as np
import pytest

import movies
import sweeps


def test_module_examples_share_the_opening_run(monkeypatch, tmp_path):
    calls = []

    def record(name, condition, seed, folder):
        calls.append((condition, seed))

    monkeypatch.setattr(sweeps, "reproduce", record)
    for spacing in (0.5, 1, 1.5):
        movies.exploration_trace(tmp_path, spacing)
        assert calls[-1] == (
            replace(
                sweeps.AUTHOR_STRAIGHT, path="steady-exploration", ratio=1 / spacing
            ),
            0,
        )


@pytest.mark.parametrize("up", [False, True])
def test_path_rotation_preserves_scale_and_side(up):
    xy = np.array([[2.0, 2.0], [5.0, 6.0]])
    decoded = xy + [-4, 3]  # Five units to the left.
    path, positions, rotation = movies.travel_frame(xy, decoded, up=up)
    assert np.linalg.det(rotation) == pytest.approx(1)
    np.testing.assert_allclose(path[-1], [0, 5] if up else [5, 0], atol=1e-10)
    np.testing.assert_allclose(
        (positions - path)[0], [-5, 0] if up else [0, 5], atol=1e-10
    )


def test_recorded_offsets_do_not_force_alternation():
    # Eight 155 ms excursions with all offsets on the same side.
    bins = np.arange(410)
    xy = np.column_stack((bins * 0.25, np.zeros(len(bins))))
    decoded = xy.copy()
    decoded[:, 1] = 5 * (1 - np.cos(2 * np.pi * (bins - 103) / 31))
    sample = {"time": 31198.555 + bins * 0.005, "animal_cm": xy, "decoded_cm": decoded}
    path, loc, bounds, peaks, offset, _ = movies.recording_excerpt(sample)
    assert len(peaks) == 8
    assert tuple(bounds[[0, -1]]) == (0, 248)
    assert (offset > 0).all()
    np.testing.assert_allclose(loc - path, (decoded - xy)[103:352])
    sample["time"] += 10
    with pytest.raises(ValueError, match="rat Q"):
        movies.recording_excerpt(sample)
