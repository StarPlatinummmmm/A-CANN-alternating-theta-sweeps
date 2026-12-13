"""Experimental manipulations must leave unrelated baseline parameters fixed."""

from dataclasses import asdict
from pathlib import Path

from sweeps import BASE, protocols


def test_primary_parameter_changes():
    reference = asdict(BASE)
    for name, condition in protocols():
        if name.startswith(("author-", "table-")):
            continue
        changed = {k for k, v in asdict(condition).items() if v != reference[k]}
        if name.startswith("speed-"):
            allowed = {"speed", "fixed_travel_distance"}
            assert condition.fixed_travel_distance
        elif name.startswith("spacing-"):
            allowed = {"ratio"}
        elif name.startswith(("hd_adaptation-", "gc_adaptation-")):
            allowed = {name.rsplit("-", 1)[0]}
        elif name.startswith("sensitivity-"):
            allowed = {name.removeprefix("sensitivity-").rsplit("-", 1)[0]}
        elif name.startswith("module-"):
            allowed = {"gc_adaptation", "ratio"}
        elif name.startswith("low-"):
            allowed = {"speed", "gc_adaptation", "theta_hd", "theta_gc"}
        elif name in ("smooth", "strong"):
            allowed = {"theta_hd", "theta_gc", "gc_adaptation"}
        elif name == "adaptation-off":
            allowed = {"hd_adaptation", "gc_adaptation"}
        else:
            allowed = {"path", "turn_rate"}
        assert changed <= allowed, (name, changed - allowed)


def test_conjunctive_offset_is_fixed_in_phase_units():
    from dataclasses import replace

    import brainpy.math as bm
    import numpy as np

    from simulation import PaperGrid

    # Two physical locations represent the same phase in different modules.
    rates = bm.exp(2 * bm.cos(bm.linspace(-bm.pi, bm.pi, 100)))
    phase_location = bm.asarray([0.4, 0.7])
    outputs = []
    for ratio in (0.75, 2.0):
        grid = PaperGrid(replace(BASE, ratio=ratio))
        outputs.append(
            np.asarray(
                grid.calculate_input_from_conjgc(phase_location / ratio, rates, 1.0)
            )
        )
        del grid
    np.testing.assert_allclose(outputs[0], outputs[1], rtol=2e-6, atol=1e-6)


def test_boundary_and_signed_phase():
    import numpy as np

    from hd_cells import phase_slope
    angles=np.linspace(-1,1,401)
    for slope in (-2.,2.):
        fit,clcc=phase_slope(angles,(slope*angles+.4)%(2*np.pi))
        np.testing.assert_allclose(fit,slope,atol=1e-5)
        assert np.sign(clcc)==np.sign(slope)
    fit,_=phase_slope(angles,3.2*angles,3.)
    assert abs(fit)<=3.
    assert np.isnan(phase_slope([],[])[0])


def test_hex_metric_and_empty_cycles():
    import numpy as np

    from analysis.paired_readouts import lattice_delta, paired
    xy=np.zeros((400,2))
    t = {"xy": xy, "decoded": xy, "phase": xy, "heading": np.zeros(len(xy))}
    r = paired(t, {"geometry": "hex", "ratio": 2})
    assert r['empty']==2 and r['paired']==0 and r['animal_deg'] is None
    delta=lattice_delta(np.array([[3.,3.]]),xy[:1],1.,'hex')
    assert np.linalg.norm(delta)<np.sqrt(27)
    np.testing.assert_allclose(lattice_delta(np.array([[.1,.2]])+2*np.pi,xy[:1],1.,'square'),[[.1,.2]])


def test_hd_width_control_and_phase_example():
    import numpy as np

    from hd_cells import GROUPS
    from plates import representative_skipping_fit

    assert GROUPS["classic"] == (0.0, BASE.hd_adaptation)
    assert GROUPS["classic-width-control"] == (0.0, 0.0)
    fits = Path(__file__).resolve().parents[1] / "reference/author-phase"
    coefficient, seed = representative_skipping_fit(fits)
    assert seed == 9
    np.testing.assert_allclose(coefficient, 0.14547627768055782)


def test_phase_scatter_repeats_only_for_display():
    import matplotlib.pyplot as plt
    import numpy as np

    from plates import plot_spike_phase

    fig, ax = plt.subplots()
    try:
        plot_spike_phase(ax, np.deg2rad([-60, 15]), np.deg2rad([20, 260]))
        np.testing.assert_allclose(ax.collections[0].get_offsets(),
                                   [[-60, 20], [15, 260], [-60, 380], [15, 620]])
        assert ax.get_xlim() == (-90, 90)
        assert ax.get_ylim() == (0, 720)
    finally:
        plt.close(fig)


def test_navigation_clock_and_trial_seeds():
    from dataclasses import replace

    import numpy as np

    from simulation import trajectory

    # A fractional-second run still has exactly the requested number of ticks.
    n = 1001
    xy, hd, gain = trajectory(BASE, n, 0)
    expected = -np.pi + np.arange(1, n + 1) * np.pi * BASE.speed / 1000
    np.testing.assert_allclose(xy, np.column_stack((expected, expected)), atol=1e-12)
    np.testing.assert_allclose(hd, np.pi / 4)
    np.testing.assert_allclose(gain, BASE.speed)
    xy[:] = 0
    np.testing.assert_allclose(trajectory(BASE, n, 1)[0][:, 0], expected)
    for path in ("random", "steady-exploration"):
        condition = replace(BASE, path=path)
        first = trajectory(condition, n, 0)[0]
        assert not np.array_equal(first, trajectory(condition, n, 1)[0])
        np.testing.assert_array_equal(first, trajectory(condition, n, 0)[0])


def test_hd_seed_reset_between_compiled_trials():
    import numpy as np

    from hd_cells import PROBE_INDEX, record

    def trial(seed):
        return record(BASE.theta_hd, BASE.hd_adaptation, False, seed, with_post_probe=True)

    first = trial(0)
    assert not np.array_equal(first[3], trial(1)[3])
    for original, repeated in zip(first, trial(0)):
        np.testing.assert_array_equal(original, repeated)
    np.testing.assert_array_equal(first[3][1:, PROBE_INDEX], first[4][:-1])


def test_coupled_trial_resets_both_layers():
    import numpy as np

    from simulation import run
    from sweeps import AUTHOR_STRAIGHT

    first = run(AUTHOR_STRAIGHT, steps=32, seed=0)
    second = run(AUTHOR_STRAIGHT, steps=32, seed=1)
    repeated = run(AUTHOR_STRAIGHT, steps=32, seed=0)
    for key in ("hd_rates", "gc_peak"):
        assert not np.array_equal(first[key], second[key])
    for key in first:
        np.testing.assert_array_equal(first[key], repeated[key])
