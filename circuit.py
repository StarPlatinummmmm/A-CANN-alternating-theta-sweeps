"""Circuit diagram, HD tuning, hexagonal grid fields and model step-current responses."""

import argparse
from pathlib import Path

import brainpy.math as bm
import numpy as np
from scipy.ndimage import map_coordinates

from plates import page, save
from simulation import PaperGrid, PaperHD
from sweeps import BASE


def circuit(out, hd_results):
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = page(1, 1, 2.5)
    ax = axes[0, 0]
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    labels = ["HD ring", "Conjunctive grid × HD", "Grid torus"]
    for x, label in zip([0.13, 0.50, 0.87], labels):
        ax.text(
            x,
            0.54,
            label,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=.7", "facecolor": "#e6f2f7"},
        )
    for x in [0.24, 0.66]:
        ax.annotate(
            "", xy=(x + 0.14, 0.54), xytext=(x, 0.54), arrowprops={"arrowstyle": "->"}
        )
    for x in [0.13, 0.87]:
        ax.annotate(
            "Septal theta",
            xy=(x, 0.67),
            xytext=(x, 0.90),
            ha="center",
            arrowprops={"arrowstyle": "->"},
        )
        ax.annotate(
            "Slow adaptation",
            xy=(x, 0.43),
            xytext=(x, 0.16),
            ha="center",
            arrowprops={"arrowstyle": "-|>"},
        )
    save(fig, axes, out, "S1-circuit")

    bm.set_dt(1.0)
    bm.random.seed(0)
    fig, ax = page(1, 4, 2.5)
    hd = np.load(hd_results / "classic.npz")
    for cell in [25, 50]:
        ax[0, 0].plot(np.degrees(hd["angle"]), hd["tuning"][cell], label=str(cell))
    ax[0, 0].set(xlabel="Head direction (°)", ylabel="Firing rate")
    ax[0, 0].legend(title="HD cell")
    network = PaperGrid(BASE)

    def step(i):
        network.step_run(i, bm.zeros(2), bm.ones(100), 1.0)

    bm.for_loop(step, np.arange(200))
    # Translation on the torus maps a steady bump to the receptive field of each
    # cell over repeated lattice periods at physical positions (x,y).
    field = np.asarray(network.r.value).reshape(100, 100)
    coord = np.linspace(-3 * np.pi, 3 * np.pi, 161)
    x, y = np.meshgrid(coord, coord)
    phase = np.asarray(network.coor_transform) @ np.stack([x.ravel(), y.ravel()])
    for a, cell in zip(ax[0, 1:3], [(50, 50), (25, 75)]):
        iy = cell[0] - phase[1] * 100 / (2 * np.pi)
        ix = cell[1] - phase[0] * 100 / (2 * np.pi)
        values = map_coordinates(field, [iy, ix], order=1, mode="grid-wrap").reshape(
            x.shape
        )
        a.imshow(
            values,
            origin="lower",
            extent=[coord.min(), coord.max()] * 2,
            cmap="viridis",
        )
        a.set(xlabel="x (model units)", ylabel="y", title=f"Grid cell {cell}")
    # An isolated unit of the HD model allows the sustained current to be prescribed.
    for m in [0, 10, 20]:
        unit = PaperHD(
            num=1,
            tau=10,
            tau_v=100,
            a=0.4,
            A=1,
            k=0,
            J0=0,
            adaptation_strength=m,
            noise_strength=0,
        )

        def pulse(i, unit=unit):
            unit.step_run(i, -bm.pi, bm.where((i >= 100) & (i < 900), 1.0, 0.0))
            return unit.r.value[0]

        rate = np.asarray(bm.for_loop(pulse, np.arange(1000)))
        ax[0, 3].plot(rate, label=f"{m:g}")
    # Fig. 1 model illustration; the Yoshida patch recordings are separately sourced.
    ax[0, 3].set(title="Single-cell model (simulated)", xlabel="Time (ms)", ylabel="Firing rate")
    ax[0, 3].legend(title="Adaptation gain")
    for panel in ax.flat:
        panel.set_box_aspect(1)
    save(fig, ax, out, "figure1")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    p.add_argument("--hd", type=Path, default=Path("results/hd"))
    a = p.parse_args()
    circuit(a.out, a.hd)
