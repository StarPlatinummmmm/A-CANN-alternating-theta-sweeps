"""Export synchronized slow-motion GIFs from computed trajectories."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


def movie(name, results, out):
    fig = plt.figure(figsize=(7.4, 3), layout="constrained")
    axes = fig.subplots(
        1, 2 if name == "S1" else 3 if name == "S2" else 1, squeeze=False
    )[0]
    draw = []
    if name == "S1":
        trace = np.load(results / "random_seed0/traces.npz")
        ax = axes[0]
        ax.set(
            xlim=(-1.16, 1.16),
            ylim=(-1.16, 1.16),
            aspect="equal",
            title="Head direction",
        )
        ax.axis("off")
        angles = np.arange(100) * 2 * np.pi / 100 - np.pi
        ax.plot(np.cos(angles), np.sin(angles), color=".85")
        (rates,) = ax.plot([], [], color="#186c99", lw=2, label="HD firing rate")
        (head,) = ax.plot([], [], "--", color=".35", label="Animal")
        ax.legend(loc="lower center", fontsize=8)

        def ring(t):
            length = 0.2 + 0.78 * trace["hd_rates"][t] / trace["hd_rates"][2000:].max()
            rates.set_data(
                np.r_[length * np.cos(angles), length[0] * np.cos(angles[0])],
                np.r_[length * np.sin(angles), length[0] * np.sin(angles[0])],
            )
            head.set_data(
                [0, np.cos(trace["heading"][t])], [0, np.sin(trace["heading"][t])]
            )

        draw.append(ring)
        inputs = [(axes[1], trace["xy"], trace["decoded"], "Decoded position")]
    elif name == "S2":
        inputs = []
        for ax, i in zip(axes, [0, 6, 12]):
            t = np.load(results / f"spacing-{i}_seed0/traces.npz")
            inputs.append(
                (ax, t["xy"], t["decoded"], f"Relative spacing {(0.3 + i * 0.1):.1f}")
            )
    else:
        t = np.load(results / "gardner/rat_q-run0.npz")
        inputs = [
            (
                axes[0],
                t["animal_cm"],
                t["decoded_cm"],
                "Held-out grid-cell decoding (cm)",
            )
        ]
    start = 0 if name == "S3" else 2000
    stop = min(len(inputs[0][1]), start + (400 if name == "S3" else 1000))
    for ax, xy, decoded, title in inputs:
        ax.plot(*xy[start:stop].T, "--", color=".65", lw=1)
        (line,) = ax.plot([], [], color="#196999", lw=1.8)
        (dot,) = ax.plot([], [], "o", ms=4, color="#196999")
        (animal,) = ax.plot([], [], "o", ms=3, color=".3")
        all_xy = np.vstack((xy[start:stop], decoded[start:stop]))
        ax.update_datalim(all_xy)
        ax.autoscale_view()
        ax.set(aspect="equal", title=title, xlabel="x", ylabel="y")

        def track(t, line=line, dot=dot, animal=animal, xy=xy, decoded=decoded):
            trail = slice(max(start, t - (20 if name == "S3" else 100)), t + 1)
            line.set_data(*decoded[trail].T)
            dot.set_data(*decoded[t : t + 1].T)
            animal.set_data(*xy[t : t + 1].T)

        draw.append(track)

    def frame(t):
        for update in draw:
            update(t)

    animation = FuncAnimation(
        fig,
        frame,
        frames=np.linspace(start, stop - 1, 80).astype(int),
        cache_frame_data=False,
    )
    animation.save(out / f"video-{name}.gif", writer=PillowWriter(fps=15), dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", choices=["S1", "S2", "S3", "all"])
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in ["S1", "S2", "S3"] if a.video == "all" else [a.video]:
        movie(name, a.results, a.out)
