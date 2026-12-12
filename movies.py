"""Export synchronized slow-motion GIFs from computed trajectories."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


def exploration_movie(results, out):
    """Show every post-warm-up cycle of a gently turning, seed-0 spatial agent."""
    from dataclasses import replace

    from sweeps import AUTHOR_STRAIGHT, reproduce

    # Keep the opening demonstration separate from the shared-baseline trials.
    condition = replace(AUTHOR_STRAIGHT, path="steady-exploration")
    folder = results / "movies" / "author-straight" / "steady-exploration_seed0"
    reproduce("steady-exploration", condition, 0, folder)
    start = 2000
    with np.load(folder / "traces.npz") as trace:
        xy = trace["xy"][start:]
        decoded = trace["decoded"][start:]
        heading = trace["heading"][start:]
        hd_rates = trace["hd_rates"][start:]

    ink, blue, gray = "#25394c", "#1476a3", "#94b6c8"
    fig, (ring, track) = plt.subplots(
        1, 2, figsize=(210 / 25.4, 3.3), gridspec_kw={"width_ratios": [1, 1.65]}
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.22, wspace=0.23)
    ring.set(
        xlim=(-1.12, 1.12),
        ylim=(-1.12, 1.12),
        aspect="equal",
        title="Head-direction activity",
    )
    ring.axis("off")
    angles = np.linspace(-np.pi, np.pi, hd_rates.shape[1] + 1)
    unit = np.array([np.cos(angles), np.sin(angles)])
    ring.plot(*unit, color="#ccd6dc", lw=1)
    for deg in (0, 90, 180, 270):
        direction = unit[:, deg * (len(angles) - 1) // 360]
        ring.plot(*np.outer(direction, [0.95, 1.0]), color=gray, lw=1)
    peak = hd_rates.max()
    (profile,) = ring.plot([], [], lw=2, color=blue, label="HD firing rate")
    (head,) = ring.plot([], [], "--", lw=1.3, color=ink, label="Animal heading")
    track.set(
        xlabel="x (model units)",
        ylabel="y (model units)",
        title="Decoded position",
        aspect="equal",
    )
    track.spines[["top", "right"]].set_visible(False)
    track.plot(*xy.T, "--", color=ink, lw=1, label="Animal path")
    (history,) = track.plot([], [], color=gray, lw=0.9, label="Earlier sweeps")
    (sweep,) = track.plot([], [], color=blue, lw=2, label="Current cycle")
    (dot,) = track.plot([], [], "o", ms=4, color=blue)
    (animal,) = track.plot([], [], "o", ms=3.5, color=ink)
    track.update_datalim(decoded)
    track.autoscale_view()
    track.set_autoscale_on(False)
    # Match the vertical plotting extents after preserving the physical aspect ratio.
    bounds = track.get_position()
    slot = ring.get_position(original=True)
    ring.set_position([slot.x0, bounds.y0, slot.width, bounds.height])
    for ax, columns in [(ring, 2), (track, 3)]:
        center = ax.get_position().x0 + ax.get_position().width / 2
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(center, 0.015),
            bbox_transform=fig.transFigure,
            ncol=columns,
            frameon=False,
            handlelength=1.5,
            columnspacing=0.9,
        )

    def frame(i):
        cycle_start = i // 100 * 100
        radius = 0.14 + 0.82 * np.r_[hd_rates[i], hd_rates[i, 0]] / peak
        profile.set_data(*(unit * radius))
        head.set_data([0, np.cos(heading[i])], [0, np.sin(heading[i])])
        history.set_data(*decoded[: cycle_start + 1].T)
        sweep.set_data(*decoded[cycle_start : i + 1].T)
        dot.set_data(*decoded[i : i + 1].T)
        animal.set_data(*xy[i : i + 1].T)

    # 5 ms sampling gives 20 frames per theta cycle. Both panels share the frame index.
    frames = np.r_[np.arange(0, len(xy) - 1, 5), len(xy) - 1]
    animation = FuncAnimation(fig, frame, frames=frames, cache_frame_data=False)
    animation.save(out / "video-S1.gif", writer=PillowWriter(fps=25), dpi=105)
    plt.close(fig)


def movie(name, results, out):
    if name == "S1":
        with plt.rc_context({"font.size": 8, "axes.titlesize": 8}):
            exploration_movie(results, out)
        return
    fig = plt.figure(figsize=(7.4, 3), layout="constrained")
    axes = fig.subplots(1, 3 if name == "S2" else 1, squeeze=False)[0]
    draw = []
    if name == "S2":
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
