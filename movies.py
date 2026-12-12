"""Export synchronized slow-motion GIFs from computed trajectories."""

import argparse
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


def exploration_trace(results, spacing):
    """S1 and S2 use identical agent motion, noise seed and author parameters."""
    from dataclasses import replace

    from sweeps import AUTHOR_STRAIGHT, reproduce

    name = "steady-exploration" if spacing == 1 else f"steady-spacing-{spacing:.1f}"
    condition = replace(AUTHOR_STRAIGHT, path="steady-exploration", ratio=1 / spacing)
    folder = results / "movies" / "author-straight" / f"{name}_seed0"
    reproduce(name, condition, 0, folder)
    return folder / "traces.npz"


def exploration_movie(results, out):
    """Show every post-warm-up cycle of a gently turning, seed-0 spatial agent."""
    start = 2000
    with np.load(exploration_trace(results, 1.0)) as trace:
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


# S2 and S3 each occupy half of a 210 mm row in the README.
PANEL_SIZE = (105 / 25.4, 68 / 25.4)
INK = "#25394c"
BLUE = "#1476a3"
PAST = "#8cb7ce"
LEFT = "#007c97"
RIGHT = "#a6378b"


def travel_frame(xy, decoded, *, up):
    """Rigidly rotate both paths together, preserving distances and handedness."""
    forward = xy[-1] - xy[0]
    forward = forward / np.linalg.norm(forward)
    left = np.array([-forward[1], forward[0]])
    axes = np.column_stack((-left, forward) if up else (forward, left))
    return (xy - xy[0]) @ axes, (decoded - xy[0]) @ axes, axes


def module_panel(results):
    """Vary only grid spacing on the S1 path. Keep the axes identical."""
    fig, axes = plt.subplots(1, 3, figsize=PANEL_SIZE)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.15, top=0.84, wspace=0.04)
    tracks = []
    for ax, spacing in zip(axes, (0.5, 1.0, 1.5)):
        with np.load(exploration_trace(results, spacing)) as t:
            xy, decoded, _ = travel_frame(t["xy"][2000:], t["decoded"][2000:], up=True)
        tracks.append((xy, decoded))
        ax.set_title(f"{spacing:.1f}×", color=INK, pad=5)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")

    bounds = np.vstack([p for pair in tracks for p in pair])
    lo, hi = bounds.min(axis=0) - 0.25, bounds.max(axis=0) + 0.25
    artists = []
    for ax, (xy, decoded) in zip(axes, tracks):
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
        (past,) = ax.plot([], [], color=PAST, lw=0.7)
        ax.plot(*xy.T, "--", lw=1, color=INK, label="Animal")
        (current,) = ax.plot([], [], color=BLUE, lw=1.6, label="Decoded")
        (dot,) = ax.plot([], [], "o", ms=3.5, color=BLUE)
        (animal,) = ax.plot([], [], "o", ms=3, color=INK)
        artists.append((past, current, dot, animal))

    fig.text(0.5, 0.94, "Relative grid spacing", ha="center", color=INK)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        handlelength=1.5,
        labelcolor=INK,
    )

    def frame(i):
        start = i // 100 * 100
        for (xy, decoded), (past, current, dot, animal) in zip(tracks, artists):
            past.set_data(*decoded[: start + 1].T)
            current.set_data(*decoded[start : i + 1].T)
            dot.set_data(*decoded[i : i + 1].T)
            animal.set_data(*xy[i : i + 1].T)

    return fig, frame, np.r_[np.arange(0, len(xy) - 1, 5), len(xy) - 1]


def recording_excerpt(data):
    """Selected fast run, Gardner rat Q, fold 5. Bin times in this run are 5 ms apart."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    time, animal, decoded = (data[k] for k in ("time", "animal_cm", "decoded_cm"))
    if not np.isclose(time[0], 31198.555, rtol=0, atol=0.001) or not np.allclose(
        np.diff(time), 0.005, atol=1e-6
    ):
        raise ValueError(
            "Video S3 requires the seed-0 rat Q run beginning at 31198.555 s"
        )

    # Smooth distance only for event timing. Plot the original MAP bins unchanged.
    delta = decoded - animal
    distance = gaussian_filter1d(np.linalg.norm(delta, axis=1), sigma=2)
    peaks, _ = find_peaks(distance, prominence=6, distance=16)
    troughs = np.array([i + np.argmin(distance[i:j]) for i, j in pairwise(peaks)])
    # The fixed time window retains every event, regardless of sweep side.
    start, end = 31199.070, 31200.310
    bounds = troughs[(time[troughs] >= start - 0.001) & (time[troughs] <= end + 0.001)]
    peaks = peaks[(time[peaks] > start) & (time[peaks] < end)]
    if (
        len(peaks) == 0
        or len(bounds) != len(peaks) + 1
        or not np.allclose(time[bounds[[0, -1]]], [start, end], rtol=0, atol=0.001)
    ):
        raise ValueError(
            "Incomplete rat Q example. Regenerate the seed-0 Gardner data."
        )
    # Project each offset onto the left normal of the local 100 ms travel direction.
    motion = animal[peaks + 10] - animal[peaks - 10]
    motion /= np.linalg.norm(motion, axis=1, keepdims=True)
    lateral = motion[:, 0] * delta[peaks, 1] - motion[:, 1] * delta[peaks, 0]
    excerpt = slice(bounds[0], bounds[-1] + 1)
    xy, loc, rotation = travel_frame(animal[excerpt], decoded[excerpt], up=False)
    return xy, loc, bounds - bounds[0], peaks - bounds[0], lateral, rotation


def recording_panel(results):
    """Time within each excursion is encoded by colour, as in Vollan et al. Fig. 1a."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap

    from gardner import BIN_CM

    with np.load(results / "gardner/rat_q-run4.npz") as data:
        xy, loc, bounds, peaks, lateral, rotation = recording_excerpt(data)
    fig = plt.figure(figsize=PANEL_SIZE)
    ax = fig.add_axes([0.03, 0.47, 0.94, 0.44])
    ax.axis("off")
    ax.set_aspect("equal")
    ax.plot(*xy.T, ls=(0, (2, 2)), color=INK, lw=1.1, zorder=2)
    ax.update_datalim(loc)
    ax.margins(x=0.05, y=0.16)
    ax.autoscale_view()
    ax.set_autoscale_on(False)
    # Draw the 4 cm decoder bins at their physical size, including the same
    # rigid rotation as the trajectory. Adjacent time bins may revisit a cell.
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * BIN_CM / 2
    cells = loc[:, None, :] + corners @ rotation
    history = PolyCollection([], edgecolors="none")
    cmap = LinearSegmentedColormap.from_list(
        "elapsed", ["#00cbd9", "#5c6de8", "#c327a9"]
    )
    current = PolyCollection([], edgecolors="none")
    ax.add_collection(history)
    ax.add_collection(current)
    (animal,) = ax.plot(
        [],
        [],
        "o",
        ms=4.5,
        color=INK,
        markeredgecolor="white",
        markeredgewidth=0.6,
        zorder=4,
    )
    (dot,) = ax.plot([], [], "o", ms=2.5, color="white", zorder=4)
    fig.text(0.5, 0.94, "Decoded position", ha="center", color=INK)
    ax.plot([1, 11], [-10, -10], color=INK, lw=1)
    ax.text(6, -8, "10 cm", color=INK, ha="center", va="bottom")
    fig.text(0.35, 0.46, "Start", ha="right", va="center", color=INK)
    fig.text(0.65, 0.46, "End", va="center", color=INK)
    scale = fig.add_axes([0.37, 0.448, 0.26, 0.022])
    scale.imshow(np.linspace(0, 1, 128)[None, :], aspect="auto", cmap=cmap)
    scale.axis("off")

    chart = fig.add_axes([0.17, 0.14, 0.785, 0.225])
    chart.spines[:].set_visible(False)
    chart.set(
        xlim=(0, len(xy) - 1),
        ylim=(-15, 15),
        yticks=[-10, 0, 10],
        yticklabels=["Right 10", "0", "Left 10"],
        xticks=[],
    )
    chart.tick_params(length=0, labelcolor=INK)
    chart.axhline(0, color="#a6b9c9", lw=0.8)
    cursor = chart.axvline(0, color="#9caeba", lw=0.8)
    colors = np.where(lateral > 0, LEFT, RIGHT)
    stems = chart.vlines(peaks, 0, lateral, colors=colors, lw=1.8)
    tips = chart.scatter(peaks, lateral, color=colors, s=14)
    fig.text(0.5, 0.04, "Lateral offset at each peak (cm)", ha="center", color=INK)

    def frame(i):
        event = max(np.searchsorted(bounds, i, side="left") - 1, 0)
        a, b = bounds[event : event + 2]
        previous = bounds[max(0, event - 1)]
        history.set_verts(cells[previous:a])
        if a > previous:
            pale = cmap(np.arange(a - previous) / (a - previous))
            pale[:, :3] = 0.66 + 0.34 * pale[:, :3]
            history.set_facecolors(pale)
        current.set_verts(cells[a : i + 1])
        current.set_facecolors(cmap(np.arange(i - a + 1) / (b - a)))
        dot.set_data(*loc[i : i + 1].T)
        animal.set_data(*xy[i : i + 1].T)
        cursor.set_xdata([i, i])
        visible = np.where(peaks <= i, colors, "none")
        stems.set_color(visible)
        tips.set_color(visible)

    return fig, frame, np.r_[np.arange(len(xy)), np.repeat(len(xy) - 1, 18)]


def save_panel(fig, frame, frames, output, fps):
    """Use a common palette so stationary labels and traces stay identical across frames."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image

    fig.set_dpi(160)
    canvas = FigureCanvasAgg(fig)

    def render(i):
        frame(i)
        canvas.draw()
        return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")

    # Sample the full animation to include both sides and the elapsed-time colours.
    samples = [render(i) for i in frames[:: max(1, len(frames) // 8)]]
    palette = Image.fromarray(np.vstack(samples)).quantize(colors=192)
    images = (
        render(i).quantize(palette=palette, dither=Image.Dither.NONE) for i in frames
    )
    next(images).save(
        output, save_all=True, append_images=images, duration=1000 // fps, loop=0
    )


def movie(name, results, out):
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8}):
        if name == "S1":
            exploration_movie(results, out)
            return
        panel = module_panel if name == "S2" else recording_panel
        fig, frame, frames = panel(results)
        save_panel(
            fig, frame, frames, out / f"video-{name}.gif", 25 if name == "S2" else 20
        )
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
