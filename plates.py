"""Render model results at their computed values; input folders are produced by sweeps.py."""

import argparse
import csv
import gzip
import json
import string
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from canns.analyzer.visualization import PlotConfig, plot_internal_position_trajectory

from analysis.cycle_readouts import common_events, sha256
from analysis.measurements import source_measure

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
WIDTH = 210 / 25.4
BLUE = "#176b99"
ORANGE = "#bd6825"
SWEEP = LinearSegmentedColormap.from_list("bump_rate", ["#41c9e1", "#5967a9", "#77406e"])


def page(rows, cols, height):
    return plt.subplots(
        rows, cols, figsize=(WIDTH, height), squeeze=False, layout="constrained"
    )


def save(fig, axes, out, name, metadata=None):
    for i, ax in enumerate(axes.flat):
        # A separate line above the centered title leaves a removable label strip.
        strip = "\n " * (1 + ax.get_title().count("\n"))
        ax.set_title(string.ascii_uppercase[i] + strip, loc="left", weight="bold")
    fig.savefig(out / f"{name}.pdf", metadata=metadata)
    plt.close(fig)


class Results:
    def __init__(self, root, cycle_readout="common"):
        self.root = root
        self.cycle_readout = cycle_readout
        self.records = []
        for path in sorted(root.glob("*_seed*/summary.json")):
            item = json.loads(path.read_text())
            if item["protocol"].startswith(
                (
                    "speed-",
                    "table-speed-",
                    "spacing-",
                    "hd_adaptation-",
                    "gc_adaptation-",
                )
            ):
                item["metrics"].update(source_measure(path.parent))
            self.records.append(item)

    def cycle_angles(self, name):
        folder = self.root / f"{name}_seed0"
        if self.cycle_readout == "legacy-window":
            rows = np.genfromtxt(folder / "cycles.csv", delimiter=",", names=True, ndmin=1)
            identity = {"readout": "legacy-window", "protocol": name, "seed": 0,
                        "table": "cycles.csv", "table_sha256": sha256(folder / "cycles.csv"),
                        "windows": len(rows)}
            return rows["hd_deg"], rows["gc_deg"], identity
        result = common_events(folder)
        hd, gc = np.array([(float(row["hd_deg"]), float(row["gc_deg"]))
                           for row in result.rows]).reshape(-1, 2).T
        paired = np.isfinite(hd) & np.isfinite(gc) & (hd != 0) & (gc != 0)
        return hd[paired], gc[paired], result.report()

    def trace(self, name):
        return np.load(self.root / f"{name}_seed0/traces.npz")

    def series(self, prefix, param, metric):
        groups = {}
        for r in self.records:
            if r["protocol"].startswith(prefix):
                groups.setdefault(r["parameters"][param], []).append(
                    r["metrics"][metric]
                )
        if not groups:
            raise FileNotFoundError(f"Missing sweep {prefix}")
        x = sorted(groups)
        return (
            np.array(x),
            np.array([np.mean(groups[k]) for k in x]),
            np.array([np.std(groups[k]) for k in x]),
        )


def line(ax, x, y, xlabel, ylabel, sd=None):
    ax.plot(x, y, "o-", ms=3, lw=1, color=".16", mfc="#38c7ff", mew=0.45)
    if sd is not None:
        ax.fill_between(x, y - sd, y + sd, color=".3", alpha=0.23, linewidth=0)
    ax.set(xlabel=xlabel, ylabel=ylabel)


def path(ax, trace, sl=slice(2000, None)):
    """Animal path with the decoded grid-cell position, drawn by CANNs."""
    plot_internal_position_trajectory(
        internal_position=trace["decoded"][sl],
        position=trace["xy"][sl],
        max_activity=trace["gc_peak"][sl],
        ax=ax,
        config=PlotConfig(
            title="",
            show=False,
            rasterized=True,
            kwargs={
                "cmap": SWEEP,
                "trajectory_color": ".4",
                "trajectory_linewidth": 1,
                "scatter_size": 2,
                "scatter_alpha": 1.0,
                "add_colorbar": False,
                "linewidths": 0,
            },
        ),
    )
    # CANNs sets an equal aspect with a fixed box; restore the panel limits.
    ax.set(xlabel="x (model units)", ylabel="y (model units)", aspect="equal")


def offset(ax, trace):
    t = np.arange(2000, 3000)
    v = np.angle(np.exp(1j * (trace["internal_hd"][t] - trace["heading"][t])))
    ax.plot(t - 2000, np.degrees(v), lw=0.8)
    ax.set(xlabel="Time (ms)", ylabel="HD offset (°)")


def population(data, out):
    straight = data.trace("straight")
    fig, ax = page(3, 3, 7)
    for j, n in enumerate(["straight", "turn", "random"]):
        d = data.trace(n)
        path(ax[0, j], d)
        offset(ax[1, j], d)
        ax[0, j].set_title(n.capitalize())
    hd_angles, gc_angles, cycle_report = data.cycle_angles("straight")
    ax[2, 0].scatter(hd_angles, gc_angles, s=10, color="#38b8e4")
    if len(gc_angles):
        lim = max(np.max(abs(hd_angles)), np.max(abs(gc_angles)))
        ax[2, 0].plot([-lim, lim], [-lim, lim], "--", color=".45", lw=0.7)
    ax[2, 0].set_title(f"{data.cycle_readout} · n={len(gc_angles)}")
    ax[2, 0].set_aspect("equal", adjustable="box")
    ax[2, 0].set(xlabel="Internal direction (°)", ylabel="Location sweep (°)")
    x, y = [], []
    for name in sorted(
        {r["protocol"] for r in data.records if r["protocol"].startswith("turn-rate-")}
    ):
        tr = data.trace(name)
        v = np.angle(np.exp(1j * (tr["internal_hd"][2000:] - tr["heading"][2000:])))
        x.append(float(name.removeprefix("turn-rate-")))
        y.append(np.degrees(v.mean()))
    order = np.argsort(x)
    line(
        ax[2, 1],
        np.array(x)[order],
        np.array(y)[order],
        "Angular velocity (°/s)",
        "Signed HD offset (°)",
    )
    ratio, reach, sd = data.series("spacing-", "ratio", "excursion_physical")
    line(
        ax[2, 2],
        1 / ratio,
        reach,
        "Relative grid spacing",
        "Physical reach (model units)",
        sd,
    )
    save(fig, ax, out, "figure2", metadata={"Subject": json.dumps(cycle_report, allow_nan=False)})
    fig, ax = page(1, 2, 2.9)
    _, h, _ = data.series("hd_adaptation-", "hd_adaptation", "published_hd_deg")
    _, g, _ = data.series("hd_adaptation-", "hd_adaptation", "published_gc_deg")
    line(ax[0, 0], h, g, "Direction sweep (°)", "Location sweep (°)")
    ax[0, 0].set_title("HD adaptation scan")
    ax[0, 0].plot([0, max(h)], [0, max(h)], "--", color=".5")
    t = np.arange(2000, 2400)
    degree = lambda x: np.rad2deg(np.angle(np.exp(1j * x)))
    ax[0, 1].plot(
        t - 2000,
        degree(straight["internal_hd"][t] - straight["heading"][t]),
        label="HD offset",
    )
    d = straight["decoded"][t] - straight["xy"][t]
    ax[0, 1].plot(
        t - 2000,
        degree(np.arctan2(d[:, 1], d[:, 0]) - straight["heading"][t]),
        label="GC offset",
    )
    ax[0, 1].set(xlabel="Time (ms)", ylabel="Offset angle (°)")
    ax[0, 1].legend()
    save(fig, ax, out, "figure2-alignment")

    fig, ax = page(2, 3, 5)
    for a, name in zip(ax[:, 0], ["speed-0", "speed-9"]):
        trace = data.trace(name)
        start = len(trace["xy"]) // 2
        path(a, trace, slice(start, start + 1000))
        a.set_title(f"Speed gain {trace['speed_gain'][start]:.2g} · 1 s")
    for a, (key, label) in zip(
        [ax[0, 1], ax[1, 1], ax[0, 2], ax[1, 2]],
        [
            ("published_alternation", "Alternation score"),
            ("published_angle_variance", "Angle variance (°²)"),
            ("published_gc_deg", "Absolute sweep angle (°)"),
            ("published_reach", "Physical reach"),
        ],
    ):
        x, y, sd = data.series("speed-", "speed", key)
        line(a, x, y, "Speed gain", label, sd)
    save(fig, ax, out, "figure3")

    fig, ax = page(2, 3, 5)
    _, hd, _ = data.series("gc_adaptation-", "gc_adaptation", "published_hd_deg")
    m, gc, _ = data.series("gc_adaptation-", "gc_adaptation", "published_gc_deg")
    _, reach, _ = data.series("gc_adaptation-", "gc_adaptation", "published_reach")
    x, y, _ = data.series("hd_adaptation-", "hd_adaptation", "published_hd_deg")
    line(ax[0, 0], x, y, "HD adaptation gain", "HD angle (°)")
    line(ax[0, 1], m, gc - hd, "GC adaptation gain", "GC − HD angle (°)")
    ax[0, 2].plot(hd, m, "D-", ms=3, color=ORANGE, label="HD")
    ax[0, 2].plot(gc, m, "o-", ms=3, color=BLUE, label="GC")
    ax[0, 2].set(xlabel="Sweep angle (°)", ylabel="GC adaptation gain")
    ax[0, 2].legend(frameon=False)
    line(ax[1, 0], reach, m, "Reach at fixed spacing", "GC adaptation gain")
    line(ax[1, 1], reach, gc, "Reach at fixed spacing", "GC angle (°)")
    for module in ["dorsal", "middle", "ventral"]:
        t = data.trace(f"module-{module}")
        d = t["decoded"][2000:2200] - t["xy"][2000:2200]
        ax[1, 2].plot(*d.T, lw=0.9, label=module.capitalize())
    ax[1, 2].set(xlabel="Relative x", ylabel="Relative y", aspect="equal")
    ax[1, 2].legend(title="Module")
    save(fig, ax, out, "figure4")

    fig, ax = page(2, 3, 5)
    for a, n in zip(
        ax.flat, ["v", "u", "circle", "random", "accelerate", "decelerate"]
    ):
        path(a, data.trace(n))
        a.set_title(n.capitalize())
    save(fig, ax, out, "S2")
    fig, ax = page(2, 3, 4.5)
    for row, name in zip(ax, ["accelerate", "decelerate"]):
        t = data.trace(name)
        times = np.arange(500, len(t["xy"]))
        row[0].plot(times, t["speed_gain"][times])
        row[0].set(xlabel="Time (ms)", ylabel="Speed gain", title=name.capitalize())
        angle = np.angle(np.exp(1j * (t["internal_hd"][times] - t["heading"][times])))
        row[1].plot(times, np.degrees(angle), lw=0.7)
        row[1].set(xlabel="Time (ms)", ylabel="HD offset (°)")
        row[2].plot(
            times, np.linalg.norm(t["decoded"][times] - t["xy"][times], axis=1), lw=0.7
        )
        row[2].set(xlabel="Time (ms)", ylabel="GC distance from animal")
    save(fig, ax, out, "S2-speed-ramps")
    fig, ax = page(1, 2, 2.6)
    for a, key, label in zip(
        ax.flat,
        ["excursion_phase", "excursion_physical"],
        ["Phase length", "Physical length"],
    ):
        ratio, y, _ = data.series("spacing-", "ratio", key)
        line(
            a,
            1 / ratio,
            y / y[np.argmax(ratio)],
            "Relative grid spacing",
            f"{label} / smallest module",
        )
    save(fig, ax, out, "S3")
    fig, ax = page(1, 3, 2.8)
    path(ax[0, 0], straight, slice(2000, 2400))
    sl = slice(2000, 2400)
    loc = straight["decoded"][sl]
    outward = np.gradient(np.linalg.norm(loc - straight["xy"][sl], axis=1)) > 0
    for mask, color, label in [
        (outward, ORANGE, "Outward"),
        (~outward, BLUE, "Inward"),
    ]:
        ax[0, 1].scatter(*loc[mask].T, s=3, color=color, label=label)
    ax[0, 1].legend()
    ax[0, 1].set(xlabel="x", ylabel="y", aspect="equal")
    legacy = np.genfromtxt(data.root / "straight_seed0/cycles.csv", delimiter=",", names=True)
    ax[0, 2].bar(
        ["Outward", "Inward"],
        [legacy["outward_rate"].mean(), legacy["inward_rate"].mean()],
        color=[ORANGE, BLUE],
    )
    ax[0, 2].set_ylabel("Mean peak GC rate")
    save(fig, ax, out, "S4")
    fig, ax = page(1, 3, 2.7)
    d = data.trace("adaptation-off")
    offset(ax[0, 0], d)
    path(ax[0, 1], d)
    t = np.arange(2000, 3000)
    for j, label in enumerate("xy"):
        ax[0, 2].plot(t - 2000, d["decoded"][t, j] - d["xy"][t, j], label=label)
    ax[0, 2].set(xlabel="Time (ms)", ylabel="Position error")
    ax[0, 2].legend()
    save(fig, ax, out, "S5")

    fig, ax = page(3, 3, 6.5)
    keys = [
        "gc_adaptation",
        "hd_adaptation",
        "theta_gc",
        "theta_hd",
        "gc_connection_noise",
        "hd_connection_noise",
        "phase_offset",
        "speed",
    ]
    spans = []
    for a, key in zip(ax.flat, keys):
        x, y, _ = data.series("sensitivity-" + key + "-", key, "alternation")
        line(a, 200 * x / x[-1] - 100, y, "Change from reference (%)", "Alternation")
        a.set_title(key.replace("_", " "))
        spans.append(np.ptp(y))
    ax[2, 2].barh(range(len(keys)), spans)
    ax[2, 2].set(
        yticks=range(len(keys)),
        yticklabels=[k.replace("_", " ") for k in keys],
        xlabel="Score range",
    )
    save(fig, ax, out, "S7")


def representative_skipping_fit(phase_dir):
    """Select the observed CCW strong-theta fit nearest the seed median."""
    with (phase_dir / "fits.csv").open() as stream:
        fits = sorted(
            (float(r["clcc"]), int(r["seed"]))
            for r in csv.DictReader(stream)
            if r["condition"] == "skipping" and float(r["theta"]) == 0.28
            and r["direction"] == "CCW" and r["frame"] == "physical"
        )
    if not fits:
        raise ValueError(f"No strong-theta CCW skipping fits in {phase_dir}")
    # For even n the two middle observations are equidistant. Use the lower one.
    return fits[(len(fits) - 1) // 2]


def plot_spike_phase(ax, heading_rad, phase_rad):
    heading, phase = np.degrees(heading_rad), np.degrees(phase_rad)
    ax.scatter(np.tile(heading, 2), np.r_[phase, phase + 360],
               s=0.4, alpha=0.4, color=".14", rasterized=True)
    ax.axvline(0, ls="--", lw=0.6, color=ORANGE)
    ax.set(xlabel="Head direction (°)", ylabel="Theta phase (°)",
           xlim=(-90, 90), xticks=(-90, 0, 90), ylim=(0, 720), yticks=(0, 360, 720))


def single_cells(data, out):
    root = data.root / "hd"
    phase_dir = root / "author-phase"
    if not (phase_dir / "summary.csv").is_file():
        raise FileNotFoundError(f"Generate Fig. 5/7 phase data with python author_phase.py --out {phase_dir}")
    example_clcc, example_seed = representative_skipping_fit(phase_dir)
    examples = {name: [] for name in ("classic", "rhythmic", "skipping")}
    with gzip.open(phase_dir / "events.csv.gz", "rt") as stream:
        for event in csv.DictReader(stream):
            name = event["condition"]
            seed = example_seed if name == "skipping" else 0
            if (int(event["seed"]) == seed and event["direction"] == "CCW" and
                    (name != "skipping" or float(event["theta"]) == 0.28)):
                examples[name].append((float(event["heading_rad"]), float(event["phase_rad"])))
    fig, ax = page(3, 5, 6)
    fig.set_figwidth(WIDTH, forward=False)
    for i, group in enumerate(["classic", "rhythmic", "skipping"]):
        t = np.load(root / f"{group}.npz")
        a, b, c, d, e = ax[i]
        slot = a.get_subplotspec()
        a.remove()
        a = ax[i, 0] = fig.add_subplot(slot, projection="polar")
        angle, rate = t["angle"], t["tuning"][50]
        a.plot(np.r_[angle, angle[0]], np.r_[rate, rate[0]], lw=1, color="#489cac")
        a.set_thetagrids([0, 90, 180, 270])
        a.set_rticks([round(float(rate.max()) / 2, 2)])
        a.set_title(f"{group.capitalize()} rate")
        b.plot(np.degrees(t["fixed_hd"][-1000:]), color=".2", lw=0.7)
        b.plot(np.degrees(t["fixed_internal"][-1000:]), lw=0.7, color=BLUE)
        b.set(xlabel="Time (ms)", ylabel="Internal HD (°)")
        c.plot(1000 * t["lag"], t["ac"], lw=0.8, color=".12")
        c.set(xlabel="Lag (ms)", ylabel="ACG")
        d.plot(np.degrees(t["heading"][-1000:]), ".", ms=0.8, color=".2")
        d.plot(np.degrees(t["internal"][-1000:]), ".", ms=0.8, color=BLUE)
        d.set(xlabel="Time (ms)", ylabel="Turning HD (°)")
        heading, phase = np.asarray(examples[group]).T
        plot_spike_phase(e, heading, phase)
        if group == "skipping":
            e.set_title(f"Seed {example_seed}\nCLCC {example_clcc:.4f}")
    save(fig, ax, out, "figure5")
    fig, ax = page(1, 3, 2.6)
    series = [
        np.load(root / f"{g}.npz")["width_deg"]
        for g in ["classic-width-control", "rhythmic", "skipping"]
    ]
    ax[0, 0].boxplot(series, tick_labels=["Classic\n(no adaptation)", "Rhythmic", "Skipping"])
    ax[0, 0].set_ylabel("Tuning width, 4σ (°)")
    for g, color in [("rhythmic", "#944ba4"), ("skipping", "#32a9cf")]:
        t = np.load(root / f"{g}-offset-scan.npz")
        mean = np.nanmean(t["index"], axis=0)
        sd = np.nanstd(t["index"], axis=0)
        ax[0, 1].plot(t["offsets_deg"], mean, "o-", color=color, ms=3, label=g)
        ax[0, 1].fill_between(t["offsets_deg"], mean - sd, mean + sd, color=color, alpha=0.15)
    ax[0, 1].set(xlabel="Offset (°)", ylabel="Skipping index")
    ax[0, 1].legend()
    for name in ["classic", "rhythmic", "skipping"]:
        t = np.load(root / f"{name}.npz")
        ax[0, 2].plot(t["offsets_deg"], t["skipping"], "o-", ms=3, label=name)
    ax[0, 2].set(xlabel="Offset (°)", ylabel="Skipping index", title="Seed 0")
    ax[0, 2].legend(frameon=False)
    save(fig, ax, out, "figure5-width-and-skipping")
    with (root / "cells.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["type"].startswith("septal-")]
    fig, ax = page(2, 3, 5)
    fig.set_figwidth(WIDTH, forward=False)
    line(ax[0, 0], [float(r["septal_gain"]) for r in rows],
         [float(r["tsi_at_36_deg"]) for r in rows], "HD septal gain", "Skipping index (36° offset)")
    ax[0, 0].invert_xaxis()
    with (phase_dir / "summary.csv").open() as stream:
        curve = [r for r in csv.DictReader(stream)
                 if (r["series"], r["condition"], r["direction"], r["frame"]) ==
                    ("shared", "skipping", "CCW", "physical")]
    line(ax[0, 1], [float(r["theta"]) for r in curve],
         np.array([float(r["mean_clcc"]) for r in curve]), "HD septal gain",
         "Circular-linear correlation", np.array([float(r["sd_clcc"]) for r in curve]))
    ax[0, 1].set_xticks([float(r["theta"]) for r in curve])
    ax[0, 1].invert_xaxis()
    t = np.load(root / "septal-0.npz")
    plot_spike_phase(ax[0, 2], t["spike_hd"], t["phase"])
    for a, name, label in zip(
        ax[1],
        ["low-on-10", "low-off-10", "low-off-45"],
        ["Low speed, theta on", "Theta off, gain 10", "Theta off, gain 45 (extrapolated)"],
    ):
        path(a, data.trace(name), slice(2000, 3000))
        a.set_title(label)
    save(fig, ax, out, "figure7")
    fig, ax = page(3, 4, 6)
    for row, i in zip(ax, [7, 3, 0]):
        t = np.load(root / f"septal-{i}.npz")
        row[0].plot(np.degrees(t["fixed_internal"][-1000:]), lw=0.7)
        row[0].set(
            xlabel="Time (ms)",
            ylabel="Internal HD (°)",
            title=f"HD septal gain {float(rows[i]['septal_gain']):.2f}",
        )
        row[1].plot(t["lag"] * 1000, t["ac"])
        row[1].set(xlabel="Lag (ms)", ylabel="Fixed-head ACG")
        row[2].plot(np.degrees(t["heading"][-1000:]), ".", ms=0.8, color=".2")
        row[2].plot(np.degrees(t["internal"][-1000:]), ".", ms=0.8, color=BLUE)
        row[2].set(xlabel="Time (ms)", ylabel="Turning HD (°)")
        plot_spike_phase(row[3], t["spike_hd"], t["phase"])
    save(fig, ax, out, "figure7-HD-attenuation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    p.add_argument("--cycle-readout", choices=("common", "legacy-window"), default="common",
                   help="Paired cycle angles for Fig. 2; source curves and S4 retain their named estimators.")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = Results(args.results, args.cycle_readout)
    population(data, args.out)
    single_cells(data, args.out)
