"""Render model results at their computed values; input folders are produced by sweeps.py."""

import argparse
import csv
import json
import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from measurements import measure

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


def page(rows, cols, height):
    return plt.subplots(
        rows, cols, figsize=(WIDTH, height), squeeze=False, layout="constrained"
    )


def save(fig, axes, out, name):
    for i, ax in enumerate(axes.flat):
        ax.annotate(
            string.ascii_uppercase[i],
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 17),
            textcoords="offset points",
            ha="left",
            va="bottom",
            weight="bold",
            annotation_clip=False,
        )
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


class Results:
    def __init__(self, root):
        self.root = root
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
                item["metrics"].update(measure(path.parent))
            self.records.append(item)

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
    ax.plot(x, y, "o-", ms=3, lw=1, color=BLUE)
    if sd is not None:
        ax.fill_between(x, y - sd, y + sd, color=BLUE, alpha=0.16)
    ax.set(xlabel=xlabel, ylabel=ylabel)


def path(ax, trace, sl=slice(2000, None)):
    xy = trace["xy"][sl]
    loc = trace["decoded"][sl]
    ax.plot(*xy.T, color=".4", lw=1)
    ax.scatter(*loc.T, c=trace["gc_peak"][sl], cmap="BuPu", s=2, rasterized=True)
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
    rows = np.genfromtxt(
        data.root / "straight_seed0/cycles.csv", delimiter=",", names=True
    )
    ax[2, 0].scatter(rows["hd_deg"], rows["gc_deg"], s=10)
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
    save(fig, ax, out, "figure2")
    fig, ax = page(1, 2, 2.9)
    _, h, _ = data.series("hd_adaptation-", "hd_adaptation", "published_hd_deg")
    _, g, _ = data.series("hd_adaptation-", "hd_adaptation", "published_gc_deg")
    line(ax[0, 0], h, g, "Direction sweep (°)", "Location sweep (°)")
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
    path(ax[0, 0], data.trace("speed-0"))
    path(ax[0, 1], data.trace("speed-9"))
    for a, (key, label) in zip(
        ax.flat[2:],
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
    _, hd, _ = data.series("gc_adaptation-", "gc_adaptation", "hd_deg")
    m, gc, _ = data.series("gc_adaptation-", "gc_adaptation", "gc_deg")
    _, reach, _ = data.series("gc_adaptation-", "gc_adaptation", "reach")
    x, y, _ = data.series("hd_adaptation-", "hd_adaptation", "hd_deg")
    line(ax[0, 0], x, y, "HD adaptation gain", "HD angle (°)")
    line(ax[0, 1], m, gc - hd, "GC adaptation gain", "GC − HD angle (°)")
    line(ax[0, 2], m, gc, "GC adaptation gain", "GC angle (°)")
    line(ax[1, 0], m, reach, "GC adaptation gain", "Reach at fixed spacing")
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
            y / y[-1],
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
    ax[0, 2].bar(
        ["Outward", "Inward"],
        [rows["outward_rate"].mean(), rows["inward_rate"].mean()],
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


def single_cells(data, out):
    root = data.root / "hd"
    fig, ax = page(3, 5, 6)
    for i, group in enumerate(["classic", "rhythmic", "skipping"]):
        t = np.load(root / f"{group}.npz")
        a, b, c, d, e = ax[i]
        a.plot(np.degrees(t["angle"]), t["tuning"][50])
        a.set(xlabel="Heading (°)", ylabel=f"{group.capitalize()} rate")
        b.plot(np.degrees(t["fixed_internal"][-1000:]), lw=0.7)
        b.set(xlabel="Time (ms)", ylabel="Internal HD (°)")
        c.plot(1000 * t["lag"], t["ac"], lw=0.8)
        c.set(xlabel="Lag (ms)", ylabel="ACG")
        d.scatter(
            np.degrees(t["spike_hd"]),
            np.degrees(t["phase"]),
            s=0.4,
            alpha=0.4,
            rasterized=True,
        )
        d.set(xlabel="Turning angle (°)", ylabel="Theta phase (°)")
        line(e, t["offsets_deg"], t["skipping"], "Offset (°)", "Skipping index")
    save(fig, ax, out, "figure5")
    fig, ax = page(1, 2, 2.6)
    series = [
        np.load(root / f"{g}.npz")["width_deg"]
        for g in ["classic-width-control", "rhythmic", "skipping"]
    ]
    ax[0, 0].boxplot(series, tick_labels=["Classic", "Rhythmic", "Skipping"])
    ax[0, 0].set_ylabel("Tuning width, 4σ (°)")
    for g in ["rhythmic", "skipping"]:
        t = np.load(root / f"{g}-offset-scan.npz")
        mean = np.nanmean(t["index"], axis=0)
        sd = np.nanstd(t["index"], axis=0)
        ax[0, 1].plot(t["offsets_deg"], mean, "o-", label=g)
        ax[0, 1].fill_between(t["offsets_deg"], mean - sd, mean + sd, alpha=0.15)
    ax[0, 1].set(xlabel="Offset (°)", ylabel="Skipping index")
    ax[0, 1].legend()
    save(fig, ax, out, "figure5-width-and-skipping")
    with (root / "cells.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["type"].startswith("septal-")]
    fig, ax = page(2, 3, 5)
    for a, key, label in zip(
        ax[0, :2],
        ["tsi_at_36_deg", "clcc"],
        ["Skipping index (36° offset)", "Circular-linear correlation"],
    ):
        line(
            a,
            [float(r["septal_gain"]) for r in rows],
            [float(r[key]) for r in rows],
            "HD septal gain",
            label,
        )
    t = np.load(root / "septal-0.npz")
    ax[0, 2].scatter(
        np.degrees(t["spike_hd"]), np.degrees(t["phase"]), s=0.5, rasterized=True
    )
    ax[0, 2].set(xlabel="Turning angle (°)", ylabel="Theta phase (°)")
    for a, name in zip(ax[1], ["straight", "smooth", "strong"]):
        path(a, data.trace(name), slice(2000, 3000))
        a.set_title(name.capitalize())
    save(fig, ax, out, "figure7")
    fig, ax = page(3, 3, 6)
    for row, i in zip(ax, [7, 3, 0]):
        t = np.load(root / f"septal-{i}.npz")
        row[0].plot(np.degrees(t["fixed_internal"][-1000:]), lw=0.7)
        row[0].set(
            xlabel="Time (ms)",
            ylabel="Internal HD (°)",
            title=f"HD septal gain {i * 0.04:.2f}",
        )
        row[1].plot(t["lag"] * 1000, t["ac"])
        row[1].set(xlabel="Lag (ms)", ylabel="Fixed-head ACG")
        row[2].scatter(
            np.degrees(t["spike_hd"]), np.degrees(t["phase"]), s=0.4, rasterized=True
        )
        row[2].set(xlabel="Turning angle (°)", ylabel="Theta phase (°)")
    save(fig, ax, out, "figure7-HD-attenuation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = Results(args.results)
    population(data, args.out)
    single_cells(data, args.out)
