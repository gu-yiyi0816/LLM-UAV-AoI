"""Draw the simulation figures of the paper from stored results.

    python scripts/plot_figures.py                                         all figures, results of the paper
    python scripts/plot_figures.py fleet threshold                         two of the figures
    python scripts/plot_figures.py fleet --results results/reproduced      results of your own evaluation
    python scripts/plot_figures.py convergence --curves runs               validation curves of your own training

The figures are named convergence, fleet, threshold, packet, and trajectories, and they are written to the folder
figures/ as PDF and PNG.
"""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as patheffects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon, Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from uav_aoi.experiments import (AOI_THRESHOLDS, COMPARED, FLEET_SIZES, PACKET_SIZES, SEEDS, Case, average,  # noqa: E402
                                 read_table)
from uav_aoi.regions import REGIONS, load_pois  # noqa: E402

REGION_NAMES = {"beijing": "Beijing", "san_francisco": "San Francisco", "porto": "Porto"}
SCHEME_STYLE = {    # label, color, marker, line style
    "llm_guided_drl": ("LLM-guided-DRL", "#1f77b4", "s", "-"),
    "transformer_drl": ("DRL", "#d62728", "o", "-"),
    "es_priority": ("ES-Priority", "#9467bd", "D", "-."),
    "cluster_rr": ("Cluster-RR", "#2ca02c", "^", "--"),
    "max_aoi": ("Max-AoI", "#ff7f0e", "v", "--"),
    "bd_greedy": ("BD-Greedy", "#8c564b", "P", ":"),
    "random": ("Random", "#7f7f7f", "x", ":"),
}
METRIC_LABELS = {
    "kappa": r"Threshold-AoI Cost ($\kappa$)",
    "chi": r"Threshold-Violation Ratio ($\chi$)",
    "zeta": r"Data Collection Ratio ($\zeta$)",
    "xi": r"Propulsion-Energy Ratio ($\xi$)",
}
LEGEND_BOX = dict(frameon=True, fancybox=False, framealpha=1.0, facecolor="white", edgecolor="black",
                  borderaxespad=0.0, handlelength=1.6, handletextpad=0.35, labelspacing=0.18, borderpad=0.3)

# All lengths are typographic points (1/72 inch). The figures are drawn at their printed size.
PANEL_HEIGHT, GAP, CAPTION_HEIGHT = 131.5, 3.0, 14.0
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_BOTTOM, MARGIN_TOP = 31.5, 7.0, 25.5, 4.0


class Canvas:
    """A figure whose parts are placed in points from its lower left corner."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.figure = plt.figure(figsize=(width / 72, height / 72))

    def axes(self, x, y, width, height):
        return self.figure.add_axes([x / self.width, y / self.height, width / self.width, height / self.height])

    def text(self, x, y, text, size):
        self.figure.text(x / self.width, y / self.height, text, ha="center", va="baseline", fontsize=size)

    def legend(self, handles, y, columns, **options):
        """Legend that is centered at the height y."""
        legend = self.figure.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y / self.height),
                                    ncol=columns, **{**LEGEND_BOX, **options})
        legend.get_frame().set_linewidth(0.5)

    def save(self, path):
        self.figure.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
        self.figure.savefig(path.with_suffix(".png"), dpi=300)
        plt.close(self.figure)
        print(path.with_suffix(".pdf"))


def set_style(label, tick, legend, axes_width):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": axes_width,
        "axes.labelsize": label, "xtick.labelsize": tick, "ytick.labelsize": tick, "legend.fontsize": legend,
    })


def set_value_axis(axes, values):
    """Limits of the vertical axis on labeled ticks around the data."""
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(min(values), max(values))
    lower = max(t for t in ticks if t <= min(values) + 1e-12)
    upper = min(t for t in ticks if t >= max(values) - 1e-12)
    axes.set_ylim(lower, upper)
    axes.set_yticks([t for t in ticks if lower <= t <= upper])


def legend_height(rows, size):
    return rows * size * 1.25 + (rows - 1) * 0.18 * size + 0.6 * size + 2


# ---------------------------------------------------------------------- training curves

def read_curve(path):
    """Training steps and validation costs of one training run."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    return [int(row["step"]) for row in rows], [float(row["kappa"]) for row in rows]


def draw_convergence(curves, path):
    """Validation cost during training, averaged over the training runs and 15 validations."""
    set_style(label=24, tick=18, legend=16, axes_width=1.25)
    canvas = Canvas(518.4, 378)
    axes = canvas.axes(0.155 * 518.4, 0.165 * 378, 0.82 * 518.4, 0.8 * 378)
    values = []
    for region, short, line in (("san_francisco", "SF", "-"), ("beijing", "BJ", "--")):
        for scheme in ("transformer_drl", "llm_guided_drl"):
            runs = [read_curve(curves / (Case(scheme, region, seed=seed).policy + ".csv")) for seed in SEEDS]
            steps, mean = runs[0][0], np.mean([costs for _, costs in runs], axis=0)
            smooth = [mean[max(0, i - 7):i + 8].mean() for i in range(len(mean))]
            label, color, _, _ = SCHEME_STYLE[scheme]
            axes.plot(steps, smooth, label="%s-%s" % (short, label), color=color, linestyle=line, linewidth=2.6,
                      zorder=5)
            values += smooth
    axes.set_xlim(0, 4e6)
    axes.set_xticks(np.arange(0, 4.01e6, 0.5e6), ["%g" % v for v in np.arange(0, 4.01, 0.5)])
    axes.text(1.0, -0.115, r"$\times 10^{6}$", transform=axes.transAxes, ha="right", va="top", fontsize=18)
    set_value_axis(axes, values)
    axes.set_xlabel("Training Steps")
    axes.set_ylabel(METRIC_LABELS["kappa"])
    axes.grid(True, color="#d0d0d0", linewidth=0.62, alpha=0.75)
    axes.tick_params(direction="in", length=5.5, width=1.1, top=True, right=True)
    axes.tick_params(axis="x", pad=9)
    axes.tick_params(axis="y", pad=8)
    legend = axes.legend(loc="upper right", bbox_to_anchor=(0.988, 0.988), **LEGEND_BOX)
    legend.get_frame().set_linewidth(1.29)
    canvas.save(path)


# ---------------------------------------------------------------------- parameter sweeps

def draw_sweep(table, path, parameter, points, label, metrics, panel_width, legend_columns, tick_step=1, tick="%d"):
    """Metrics of all schemes over one parameter. One row of panels per region, one column per metric."""
    set_style(label=9, tick=7, legend=7, axes_width=0.5)
    strip = legend_height(-(-len(COMPARED) // legend_columns), 7)
    row = PANEL_HEIGHT + CAPTION_HEIGHT
    canvas = Canvas(len(metrics) * (panel_width + GAP) - GAP, 2 * row + strip)
    for i, region in enumerate(("beijing", "san_francisco")):
        bottom = (1 - i) * row + CAPTION_HEIGHT
        for j, metric in enumerate(metrics):
            axes = canvas.axes(j * (panel_width + GAP) + MARGIN_LEFT, bottom + MARGIN_BOTTOM,
                               panel_width - MARGIN_LEFT - MARGIN_RIGHT, PANEL_HEIGHT - MARGIN_BOTTOM - MARGIN_TOP)
            values = []
            for order, scheme in enumerate(COMPARED):
                curve = [average(table, replace(Case(scheme, region), **{parameter: x}))[metric] for x in points]
                name, color, marker, line = SCHEME_STYLE[scheme]
                axes.plot(points, curve, label=name, color=color, marker=marker, linestyle=line, linewidth=1.0,
                          markersize=3.3, markeredgewidth=0.4, zorder=len(COMPARED) - order, clip_on=False)
                values += curve
            axes.set_xlim(points[0], points[-1])
            axes.set_xticks(points[::tick_step], [tick % x for x in points[::tick_step]])
            set_value_axis(axes, values)
            axes.set_xlabel(label, labelpad=2)
            axes.set_ylabel(METRIC_LABELS[metric], labelpad=2)
            axes.grid(True, color="#d0d0d0", linewidth=0.25, alpha=0.75)
            axes.tick_params(direction="in", length=2.2, width=0.45, top=True, right=True)
            axes.tick_params(axis="x", pad=3.2)
            axes.tick_params(axis="y", pad=2.6)
        canvas.text(canvas.width / 2, bottom - 9, "(%s) %s." % ("ab"[i], REGION_NAMES[region]), 8)
    canvas.legend(axes.get_lines(), canvas.height - strip / 2, legend_columns, columnspacing=1.2)
    canvas.save(path)


# ---------------------------------------------------------------------- trajectory maps

MAP_HEIGHT, MAP_LEFT, MAP_RIGHT, MAP_BOTTOM, MAP_TOP = 84.0, 25.0, 4.0, 21.5, 21.5
UAV_STYLE = (("#1f77b4", "-"), ("#2ca02c", (0, (4.0, 1.6))), ("#9467bd", (0, (4.0, 1.4, 1.0, 1.4))))
GREY, ORANGE = "#6e6e6e", "#e67e00"
DASHES = (0, (3.0, 1.8))
# Outlying groups of PoIs that the maps mark by rectangles (x0, y0, x1, y1) in km
OUTLYING = {
    "beijing": [(6.75, 0.10, 7.78, 2.70)],
    "san_francisco": [(3.10, 0.02, 5.50, 0.65), (0.85, 3.45, 2.55, 4.42)],
    "porto": [(5.55, 0.22, 6.97, 2.97)],
}


def draw_map(axes, mission):
    """Paths of the UAVs and service state of the PoIs at the end of one mission."""
    region = REGIONS[mission["region"]]
    pois = load_pois(mission["region"]).positions / 10.0        # km
    collected, over = (np.isin(np.arange(len(pois)), mission[key]) for key in ("collected", "over_threshold"))
    axes.set_xlim(0, region.size[0] / 10.0)
    axes.set_ylim(0, region.size[1] / 10.0)
    axes.set_xticks(range(int(region.size[0] / 10.0) + 1))
    axes.set_yticks(range(int(region.size[1] / 10.0) + 1))
    axes.grid(True, color="#d8d8d8", linewidth=0.25)
    axes.set_axisbelow(True)
    axes.tick_params(direction="in", length=2.0, width=0.45, top=True, right=True, pad=2.2)
    axes.set_xlabel("x (km)", labelpad=1.2)
    axes.set_ylabel("y (km)", labelpad=1.6)
    for zone in region.no_fly_zones:
        axes.add_patch(Polygon(np.array(zone) / 10.0, facecolor="#dcdcdc", edgecolor="#9a9a9a", linewidth=0.3, zorder=1))
    paths = [np.array(path) / 10.0 for path in mission["paths"]]
    for path, (color, line) in zip(paths, UAV_STYLE):
        axes.plot(path[:, 0], path[:, 1], color=color, linestyle=line, linewidth=0.6, zorder=2)
        axes.scatter(*path[0], s=12, marker="^", facecolors="white", edgecolors="black", linewidths=0.45, zorder=7)
        axes.scatter(*path[-1], s=24, marker="*", facecolors=color, edgecolors="black", linewidths=0.35, zorder=8)
    axes.scatter(*pois[collected].T, s=3.2, c=GREY, edgecolors="white", linewidths=0.2, zorder=4)
    axes.scatter(*pois[over].T, s=15, marker="s", facecolors="none", edgecolors=ORANGE, linewidths=0.65, zorder=5)
    crosses = axes.scatter(*pois[~collected].T, s=9, marker="x", c="black", linewidths=0.8, zorder=6)
    crosses.set_path_effects([patheffects.withStroke(linewidth=1.4, foreground="white")])

    marked = np.zeros(len(pois), dtype=bool)
    for x0, y0, x1, y1 in OUTLYING[mission["region"]]:
        marked |= (pois[:, 0] >= x0) & (pois[:, 0] <= x1) & (pois[:, 1] >= y0) & (pois[:, 1] <= y1)
        axes.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, linewidth=0.7, linestyle=DASHES, zorder=9))
    group = "Outlying group%s" % ("s" if len(OUTLYING[mission["region"]]) > 1 else "")
    rows = [(group, np.mean(np.array(mission["poi_kappa"])[marked]), np.mean(np.array(mission["poi_chi"])[marked]), 7),
            (SCHEME_STYLE[mission["scheme"]][0], mission["metrics"]["kappa"], mission["metrics"]["chi"], 8)]
    height = 2.6
    for name, kappa, chi, size in rows:
        axes.annotate(r"%s: $\kappa=%.2f$, $\chi=%.3f$" % (name, kappa, chi), xy=(0.5, 1.0), xycoords="axes fraction",
                      xytext=(0, height), textcoords="offset points", ha="center", va="bottom", fontsize=size)
        height += 1.22 * size
    for spine in axes.spines.values():
        spine.set_zorder(12)


def map_legend():
    def marker(symbol, size, label, **style):
        return Line2D([], [], linestyle="none", marker=symbol, markersize=size ** 0.5, label=label, **style)

    return [
        marker("o", 3.2, "Collected PoI", markerfacecolor=GREY, markeredgecolor="white", markeredgewidth=0.2),
        marker("x", 9, "Uncollected PoI", color="black", markeredgewidth=0.8),
        marker("s", 15, "Over-threshold PoI", markerfacecolor="none", markeredgecolor=ORANGE, markeredgewidth=0.65),
        Line2D([], [], color="black", linestyle=DASHES, linewidth=0.7, label="Outlying PoI group"),
        *(Line2D([], [], color=color, linestyle=line, linewidth=0.6, label="UAV-%d" % (u + 1))
          for u, (color, line) in enumerate(UAV_STYLE)),
        marker("^", 12, "Start", markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.45),
        marker("*", 24, "End", markerfacecolor="#bdbdbd", markeredgecolor="black", markeredgewidth=0.35),
        Patch(facecolor="#dcdcdc", edgecolor="#9a9a9a", linewidth=0.3, label="Obstacle"),
    ]


def draw_trajectories(results, path):
    """One column of maps per region with DRL above the LLM-guided DRL."""
    set_style(label=9, tick=7, legend=7, axes_width=0.5)
    widths = {name: MAP_HEIGHT * region.size[0] / region.size[1] for name, region in REGIONS.items()}
    strip, panel = legend_height(1, 7), MAP_BOTTOM + MAP_HEIGHT + MAP_TOP
    canvas = Canvas(sum(widths.values()) + 3 * (MAP_LEFT + MAP_RIGHT) + 2 * GAP, CAPTION_HEIGHT + 2 * panel + strip)
    x = 0.0
    for i, (region, width) in enumerate(widths.items()):
        for j, scheme in enumerate(("llm_guided_drl", "transformer_drl")):
            mission = json.loads((results / "trajectories" / ("%s_%s.json" % (region, scheme))).read_text())
            draw_map(canvas.axes(x + MAP_LEFT, CAPTION_HEIGHT + j * panel + MAP_BOTTOM, width, MAP_HEIGHT), mission)
        canvas.text(x + (MAP_LEFT + width + MAP_RIGHT) / 2, 5, "(%s) %s." % ("abc"[i], REGION_NAMES[region]), 8)
        x += MAP_LEFT + width + MAP_RIGHT + GAP
    canvas.legend(map_legend(), canvas.height - strip / 2, 10, handletextpad=0.3, columnspacing=0.72)
    canvas.save(path)


FIGURES = ("convergence", "fleet", "threshold", "packet", "trajectories")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*", metavar="figure", help=", ".join(FIGURES) + " (default: all)")
    parser.add_argument("--results", type=Path, default=Path("results/paper"))
    parser.add_argument("--curves", type=Path, help="folder of the validation curves (default: <results>/validation)")
    parser.add_argument("--output", type=Path, default=Path("figures"))
    arguments = parser.parse_args()
    if not set(arguments.figures) <= set(FIGURES):
        parser.error("the figures are named " + ", ".join(FIGURES))
    arguments.output.mkdir(parents=True, exist_ok=True)
    table = read_table(arguments.results / "metrics.csv")
    for name in arguments.figures or FIGURES:
        path = arguments.output / name
        if name == "convergence":
            draw_convergence(arguments.curves or arguments.results / "validation", path)
        elif name == "fleet":
            draw_sweep(table, path, "num_uavs", FLEET_SIZES, r"Number of UAVs $U$", ("kappa", "chi", "zeta"), 169, 7)
        elif name == "threshold":
            draw_sweep(table, path, "aoi_threshold", AOI_THRESHOLDS, r"AoI Threshold $\Gamma$ (slots)", ("kappa", "chi"),
                       123.5, 4, tick_step=2)
        elif name == "packet":
            draw_sweep(table, path, "packet_size", PACKET_SIZES, r"Packet Size $\Delta$ (Mb)", ("kappa", "zeta", "xi"),
                       169, 7, tick="%.1f")
        else:
            draw_trajectories(arguments.results, path)


if __name__ == "__main__":
    main()
