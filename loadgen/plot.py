#!/usr/bin/env python3
"""Draws the README's load-test charts from the sweep results.

    python3 loadgen/plot.py        # needs matplotlib

Reads loadgen/results.json (k6 on this Mac) and loadgen/results-daytona.json
(k6 in a Daytona sandbox) and writes three PNGs to loadgen/plots/. A row's
optional "peak_footprint_gib" feeds the memory panel; run.py does not record
it (the footprint was sampled with macOS `footprint` during the sweep).
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "loadgen", "plots")

SURFACE = "#ffffff"
INK = "#191919"        # titles, direct labels
INK_2 = "#666666"      # ticks, axis labels, legend, reference lines
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, always in this order
KV_BLOCK_GIB = 2 / 1024                     # one KV pool block is 2 MiB

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 5,
    "ytick.major.pad": 4,
})


def load(name):
    with open(os.path.join(ROOT, "loadgen", name)) as f:
        return sorted(json.load(f), key=lambda r: r["vus"])


def users_axis(ax, users):
    """Log-2 user axis with a tick at each level and room on the right for end labels."""
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(users))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(users[0] / 1.25, users[-1] * 2.4)


def line(ax, xs, ys, slot, end_label=None, dy=0, name=None):
    """A 2 px line with ringed markers; the optional end label sits beside the last point."""
    points = [(x, y) for x, y in zip(xs, ys) if y is not None]
    px, py = zip(*points)
    ax.plot(px, py, color=SERIES[slot], lw=1.6, solid_joinstyle="round", solid_capstyle="round",
            marker="o", ms=6, mfc=SERIES[slot], mec=SURFACE, mew=1.5, zorder=3, label=name)
    if end_label:
        ax.annotate(end_label, (px[-1], py[-1]), xytext=(7, dy), textcoords="offset points",
                    ha="left", va="center", color=INK, fontsize=9)


def reference(ax, y, label, side="right"):
    """A dashed limit line that carries its name and number."""
    ax.axhline(y, color=INK_2, lw=1.1, ls=(0, (6, 4)), zorder=2)
    x, ha = (1.0, "right") if side == "right" else (0.0, "left")
    ax.annotate(label, (x, y), xycoords=("axes fraction", "data"), xytext=(0, 3),
                textcoords="offset points", ha=ha, va="bottom", color=INK_2, fontsize=8.5)


def sweep_chart(rows, path, show_itl_target=False):
    users = [r["vus"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8))
    (thr, ttft), (itl, mem) = axes

    line(thr, users, [r["total_tokens_per_second"] for r in rows], 0,
         "Total %.1f" % rows[-1]["total_tokens_per_second"])
    line(thr, users, [r["client_tokens_per_second"]["p50"] for r in rows], 1,
         "Per request %.1f" % rows[-1]["client_tokens_per_second"]["p50"])
    thr.set_title("Throughput")
    thr.set_ylabel("tok/s")
    thr.set_ylim(0, 70)

    for slot, q in enumerate(("p50", "p95")):
        values = [r["server_ttft_seconds"][q] for r in rows]
        line(ttft, users, values, slot, "%s %.1f" % (q, values[-1]))
    ttft.set_title("TTFT")
    ttft.set_ylabel("seconds")
    ttft.set_ylim(0, 21)

    if show_itl_target:
        reference(itl, 0.25, "p99 target 0.25")
    for slot, q in enumerate(("p50", "p95", "p99")):
        values = [r["server_itl_seconds"][q] for r in rows]
        line(itl, users, values, slot, "%s %.2f" % (q, values[-1]))
    itl.set_title("ITL")
    itl.set_ylabel("seconds")
    itl.set_ylim(0, 0.55)

    reference(mem, 36, "budget 36", side="left")
    footprint = [r.get("peak_footprint_gib") for r in rows]
    if any(v is not None for v in footprint):
        last = [v for v in footprint if v is not None][-1]
        line(mem, users, footprint, 0, "Footprint %g" % last, dy=-5)
    kv = [r["kv_blocks_used"] * KV_BLOCK_GIB for r in rows]
    line(mem, users, kv, 1, "KV in use %.1f" % kv[-1])
    mem.set_title("Memory")
    mem.set_ylabel("GiB")
    mem.set_ylim(0, 42)

    for ax in axes.flat:
        users_axis(ax, users)
    fig.supxlabel("Concurrent users", color=INK_2, fontsize=9)
    fig.tight_layout(h_pad=2.2, w_pad=3.0)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def sandbox_chart(mac, sandbox, path):
    users = [r["vus"] for r in mac]
    remote = {r["vus"]: r for r in sandbox}
    fig, (thr, req, itl) = plt.subplots(1, 3, figsize=(9, 3.1))

    line(thr, users, [r["total_tokens_per_second"] for r in mac], 0, name="k6 on the Mac")
    line(thr, users, [remote[u]["total_tokens_per_second"] for u in users], 1, name="k6 in the sandbox")
    thr.set_title("Throughput")
    thr.set_ylabel("tok/s")
    thr.set_ylim(0, 70)

    gap = [remote[r["vus"]]["client_request_seconds"]["p50"] - r["client_request_seconds"]["p50"]
           for r in mac]
    req.axhline(0, color=AXIS, lw=0.8, zorder=2)
    req.vlines(users, 0, gap, color=SERIES[0], lw=1.6, zorder=3)
    req.plot(users, gap, "o", ms=6, mfc=SERIES[0], mec=SURFACE, mew=1.5, zorder=4)
    top = max(range(len(gap)), key=lambda i: gap[i])
    req.annotate("+%.2f" % gap[top], (users[top], gap[top]), xytext=(0, 7), textcoords="offset points",
                 ha="center", va="bottom", color=INK, fontsize=9)
    req.set_title("Request p50, sandbox − Mac")
    req.set_ylabel("seconds")
    req.set_ylim(-0.45, 0.45)

    line(itl, users, [r["server_itl_seconds"]["p99"] for r in mac], 0)
    line(itl, users, [remote[u]["server_itl_seconds"]["p99"] for u in users], 1)
    itl.set_title("ITL p99")
    itl.set_ylabel("seconds")
    itl.set_ylim(0, 0.55)

    for ax in (thr, req, itl):
        users_axis(ax, users)
        ax.set_xlim(users[0] / 1.3, users[-1] * 1.3)
    # No surface ring on the legend keys: it would break the key line and read as a dashed reference line.
    keys = [Line2D([], [], color=SERIES[i], lw=1.6, marker="o", ms=5, mfc=SERIES[i], mew=0) for i in (0, 1)]
    fig.legend(keys, ["k6 on the Mac", "k6 in the sandbox"], loc="upper right", ncol=2, frameon=False,
               fontsize=9, labelcolor=INK_2, handlelength=1.8, columnspacing=1.6, bbox_to_anchor=(1.0, 1.0))
    fig.supxlabel("Concurrent users", color=INK_2, fontsize=9)
    fig.tight_layout(w_pad=3.0, rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    mac = load("results.json")
    sandbox = load("results-daytona.json")
    outputs = [os.path.join(OUT_DIR, name) for name in (
        "concurrency-mac.png", "concurrency-sandbox.png", "concurrency-daytona.png"
    )]
    sweep_chart(mac, outputs[0], show_itl_target=True)
    sandbox_chart(mac, sandbox, outputs[1])
    sweep_chart(sandbox, outputs[2])
    for path in outputs:
        print("wrote %s" % os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
