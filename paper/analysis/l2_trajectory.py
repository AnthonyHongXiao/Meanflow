"""Reproduce the L/2 diagnostic from the archived 42-checkpoint FID series."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EVAL = ROOT.parent / "reproduction/results/posttrain-t12-01/L-shared-boundary"
ARM = "l_imf_xt_w1_p50"


def read_table(name):
    with (DATA / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def series():
    """Check the bundled series and, in the full repository, the raw late evaluations."""
    rows = read_table("l2_120k.csv")
    assert [int(r["step"]) for r in rows] == sorted(set(range(0, 120001, 3000)) | {50040})
    assert all(int(r["samples_per_nfe"]) == 50176 for r in rows)
    scores = {int(r["step"]): tuple(float(r[f]) for f in ("fid1", "fid2", "h")) for r in rows}
    assert all(all(math.isfinite(v) and v > 0 for v in row) for row in scores.values())
    assert {t: h for t, (_, _, h) in scores.items() if h != .297585} == {
        0: .20, 3000: .224009, 6000: .25, 9000: .25, 12000: .25, 108000: .25,
    }
    release, = (r for r in read_table("starts.csv") if r["id"] == "L")
    assert scores[0] == tuple(float(release[f]) for f in ("fid1", "fid2", "h"))
    early = [r for r in read_table("imagenet.csv") if r["arm"] == ARM and int(r["step"]) <= 51000]
    assert {int(r["step"]) for r in early} == {s for s in scores if 0 < s <= 51000}
    for r in early:
        assert (r["base"], float(r["lr"]), float(r["p"]), float(r["beta"])) == ("iMF", 3e-6, .5, .1)
        assert int(r["samples"]) == 50176
        assert scores[int(r["step"])] == tuple(float(r[f]) for f in ("fid1", "fid2", "h"))
    if EVAL.is_dir():
        assert (EVAL / "L2-120k.csv").read_bytes() == (DATA / "l2_120k.csv").read_bytes()
        for s, (f1, f2, h) in scores.items():
            if s < 51000:
                continue
            raw = json.loads((EVAL / f"step-{s:07d}.json").read_text(encoding="utf-8"))
            assert raw["step"] == s and raw["arm"] == ARM
            assert raw["scorer"] == "zhuyu-8x128x49-fp32-adm"
            selected = {entry["nfe"]: entry["selected"] for entry in raw["rows"]}
            for n, grid, fid in [(1, [1, 0], f1), (2, [1, h, 0], f2)]:
                r = selected[n]
                assert (r["seed"], r["samples"], r["grid"], r["fid"]) == (0, 50176, grid, fid)
    assert max(scores, key=lambda t: scores[t][0]) == 30000
    assert min(t for t in scores if scores[t][0] < scores[0][0]) == 108000
    for i in range(2):
        assert min(scores, key=lambda t: scores[t][i]) == 120000
    return scores


def plot():
    scores = series()
    x = [step / 1000 for step in scores]
    blue, teal, orange, ink = "#1854B4", "#00796B", "#C56621", "#343A42"
    plt.rcParams.update({
        "text.usetex": True, "text.latex.preamble": r"\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}",
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica"], "font.size": 9, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
        "axes.axisbelow": True, "axes.edgecolor": "#333333",
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.width": .5, "ytick.major.width": .5,
        "xtick.major.size": 2.3, "ytick.major.size": 2.3,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.13))
    fig.subplots_adjust(left=.075, right=.985, bottom=.202, top=.875, wspace=.18)
    for n, ax in enumerate(axes):
        y = [row[n] for row in scores.values()]
        ax.set_title(r"\textbf{(" + "ab"[n] + r")} NFE $= " + str(n + 1) + "$",
                     fontsize=9.5, pad=4)
        ax.grid(axis="y", lw=.4, color="#D9D9D9")
        ax.set_ylim(*[(3.845, 4.193), (3.173, 3.803)][n])
        ax.set_yticks([[3.9, 4, 4.1], [3.2, 3.3, 3.4, 3.5, 3.6, 3.7]][n])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_xlim(0, 121)
        ax.set_xticks(range(0, 121, 15))
        ax.tick_params(pad=2.4)
        ax.set_xlabel("Post-training updates (thousands)", labelpad=3)
        ax.axhline(y[0], color="#616971", lw=.65, ls=(0, (3, 2.4)))
        ax.plot(x, y, color=blue, lw=1.25, solid_capstyle="round", zorder=2)
        dots = [(step / 1000, row[n]) for step, row in scores.items()
                if step > 0 and (n == 0 or row[2] == .297585)]
        ax.scatter(*zip(*dots), color=blue, s=6, lw=0, zorder=3)
        ax.scatter(0, y[0], s=21, color="black", edgecolor="white", lw=.55,
                   clip_on=False, zorder=5)
        ax.scatter(120, y[-1], color=blue, s=17, lw=0, clip_on=False, zorder=5)
    left, right = axes
    left.set_ylabel("FID-50K", labelpad=4)
    left.text(4, scores[0][0] - .022, "Release", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=.5), color=ink, size=8)
    right.text(118, scores[0][1] + .012, "Release", va="bottom", ha="right", color=ink, size=8)
    left.text(30, scores[30000][0] + .016, "30k", ha="center", size=8, color=ink)
    left.annotate("108k", (108, scores[108000][0]), xytext=(113, 4.016),
                  size=8, ha="center", color=ink,
                  arrowprops=dict(arrowstyle="-", lw=.6, color=ink, shrinkB=3))
    # Mark where the two-call midpoint differs from the common late choice.
    styles = [(.224009, "D", teal, 3.2), (.25, "^", orange, 4.1), (.297585, "o", blue, 2.8)]
    legend = []
    for h, marker, color, size in styles:
        label = rf"$h={h:g}$"
        legend.append(Line2D([], [], marker=marker, ls="none", color=color, ms=size, mew=0, label=label))
        if h == .297585:
            continue
        for t, (_, y, hh) in scores.items():
            if h == hh:
                right.scatter(t / 1000, y, marker=marker, s=size**2, lw=0, color=color, zorder=4)
    right.legend(handles=legend, loc="upper right", bbox_to_anchor=(.992, .865),
                 frameon=True, framealpha=1, facecolor="white", edgecolor="none",
                 borderaxespad=0, labelspacing=.4, fontsize=8,
                 handlelength=1, handletextpad=.45)
    fig.savefig(ROOT / "figures/l2_trajectory.pdf", bbox_inches="tight", pad_inches=.035,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("L/2", len(scores), "observations", scores[0], "to", scores[120000])


if __name__ == "__main__":
    plot()
