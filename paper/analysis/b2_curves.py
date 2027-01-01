"""B/2 release and selected checkpoints, with comparison of all 48 matched budgets."""
from collections import defaultdict
import json
import math

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from pairs import ROOT, read, trunc

# Shared full-width ICML figure settings. Helvetica is embedded by the TeX backend.
INK, NAVY, SLATE = "#192A3E", "#243B59", "#647281"
TEAL, BLUE, GOLD, PURPLE = "#05695E", "#2669AB", "#BC621F", "#79569E"
GRID = "#CED5DD"
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}",
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica"], "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9.4, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .54,
    "axes.edgecolor": SLATE, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.major.width": .46, "ytick.major.width": .46,
    "xtick.major.size": 2., "ytick.major.size": 2.,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
})


def save(fig, path):
    fig.savefig(ROOT/"figures"/path, bbox_inches="tight", pad_inches=.04,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def frame(ax, *, zero=False):
    ax.grid(axis="y", lw=.5, color=GRID, ls=(0, (2.4, 2.2)))
    if zero:
        ax.axhline(0, lw=.72, color=INK, zorder=1)


def b2_ablation():
    steps = list(range(6000, 72001, 6000))
    budgets = (1, 2, 4, 6)
    # The full P=75% triplet and regularized P=0% series have all four NFEs.
    # The two additional tracks have only one and two calls.
    styles = [
        ("MF", .75, 0., NAVY, "o", (0, (4, 2)), 1.16),
        ("MF", .75, .1, BLUE, "s", "-", 1.22),
        ("MF", .75, .3, GOLD, "^", (0, (2.6, 1.6)), 1.08),
        ("MF",   0, 0., SLATE, "o", (0, (4, 2)), 1.25),
        ("MF",   0, .1, TEAL, "D", "-", 1.58),
        ("iMF", .5, .1, PURPLE, "v", (0, (1.3, 1.4)), 1.26),
    ]
    scores = defaultdict(dict)

    def add(key, n, t, fid):
        track = scores[key, n]
        assert t in steps and t not in track and math.isfinite(fid)
        track[t] = fid

    for row in read("b2_72k"):
        p, beta = float(row["p"]), float(row["beta"])
        t, n, fid = int(row["step"]), int(row["nfe"]), float(row["fid"])
        assert float(row["lr"]) == 3e-6 and int(row["eval_seed"]) == 0 and int(row["samples"]) == 50000
        assert n in budgets and json.loads(row["grid"]) == [1.] + [.36*.55**i for i in range(n-1)] + [0.]
        add(("MF", p, beta), n, t, fid)
    for row in read("imagenet"):
        t = int(row["step"])
        key = row["base"], float(row["p"]), float(row["beta"])
        if row["model"] != "B" or key not in (("iMF", .5, .1), ("MF", 0., 0.)):
            continue
        if float(row["lr"]) != 3e-6 or t > steps[-1]:
            continue
        assert int(row["samples"]) == 50000
        for n, field in enumerate(("fid1","fixed_h036_fid2"), 1):
            add(key, n, t, float(row[field]))

    keys = [s[:3] for s in styles]
    full = [keys[i] for i in (0, 1, 2, 4)]
    short = ("MF", 0., 0.)
    assert set(scores) == {(k,n) for k in keys for n in budgets if k in full or n<=2}
    assert all(sorted(v) == (steps[:4] if k==short else steps) for (k,n),v in scores.items())
    gaps = [(scores[k,4][t]-scores[k,2][t], scores[k,6][t]-scores[k,2][t])
            for k in full for t in steps]
    assert len(gaps)==48 and all(min(pair)>0 for pair in gaps)
    p0 = [trunc(scores[("MF",0.,.1),n][72000]) for n in budgets]
    assert p0 == ["5.92","4.89","4.94","4.96"]
    print("B/2 verified 48 of 48, minimum gaps", [min(c) for c in zip(*gaps)], "P=0, beta=0.1", p0)

    shown_k = [0, 6, 12, 24, 48, 72]
    release, = [r for r in read("starts") if r["id"] == "B"]
    assert int(release["samples"]) == 50000 and float(release["h"]) == .40
    start = {n: float(release[f"fid{n}"]) for n in (1, 2)}
    assert [trunc(start[n]) for n in (1,2)] == ["6.09","5.17"]
    for n, delta in enumerate((-.01757, .02215), 1):
        assert round(scores[keys[1],n][72000]-scores[keys[0],n][72000],5) == delta

    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.28))
    fig.subplots_adjust(left=.076, right=.985, bottom=.20, top=.707, wspace=.178)
    handles = []
    for base,p,beta,c,m,ls,lw in styles:
        name = "MF" if base=="MF" else r"iMF$_{\mathrm{sb}}$"
        label = name + rf"  $P={100*p:g}\%$, $\beta={beta:g}$"
        handles.append(Line2D([],[],lw=lw,color=c,marker=m,ms=3.65,mew=0,ls=ls,label=label))
    # Matplotlib fills columns first. Each row starts with a control pair.
    fig.legend(handles=[handles[i] for i in (0,3,1,4,2,5)], ncol=3, loc="upper center",
               bbox_to_anchor=(.516,.975), frameon=False, handlelength=2.3,
               handletextpad=.52, columnspacing=2.2, labelspacing=.35, borderaxespad=0,
               fontsize=8.7)
    titles = [r"\textbf{(a) NFE 1}",
              r"\textbf{(b) NFE 2} \enspace $h=0.40$ at 0k, $0.36$ thereafter"]
    for n,ax,first_tick in zip((1,2),axes,(59,49)):
        frame(ax)
        lo = first_tick/10 - .03
        ax.set_title(titles[n-1], fontsize=9.15, pad=4.5)
        ax.set_ylim(lo,lo+.43)
        ax.set_yticks([(first_tick+j)/10 for j in range(5)])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_xlim(0,73)
        ax.set_xticks(shown_k)
        ax.set_xlabel("Post-training updates (thousands)", labelpad=3)
        for i, (key, style) in enumerate(zip(keys,styles)):
            c, m, ls, lw = style[3:]
            track = scores[key,n]
            xx = shown_k[:4] if key == short else shown_k
            y = [start[n]] + [track[k*1000] for k in xx[1:]]
            assert all(lo < v < lo+.43 for v in y)
            # The two P=0 trajectories nearly coincide at NFE 2. Draw the thin
            # dashed control last rather than hiding its 24k endpoint.
            ax.plot(xx, y, color=c, marker=m, ms=3.05 if key==short else 3.6,
                    markevery=slice(1,None), mew=0, ls=ls, lw=lw,
                    zorder=[6,5,4,8,7,3][i])
        ax.scatter(0,start[n],s=19,color="black",edgecolor="white",lw=.55,
                   clip_on=False,zorder=10)
    axes[0].set_ylabel("FID-50K", labelpad=4)
    save(fig, "b2_curves.pdf")


if __name__ == "__main__":
    b2_ablation()
