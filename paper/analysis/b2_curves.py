"""Plot the B/2 release and 6k–72k continuations. Check all four budgets before showing two."""
from collections import defaultdict
import json
import math

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from pairs import ROOT, read, trunc

# Use the same Times text and Computer Modern mathematics as the ICML manuscript.
plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{times}",
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
    "axes.axisbelow": True, "axes.edgecolor": "#333333",
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.major.width": .5, "ytick.major.width": .5,
    "xtick.major.size": 2.3, "ytick.major.size": 2.3,
})
blue,teal,orange = "#1854B4","#00796B","#C56621"

def b2_ablation():
    steps = list(range(6000, 72001, 6000))
    budgets = (1, 2, 4, 6)
    # The top three series hold P fixed. The last two are separate recipes.
    styles = [
        ("MF",  .75, 0., blue, "o", "-"),
        ("MF",  .75, .1, teal, "s", "-"),
        ("MF",  .75, .3, orange, "^", (0, (3, 2))),
        ("MF",    0, .1, "#8053A4", "D", (0, (5, 2))),
        ("iMF",  .5, .1, "#596E80", "v", (0, (1.5, 1.5))),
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
        if (row["model"],row["base"]) != ("B","iMF") or t > steps[-1]:
            continue
        if float(row["beta"]) != .1 or float(row["p"]) != .5:
            continue
        assert float(row["lr"]) == 3e-6 and int(row["samples"]) == 50000
        for n, field in enumerate(("fid1","fixed_h036_fid2"), 1):
            add(("iMF", .5, .1), n, t, float(row[field]))
    keys = [s[:3] for s in styles]
    assert set(scores) == {(k,n) for k in keys for n in budgets if k[0]=="MF" or n<=2}
    assert all(sorted(v)==steps for v in scores.values())
    gaps = [(scores[k,4][t]-scores[k,2][t], scores[k,6][t]-scores[k,2][t])
            for k in keys if k[0]=="MF" for t in steps]
    assert len(gaps)==48 and all(min(pair)>0 for pair in gaps)
    purple = [trunc(scores[("MF",0.,.1),n][72000]) for n in budgets]
    assert purple == ["5.92","4.89","4.94","4.96"]
    print("B/2 verified 48 of 48, minimum gaps", [min(c) for c in zip(*gaps)], "purple", purple)

    # The release was scored on a different two-call grid. Keep it separate
    # from both the matched-checkpoint assertions and the post-training minima.
    release, = [r for r in read("starts") if r["id"] == "B"]
    assert int(release["samples"]) == 50000 and float(release["h"]) == .40
    start = {n: float(release[f"fid{n}"]) for n in (1, 2)}
    assert [trunc(start[n]) for n in (1,2)] == ["6.09","5.17"]
    expected = [-.01757, .02215]
    for n, delta in enumerate(expected, 1):
        assert round(scores[keys[1],n][72000]-scores[keys[0],n][72000],5) == delta

    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.56))
    fig.subplots_adjust(left=.074, right=.99, bottom=.17, top=.74, wspace=.19)
    handles = []
    for base,p,beta,c,m,ls in styles:
        name = "MF" if base=="MF" else r"iMF$_{\mathrm{sb}}$"
        label = name + rf" ($\beta={beta:g}$, $P={100*p:g}\%$)"
        handles.append(Line2D([],[],lw=1.15,color=c,marker=m,ms=3.7,ls=ls,label=label))
    handles.append(Line2D([], [], color="black", marker="o", ms=4, ls="none",
                          label="ZhuYu release (0k)"))
    # Matplotlib fills columns first. Keep all three P=75% runs in the first row.
    fig.legend(handles=[handles[i] for i in (0,3,1,4,2,5)], ncol=3, loc="upper center",
               bbox_to_anchor=(.51,1.0), frameon=False, handlelength=2.15,
               handletextpad=.6, columnspacing=1.8, labelspacing=.55, borderaxespad=0,
               fontsize=8.5)
    for n,ax,first_tick in zip((1,2),axes,(59,49)):
        lo = first_tick/10 - .03
        ax.set_title(r"\textbf{("+("a" if n==1 else "b")+r")} NFE $= "+str(n)+"$",
                     fontsize=9.5, pad=4)
        ax.grid(axis="y",lw=.4,color="#D9D9D9")
        ax.set_ylim(lo,lo+.44)
        ax.set_yticks([(first_tick+j)/10 for j in range(5)])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_xlim(0,73)
        ax.set_xticks(range(0,73,12))
        ax.set_xticks(range(6,72,12), minor=True)
        ax.tick_params(pad=2.4)
        ax.set_xlabel("Post-training updates (thousands)", labelpad=3)
        for i, (key, style) in enumerate(zip(keys,styles)):
            c, m, ls = style[3:]
            track = scores[key,n]
            x = [t/1000 for t in steps]
            y = [track[t] for t in steps]
            if n == 1:
                x, y = [0]+x, [start[n]]+y
            assert all(lo < v < lo+.44 for v in y+[start[n]])
            ax.plot(x, y, color=c, marker=m, ms=3.3 if i<2 else 3.05, mew=0,
                    ls=ls, lw=1.25 if i<2 else 1.05, zorder=7-i)
            if i<2:
                t = min(track,key=track.get)
                ax.scatter(t/1000,track[t],s=18,marker=m,facecolor="white",
                           edgecolor=c,lw=1,zorder=9)
        ax.scatter(0,start[n],s=21,color="black",edgecolor="white",lw=.55,
                   clip_on=False,zorder=10)
    axes[0].set_ylabel("FID-50K", labelpad=4)
    fig.savefig(ROOT/"figures/b2_curves.pdf",bbox_inches="tight",pad_inches=.035,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

if __name__ == "__main__":
    b2_ablation()
