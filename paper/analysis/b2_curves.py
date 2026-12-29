"""Plot B/2 on the common 6k–72k window. Check all four budgets before showing two."""
from collections import defaultdict
import json
import math

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from pairs import ROOT, read, trunc

plt.rcParams.update({"pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False, "text.color":"#193650", "axes.labelcolor":"#395773"})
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

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.06))
    fig.subplots_adjust(left=.07, right=.985, bottom=.16, top=.68, wspace=.205)
    handles = []
    for base,p,beta,c,m,ls in styles:
        name = "MF" if base=="MF" else r"iMF$_{\mathrm{sb}}$"
        label = f"{name}    β={beta:g}    P={p:.0%}"
        handles.append(Line2D([0],[0],lw=1.65,color=c,marker=m,ms=4,linestyle=ls,label=label))
    for items, y in ((handles[:3],1.022),(handles[3:],.931)):
        fig.legend(handles=items,loc="upper center",bbox_to_anchor=(.512,y),frameon=False,
                   fontsize=9.3,ncol=len(items),handletextpad=.55,columnspacing=2.1)
    limits = [(5.89,6.26),(4.86,5.29)]
    for n,ax,lim in zip((1,2),axes,limits):
        base, aux = (scores[k,n] for k in keys[:2])
        diff = aux[72000]-base[72000]
        ax.set_title(f"FID-50K   /   NFE = {n}",loc="left",fontsize=10.2,color="#112F4A",weight="bold",pad=7)
        ax.set_title(f"72K   Δ {diff:+.5f}".replace("-", "−"),loc="right",fontsize=9.1,
                     color=teal if diff<0 else "#A54D18",weight="bold",pad=7)
        ax.grid(axis="y",lw=.54,color="#D4E1EB")
        ax.set_axisbelow(True)
        ax.set_ylim(*lim)
        ax.set_xlim(4.5,74)
        ax.set_xticks([6,12,24,36,48,60,72])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(length=0,colors="#466079",labelsize=8.5,pad=4)
        ax.spines["bottom"].set_color("#CBD9E4")
        ax.axvspan(69,74,color="#EDF3F7",zorder=0)
        ax.set_xlabel("Post-training updates (thousands)",fontsize=8.9,labelpad=5)
        for i, (key, style) in enumerate(zip(keys,styles)):
            c, m, ls = style[3:]
            track = scores[key,n]
            assert all(lim[0]<v<lim[1] for v in track.values())
            ax.plot([t/1000 for t in steps],[track[t] for t in steps],color=c,marker=m,
                    ms=3.7 if i<2 else 3.2,mew=0,ls=ls,lw=1.75 if i<2 else 1.23,zorder=7-i)
            if i<2:
                t = min(track,key=track.get)
                ax.scatter(t/1000,track[t],s=33,marker=m,facecolor="white",edgecolor=c,lw=1.35,zorder=9)
    fig.savefig(ROOT/"figures/b2_curves.pdf",bbox_inches="tight",pad_inches=.035,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

if __name__ == "__main__":
    b2_ablation()
