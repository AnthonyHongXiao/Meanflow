"""v23 Fig. 4. The shared-boundary control at 48k requires the verified replay."""
import csv, json, math, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

base = Path(__file__).resolve().parent
data = base.parents[2] / "paper" / "data"
def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

steps = [0, 6000, 12000, 24000, 48000, 72000]
release, = [s for s in read(data / "starts.csv") if s["id"] == "B"]
assert float(release["h"]) == .4 and int(release["samples"]) == 50000
start = tuple(float(release[f"fid{i}"]) for i in [1, 2])
styles = {
    ("MF",75,0): ("#243B59","o","--"),
    ("MF", 0,0): ("#647281","o","--"),
    ("MF",75,.1): ("#2669AB","s","-"),
    ("MF", 0,.1): ("#05695E","D","-"),
    ("MF",75,.3): ("#BC621F","^",(0,(3,1.5))),
    ("iMF",50,0): ("#D5A000","P",(0,(4,1.4))),
    ("iMF",50,.1): ("#79569E","v",(0,(1.3,1.3))),
}
ctrl = ("iMF",50,0)
values = {k:{0:start} for k in styles}
for r in read(base / "zhuyu-b2-all-curves.csv"):
    t = int(r["step"])
    tag = {"MF":"MF","iMF_shared_boundary":"iMF"}[r["objective"]]
    k = tag, int(r["p_percent"]), float(r["beta"])
    if k not in styles or float(r["lr"]) != 3e-6 or t not in steps or (k==ctrl and t==48000):
        continue
    assert (int(r["samples"]), int(r["eval_seed"]), float(r["h"])) == (50000,0,.36)
    assert t not in values[k]
    values[k][t] = tuple(float(r[f"fid{i}"]) for i in (1,2))
original = json.loads((base / "B-SB-72k.json").read_bytes())["b_imf_xt_w0_p50"]
assert original["step"] == 72000 and values[ctrl][72000] == tuple(r["fixed_B"]["fid"] for r in original["rows"])
for row in read(data / "imagenet.csv"):
    t = int(row["step"])
    if row["model"] == "B" and row["base"] == "iMF" and t in steps and float(row["lr"])==3e-6 and float(row["p"])==.5:
        assert values["iMF",50,float(row["beta"])][t] == (float(row["fid1"]),float(row["fixed_h036_fid2"]))
for row in read(data / "b2_72k.csv"):
    t, n = int(row["step"]), int(row["nfe"])
    if t in steps and n in (1,2):
        assert values["MF",int(float(row["p"])*100),float(row["beta"])][t][n-1] == float(row["fid"])
replay = base / "B-SB-48k-replay.json"
if replay.exists():
    a = json.loads(replay.read_bytes())
    assert (a["step"],a["origin"],a["seed"],a["h"],a["samples"]) == (48000,"replay_from_24000",0,.36,50000)
    assert re.fullmatch("[0-9a-f]{64}",a["checkpoint_sha256"]) and len(a["fid"]) == 2
    values[ctrl][48000] = tuple(a["fid"])
for k, traj in values.items():
    expected = set(steps[:4] if k==("MF",0,0) else steps)
    if k==ctrl and not replay.exists():
        expected.remove(48000)
    assert set(traj)==expected and all(math.isfinite(v) and v>0 for pair in traj.values() for v in pair)
with (base / "v23-b2.csv").open("w", newline="", encoding="utf8") as f:
    out = csv.writer(f,lineterminator="\n")
    out.writerow(["objective","p_percent","beta","lr","step","fid1","fid2","h","seed","samples","origin"])
    for k,traj in values.items():
        for t,fids in sorted(traj.items()):
            out.writerow(["iMF_sb" if k[0]=="iMF" else k[0],k[1],k[2],3e-6,t,*fids,.36 if t else .4,0 if t else "",50000,
                          "release" if not t else "replay_from_24000" if k==ctrl and t==48000 else "original"])
ink = "#192A3E"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.labelcolor":ink,
    "xtick.color":ink,"ytick.color":ink,"font.size":9,"pdf.fonttype":42})
fig, axes = plt.subplots(1,2,figsize=(10.8,4.25))
fig.subplots_adjust(left=.066,right=.985,bottom=.21,top=.69,wspace=.16)
handles = []
for key,(color,marker,ls) in styles.items():
    kind,p,b = key
    label = ("MF" if kind=="MF" else r"iMF$_{\mathrm{sb}}$") + rf"   $P={p}\%$, $\beta={b:g}$"
    handles.append(Line2D([],[],lw=1.7,ms=5.3,mew=0,marker=marker,ls=ls,color=color,label=label))
handles.insert(5,Line2D([],[],color=ink,ms=5.3,marker="o",ls="none",label="ZhuYu release"))
fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.52,.99),frameon=False,ncol=4,columnspacing=2.5)
for idx,ax in enumerate(axes):
    ax.set_title(["(a)  NFE = 1","(b)  NFE = 2"][idx],loc="left",weight="bold",fontsize=11,pad=9)
    ax.spines[["top","right"]].set_visible(False)
    for s in ("left","bottom"):
        ax.spines[s].set_color("#8B98A9")
        ax.spines[s].set_linewidth(.65)
    ax.grid(axis="y",ls=(0,(2,2)),lw=.6,color="#CED5DD")
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xlabel("Post-training updates (thousands)")
    ax.set_xlim(-.5,73.5)
    ax.set_xticks([x/1000 for x in steps])
    bounds = [pair[idx] for series in values.values() for pair in series.values()]
    ax.set_ylim(min([5.83,4.86][idx],min(bounds)-.025),max([6.31,5.31][idx],max(bounds)+.025))
    for k,(color,marker,ls) in styles.items():
        yy = [values[k].get(s,(math.nan,math.nan))[idx] for s in steps]
        ax.plot([s/1000 for s in steps],yy,ls=ls,marker=marker,color=color,markevery=slice(1,None),
                ms=6 if k==ctrl else 4.5,lw=1.7,mew=.35,mec="white",zorder=8 if k==ctrl else 6 if k==("MF",0,0) else 4)
    ax.scatter(0,start[idx],s=29,color=ink,edgecolor="white",lw=.55,zorder=10,clip_on=False)
axes[0].set_ylabel("FID-50K")
note = "Gold 48k point replayed from 24k." if replay.exists() else "Gold 48k point pending. The 72k marker is the original measurement."
fig.text(.065,.035,"B/2   ·   LR 3e−6   ·   Two-call midpoint 0.40 at release, then 0.36.   "+note,fontsize=8.6,color="#465872")
fig.savefig(base/"v23-b2.png",dpi=180)
plt.close(fig)
