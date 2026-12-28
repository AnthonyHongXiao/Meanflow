"""Rebuild the tables and vector figures used by report.tex from the included CSVs."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import csv, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

BASE = Path(__file__).resolve().parent
T, F = BASE / "tables", BASE / "figures"
for directory in (T, F):
    directory.mkdir(exist_ok=True)

def read(name):
    with (BASE/"data"/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def fmt(x, digits=4):
    return f"{float(x):.{digits}f}" if x not in ("", None) else r"\NA"

def win(text):
    return r"\good{" + str(text) + "}"

def step(t):
    return str(t//1000)+"K" if t%1000==0 else f"{t:,}"

def delta(x):
    return ("$"+f"{x:+.5f}"+"$")

def tex(name, rows):
    content = []
    for line in rows:
        if type(line)==str:
            content.append(line)
        else:
            content.append(" & ".join(map(str,line))+r" \\")
    (T/(name+".tex")).write_text("\n".join(content)+"\n",encoding="utf-8")

cdata = read("cifar")
start = [float(cdata[0][k]) for k in ["fid1","fid2"]]
arms = defaultdict(list)
for r in cdata[1:]:
    assert (int(r["samples"]),int(r["eval_seed"])) == (50000,67)
    arms[r["run"]].append(r)
for track in arms.values():
    track.sort(key=lambda r:int(r["epoch"]))
    assert [int(r["epoch"]) for r in track]==list(range(1,len(track)+1))
modes = [v[:10] for v in arms.values() if v[0]["batch"]=="64"]
assert len(modes)==24 and all(len(track)==10 for track in modes)
modes.sort(key=lambda v:(v[0]["base"],float(v[0]["lr"]), float(v[0]["p"]), v[0]["space"],float(v[0]["beta"])))
mins = [min(float(r[k]) for v in modes for r in v) for k in ("fid1","fid2")]
lines=[]
last=None
for v in modes:
    r=v[-1]
    group=(r["base"],r["lr"])
    if last and last!=group:
        lines.append(r"\midrule")
    last=group
    row=[r["base"],r["space"],"3" if float(r["lr"])==3e-6 else "10",int(float(r["p"])*100),r["beta"],fmt(r["fid1"],5),fmt(r["fid2"],5)]
    for k,up in zip(["fid1","fid2"],mins):
        best=min(v,key=lambda z:float(z[k]))
        val=fmt(best[k],5)
        row.extend([win(val) if float(best[k])==up else val,best["epoch"]])
    lines.append(row)
tex("cifar_grid",lines)

batches=sorted([v for v in arms.values() if len(v)==20],key=lambda v:int(v[0]["batch"]))
assert len(batches)==3
out=[]
for v in batches:
    r=v[-1]
    assert (r["base"],r["space"],float(r["lr"]),float(r["beta"]),float(r["p"]))==("MF","XT",3e-6,.1,0)
    row=[r["batch"],f"{int(r['step']):,}",fmt(r["fid1"],5),fmt(r["fid2"],5)]
    for k in ["fid1","fid2"]:
        best=min(v,key=lambda z:float(z[k]))
        score=fmt(best[k],5)
        row.extend([win(score) if r["batch"]=="64" else score,best["epoch"]])
    out.append(row)
tex("batches",out)
long=read("cifar_long")
rpaths=[]
rhold=[]
holdout_seeds=("2237","2621")
for n in ("1","2","4","6"):
    xt=[r for r in long if r["nfe"]==n and r["space"]=="XT"]
    vt=[r for r in long if r["nfe"]==n and r["space"]=="VT"]
    for arm in (xt,vt):
        assert len({r["ema_sha256"] for r in arm})==1 and len({r["epoch"] for r in arm})==1
    hist,geo=[next(r for r in xt if r["route"]==k and r["eval_seed"]=="67") for k in ("history","geometric")]
    if n=="1":
        assert all(hist[k]==geo[k] for k in ("times","sigma","fid"))
    rpaths.append([n,hist["epoch"],hist["sigma"],geo["sigma"],fmt(hist["fid"],6),fmt(geo["fid"],6),
                   "$"+format(float(geo["fid"])-float(hist["fid"]),"+.6f")+"$"])
    row=[n]
    for arm in (xt,vt):
        held=[r for r in arm if r["route"]=="geometric" and r["eval_seed"] in holdout_seeds]
        assert len(held)==2 and set(r["eval_seed"] for r in held)==set(holdout_seeds)
        assert len({(r["times"],r["sigma"]) for r in held})==1
        matched=held[0]["times"]==geo["times"] and held[0]["sigma"]==geo["sigma"]
        assert matched == (arm is xt or n!="4")
        values=[float(next(r["fid"] for r in held if r["eval_seed"]==s)) for s in holdout_seeds]
        row.extend([held[0]["epoch"]]+[fmt(z,6) for z in values+[mean(values)]])
    rhold.append(row)
tex("cifar_sampler",rpaths)
tex("cifar_long",rhold)

im=read("imagenet")
# Only include checkpoints in the common scoring window of both 40-epoch controllers.
dates=list(range(114000,198001,6000))+[200160]
paired=[]
for mode,arm,p in [("MF","b_xt_p0_to280",0),("iMF","b_imf_xt_w1_p50",50)]:
    checkpoints=sorted([r for r in im if r["arm"]==arm and int(r["step"])>=dates[0]],key=lambda r:int(r["step"]))
    assert [int(r["step"]) for r in checkpoints]==dates
    assert all(r["base"]==mode and float(r["beta"])==.1 and float(r["p"])==p/100 and
               int(r["samples"])==50000 and float(r["lr"])==3e-6 for r in checkpoints)
    fixed=[float(r["fixed_h036_fid2"]) for r in checkpoints]
    chosen=[float(r["fid2"]) for r in checkpoints]
    diffs=[y-x for x,y in zip(fixed,chosen)]
    assert all((float(r["h"])==.36)==(d==0) for r,d in zip(checkpoints,diffs))
    paired.append([mode,p,fmt(mean(fixed),5),fmt(mean(chosen),5),delta(mean(diffs)),
                   sum(d<0 for d in diffs),diffs.count(0),sum(d>0 for d in diffs)])
tex("b2_sampler",paired)
starts={x["id"]:[float(x["fid1"]),float(x["fid2"])] for x in read("starts")}
def series(model,base,p,beta=.1):
    vals=[r for r in im if r["model"]==model and r["base"]==base and float(r["p"])==p and float(r["beta"])==beta]
    return {int(z["step"]):z for z in vals}
def values(row,fixed=False):
    return float(row["fid1"]),float(row["fixed_h036_fid2" if fixed else "fid2"])
def pair(a,b):
    return [fmt(a,5),fmt(b,5),delta(b-a)]
out=[]
for family,p in [("MF",0),("iMF",.5)]:
    no=series("B",family,p,0)
    yes=series("B",family,p)
    if out:out.append(r"\midrule")
    for t in [6000,12000,18000,24000]:
        out.append([family,step(t),*pair(float(no[t]["fid1"]),float(yes[t]["fid1"])),*pair(float(no[t]["fixed_h036_fid2"]),float(yes[t]["fixed_h036_fid2"]))])
tex("b2_beta",out)

grid=read("b2_fixed")
def fixed(lr,p,b,t):
    return {int(r["nfe"]):float(r["fid"]) for r in grid if (float(r["lr"]),float(r["p"]),float(r["beta"]),int(r["step"]))==(lr,p,b,t)}
out=[]
for L,P,b in [(2.1,0,0),(2.1,0,.1),(3,0,.1),(3,.5,.1),(3,.5,.3),(3,.75,0),(3,.75,.1),(3,.75,.3)]:
    x=fixed(2.1e-6 if L==2.1 else 3e-6,P,b,24000)
    assert len(x)==4
    out.append([L,int(100*P),fmt(b,1)]+[fmt(x[i],5) for i in (1,2,4,6)])
tex("b2_fixed",out)
b1=series("B","MF",0)
b2=series("B","iMF",.5)
assert set(b1)==set(b2) and len(b1)==34
out=[]
for t in [6000,24000,48000,72000,108000,144000,192000,200160]:
    out.append([step(t),fmt(t/5004,2)]+[fmt(z,5) for r in [b1[t],b2[t]] for z in values(r,True)])
tex("b2_long",out)
for key in ["L","XL"]:
    out=[]
    for p,b in [(0,.1),(.5,.1),(0,.3),(.5,.3)]:
        v=series(key,"MF",p,b)
        s=v[6000];t=v.get(12000,{})
        last=fmt(t.get("fid1"),5)
        if key=="L" and p==0 and b==.1 and float(t["fid1"])>6:
            last=r"\textcolor{Rust}{超界\enspace "+last+"}"
        out.append([int(p*100),fmt(b,1),fmt(s["fid1"],5),fmt(s["fid2"],5),fmt(s["h"],4),last,fmt(t.get("fid2"),5)])
    tex(key.lower()+"_mf",out)
li=series("L","iMF",.5)
xi=series("XL","iMF",.5)
x0=series("XL","iMF",0)
def points(v,steps):
    return [[step(t),fmt(t/5004,2),fmt(v[t]["fid1"],5),fmt(v[t]["fid2"],5),fmt(v[t]["h"],6)] for t in steps]
tex("l_imf",points(li,sorted({3000,6000,12000,24000,30000,42000,50040,max(li)})))
tex("xl_imf",points(xi,[3000,6000,9000,12000,24000,39000,50040,72000,120000]))
out=[]
for p in [0,.5]:
    for t,r in sorted(series("Snap","MF",p).items()):
        out.append([int(100*p),step(t),fmt(t/5004,2),fmt(r["fid1"],5),fmt(r["fid2"],5),fmt(r["h"],6)])
tex("snap",out)
cross=read("xl_cross")
q={(int(r["first_step"]),int(r["second_step"])):float(r["fid"]) for r in cross}
tex("cross",[[step(a),step(b),fmt(q[a,b],6),delta(q[a,b]-q[9000,9000])] for a,b in [(9000,9000),(9000,24000),(24000,9000),(24000,24000)]])

# Each figure uses real checkpoints, with no smoothing or extrapolation.
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"pdf.fonttype":42,"text.color":"#193752","axes.labelcolor":"#375165"})
blue,teal,orange,gray="#1854B4","#00796B","#C56621","#64758B"
def chart(name,lines,ref,limits,xmax,xticks,xlabel,src="Released EMA"):
    fig,axs=plt.subplots(1,2,figsize=(8.45,2.95))
    fig.subplots_adjust(left=.071,right=.983,bottom=.19,top=.782,wspace=.212)
    for i,ax in enumerate(axs):
        ax.set_title("FID    /    NFE = "+str(i+1),loc="left",fontsize=10,fontweight="bold",color="#102D48",pad=7)
        ax.spines["bottom"].set_color("#D1DDE6")
        ax.tick_params(length=0,colors="#466079",labelsize=8.3,pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis="y",lw=.5,color="#D4E1EB")
        ax.set_xlim(-.016*xmax,xmax*1.02);ax.set_xticks(xticks)
        ax.set_ylim(*limits[i]);ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.axhline(ref[i],lw=1.25,color=gray,ls=(0,(4,3)))
        for label,color,mark,seriesdata in lines:
            pts=[(t,fid[i]) for t,fid in seriesdata if limits[i][0]<=fid[i]<=limits[i][1]]
            if not pts:continue
            ax.plot(*zip(*pts),lw=1.65,marker=mark,ms=3.4,mew=0,color=color)
            best=min(pts,key=lambda item:item[1])
            ax.scatter(*best,s=36,facecolor="white",edgecolor=color,lw=1.4,zorder=8)
        ax.set_xlabel(xlabel,fontsize=8.5,labelpad=5)
    handles=[Line2D([0],[0],lw=1.8,marker=m,ms=4,color=c,label=n) for n,c,m,v in lines]
    handles.append(Line2D([0],[0],lw=1.25,ls=(0,(4,3)),color=gray,label=src))
    fig.legend(handles=handles,frameon=False,ncol=len(handles),loc="upper center",bbox_to_anchor=(.51,1.012),fontsize=9,handletextpad=.6)
    fig.savefig(F/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
batchlines=[("Batch "+v[0]["batch"],col,marker,[(int(z["epoch"]),values(z)) for z in v]) for v,col,marker in zip(batches,[blue,orange,teal],"os^")]
chart("batch",batchlines,start,[(2.752,2.823),(2.045,2.115)],20,[0,4,8,12,16,20],"Post-training epoch")
def curve(v,fix=False):
    return [(t/1000,values(r,fix)) for t,r in sorted(v.items()) if r["fid2"]]
chart("b2",[("MF-Bellman   P = 0",teal,"s",curve(b1,True)),("iMF-Bellman   P = 50%",blue,"o",curve(b2,True))],starts["B"],[(5.71,6.15),(4.77,5.32)],200.16,[0,40,80,120,160,200],"Updates (thousands)","Release (2-NFE: h = 0.40)")
chart("l2",[("iMF-Bellman   P = 50%",blue,"o",curve(li)),("MF-Bellman   P = 0",teal,"s",curve(series("L","MF",0)))],starts["L"],[(3.87,4.18),(3.25,4.08)],max(li)/1000,range(0,int(max(li)/1000)+1,10),"Updates (thousands)")
chart("xl2",[("iMF-Bellman   P = 50%",blue,"o",curve(xi)),("iMF-Bellman   P = 0",teal,"s",curve(x0))],starts["XL"],[(3.17,5.25),(2.36,4.12)],120,[0,20,40,60,80,100,120],"Updates (thousands)")

snapshots=[series("Snap","MF",p) for p in [0,.5]]
tend=min(max(track) for track in snapshots)/1000
chart("snap",[("MF-Bellman   P = "+label,c,marker,[(0,starts["Snap"])]+[(t,q) for t,q in curve(track) if t<=tend])
             for label,c,marker,track in zip(["0","50%"],[teal,blue],["s","o"],snapshots)],
      starts["Snap"],[(3.38,4.56),(2.33,2.62)],tend,list(range(0,int(tend)+1,6)),"Updates (thousands)")

# B/2 ablation: use the entire common training window, fixed evaluation grids.
def b2_ablation():
    import json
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
        if t <= 24000:
            assert fixed(3e-6, p, beta, t)[n] == fid
        if p == 0 and n in (1, 2):
            assert values(b1[t], True)[n-1] == fid
        add(("MF", p, beta), n, t, fid)
    for t in steps:
        row = b2[t]
        assert float(row["lr"]) == 3e-6 and int(row["samples"]) == 50000
        for n, fid in enumerate(values(row, True), 1):
            add(("iMF", .5, .1), n, t, fid)
    keys = [s[:3] for s in styles]
    assert set(scores) == {(k,n) for k in keys for n in budgets if k[0]=="MF" or n<=2}
    assert all(sorted(v)==steps for v in scores.values())
    result = []
    for key in keys:
        base, p, beta = key
        vals = [scores[key,n][72000] if (key,n) in scores else None for n in budgets]
        result.append([base, int(100*p), fmt(beta,1)]+[fmt(v,5) for v in vals])
    tex("b2_72k", result)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.52))
    fig.subplots_adjust(left=.07, right=.985, bottom=.095, top=.784, hspace=.46, wspace=.205)
    handles = []
    for base,p,beta,c,m,ls in styles:
        name = "MeanFlow" if beta == 0 else base+"-Bellman"
        label = f"{name}    β={beta:g}    P={p:.0%}"
        handles.append(Line2D([0],[0],lw=1.65,color=c,marker=m,ms=4,linestyle=ls,label=label))
    for items, y in ((handles[:3],1.008),(handles[3:],.951)):
        fig.legend(handles=items,loc="upper center",bbox_to_anchor=(.512,y),frameon=False,
                   fontsize=8.8,ncol=len(items),handletextpad=.55,columnspacing=1.6)
    fig.text(.512, .864, "ZhuYu B/2    ·    XT    ·    LR = 3e−6       |       Δ = green − blue at 72K    (P = 75%)",
             ha="center", va="center", fontsize=8.7, color="#425C71")
    limits = [(5.89,6.26),(4.86,5.29),(4.92,5.21),(4.94,5.21)]
    for n,ax,lim in zip(budgets,axes.flat,limits):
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
        if n in (4,6):
            ax.set_xlabel("Post-training updates (thousands)",fontsize=8.9,labelpad=5)
        for i, (key, style) in enumerate(zip(keys,styles)):
            if (key,n) not in scores:
                continue
            c, m, ls = style[3:]
            track = scores[key,n]
            assert all(lim[0]<v<lim[1] for v in track.values())
            ax.plot([t/1000 for t in steps],[track[t] for t in steps],color=c,marker=m,
                    ms=3.7 if i<2 else 3.2,mew=0,ls=ls,lw=1.75 if i<2 else 1.23,zorder=7-i)
            if i<2:
                t = min(track,key=track.get)
                ax.scatter(t/1000,track[t],s=33,marker=m,facecolor="white",edgecolor=c,lw=1.35,zorder=9)
    fig.savefig(F/"b2_ablation.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

b2_ablation()

# Diagnostic tables and axes. Missing scores are never interpolated.
J = BASE.parents[1]/"results"/"je-split-02"
def summary(name):
    with (J/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
models = {"B":"b-6-24-h036","L":"l-6-12-h025","XL":"xl-9-24-h068"}
probes = {(r["record"],r["term"]):r for r in summary("je_summary")}
def pp(x):
    return f"${float(x):+.2f}$"
def with_se(r,key):
    return "$"+f"{float(r[key+'_mean']):+.2f}"+r"\pm"+fmt(r[key+"_se"],2)+"$"
def med(r0,r1,key):
    return fmt(r0[key+"_median"],2)+r" $\to$ "+fmt(r1[key+"_median"],2)
out,ctrl = [],[]
for model,key in models.items():
    if out:
        out.append(r"\midrule")
    for name,tag in [(key,"I"),(key+"-repeat","II"),(model.lower()+"-confirm","III")]:
        if (name,"AA") not in probes:
            continue
        a,b,d = [probes[name,x] for x in ["AA","BB","BB-AA"]]
        out.append([model+"/2",tag,med(a,b,"je_one"),med(a,b,"je_two"),
                    with_se(d,"je_one"),with_se(d,"je_two"),with_se(d,"gap")])
    for name in (key,key[:-3]+"050"):
        d = probes[name,"BB-AA"]
        ctrl.append([model+"/2",fmt(d["h"],2),with_se(d,"je_residual"),with_se(d,"cross"),with_se(d,"gap")])
tex("je_main",out)
tex("je_paths",ctrl)
selection = summary("aligned")
fig,axes = plt.subplots(2,3,figsize=(7.55,3.62))
fig.subplots_adjust(left=.075,right=.99,bottom=.134,top=.81,wspace=.29,hspace=.28)
for col,(model,key) in enumerate(models.items()):
    vals = [r for r in selection if r["model"]==model]
    for ri,metric in enumerate(["fid","median"]):
        ax=axes[ri,col]
        for n,colr,sym in [(1,blue,"o"),(2,teal,"s")]:
            ax.plot([int(r["step"])/1000 for r in vals],
                    [float(r[metric+str(n)] or "nan") for r in vals],
                    color=colr,marker=sym,lw=1.35,ms=4,mew=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y",lw=.5,color="#D4E1EB")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=8,pad=3)
        ax.set_xlim(-1,25)
        ax.set_xticks([0,6,9 if model=="XL" else 12,24])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        if ri==0:
            ax.set_title(model+"/2    h = "+fmt(vals[0]["h"],2),fontsize=9.5,color="#122F4A",weight="bold",pad=4)
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Updates (thousands)",fontsize=8.2,labelpad=4)
        if col==0:
            ax.set_ylabel("FID" if ri==0 else "Median JE",fontsize=8.6,labelpad=3)
fig.legend(handles=[Line2D([0],[0],lw=1.4,marker=m,ms=4,color=c,label=n)
                   for n,m,c in [("NFE 1","o",blue),("NFE 2","s",teal)]],
           ncol=2,loc="upper center",bbox_to_anchor=(.5,1.01),frameon=False,fontsize=9)
fig.savefig(F/"je_fid.pdf",metadata={"CreationDate":None,"ModDate":None})
plt.close(fig)

def val(r,k):
    return float(r[k])
def signed(x,n=4):
    return "$"+format(float(x),f"+.{n}f")+"$"
if (J/"fid_moments.csv").exists():
    out=[]
    for r in summary("fid_moments"):
        if r["seed"]!="pooled":
            continue
        if r["nfe"]=="2" and r["arm"]=="A":
            out.append(r"\midrule")
        out.append([r["nfe"],{"A":"9K","B":"24K","B-A":r"$\Delta$"}[r["arm"]]]+
                   [(signed if r["arm"]=="B-A" else fmt)(r[k],4) for k in ("mean","scale","shape","fid")])
    tex("moments",out)

if (J/"propagation.csv").exists():
    prop=summary("propagation")
    out=[]
    for m,h in [("B",.36),("L",.25),("XL",.68)]:
        if out:out.append(r"\midrule")
        for split in (.5,h):
            for a in ["A","B"]:
                d={(r["grid"],r["stat"]):float(r["mean"]) for r in prop
                   if r["model"]==m and r["arm"]==a and val(r,"split")==split}
                if not d:continue
                assert abs(d["16","p2"]+d["16","b2"]+d["16","cross"]-d["16","total"])<.00001
                out.append([m+"/2",fmt(split,2),a]+
                           [fmt(d["16",k],4) if k!="cross" else signed(d["16",k],4)
                            for k in ("local","p2","b2","cross","total","direct")]+
                           [signed(d["32","delta"],4)])
    tex("prop",out)
if (J/"direction.csv").exists():
    directions=summary("direction")
    out=[]
    for path,tag in [("direct","直达"),("first","第一跳"),("second","第二跳")]:
        for a in ("A","B"):
            d={r["layer"]:r for r in directions if r["model"]=="XL" and r["arm"]==a
               and r["stat"]=="rms" and r["path"]==path}
            if not d:continue
            out.append([tag,a]+[fmt(d[k]["mean"],3) for k in ("input","embed","1","14","28","output")])
    tex("direction",out)
if (J/"readout.csv").exists():
    ro=summary("readout")
    out=[]
    for kind,tag in [("pixel","连续 RGB"),("feature","连续特征")]:
        a,b,d=[next(r for r in ro if r["space"]==kind and r["arm"]==arm) for arm in ("A","B","B-A")]
        for key,label in [("je_one","1"),("je_two","2")]:
            out.append([tag,label,fmt(a[key+"_mean"],3),fmt(b[key+"_mean"],3),
                        fmt(a[key+"_median"],3),fmt(b[key+"_median"],3),with_se(d,key)])
    tex("readout",out)
if (J/"sampler.csv").exists():
    pilot=summary("sampler")
    out=[]
    for m,method,label in [("B","fixed_B","固定 / Rollout"),("B","uniform","均匀"),("B","propagation","传播误差"),
                           ("B","feature_step","特征矩"),("L","fixed","历史固定"),("L","uniform","均匀"),
                           ("L","strain","应变")]:
        runs=sorted((r for r in pilot if r["model"]==m and r["method"]==method),key=lambda r:int(r["seed"]))
        if len(runs)!=3: continue
        if m=="L" and method=="fixed":
            out.append(r"\midrule")
        values=[float(r["fid"]) for r in runs]
        out.append([m+"/2",label,fmt(runs[0]["h"],6)]+[fmt(x,4) for x in values+[mean(values)]])
    tex("pilot",out)

if (J/"spectrum.csv").exists():
    sp=summary("spectrum")
    out=[]
    for key in ("B","L","XL"):
        if out:out.append(r"\midrule")
        for n in (1,2):
            a,b,d=[next(x for x in sp if x["model"]==key and x["arm"]==arm and x["nfe"]==str(n))
                   for arm in ("A","B","B-A")]
            out.append([key+"/2",n,med(a,b,"sigma"),with_se(d,"sigma"),med(a,b,"stable_rank"),
                        with_se(d,"stable_rank")])
    tex("spectrum",out)
if (J/"moment_cross.csv").exists():
    out=[]
    for key,label in [("mean","均值"),("scale","总尺度"),("shape","协方差形状项"),("fid","FID")]:
        r=next(v for v in summary("moment_cross") if v["measure"]==key)
        if key=="fid":out.append(r"\midrule")
        out.append([label]+[signed(r[k],4) for k in ("first","second","interaction","total")])
    tex("moment_cross",out)

aligned={(r["model"],int(r["step"])):r for r in summary("aligned")}
out=[]
for m in models:
    if out:out.append(r"\midrule")
    for arm,phase in (("AA","early"),("BB","late")):
        je=probes[m.lower()+"-confirm",arm]
        t=int(je[phase])
        row=aligned[m,t]
        f1,f2=float(row["fid1"]),float(row["fid2"])
        assert float(row["h"])==float(je["h"])
        out.append([m+"/2",step(t),fmt(f1),fmt(f2),signed(f2-f1),fmt(je["je_one_median"],2),
                    fmt(je["je_two_median"],2),signed(je["gap_median"],2)])
tex("je_fixed",out)
