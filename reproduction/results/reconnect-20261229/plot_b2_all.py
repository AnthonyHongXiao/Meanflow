"""One image for the eleven ZhuYu B/2 recipes. Never fill a missing checkpoint."""
import csv, math, json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import FormatStrFormatter
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/"paper"/"data"
series=defaultdict(dict)
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)

def add(k,t,n,y):
    old=series[k,n].setdefault(t,float(y))
    assert math.isclose(old,float(y),abs_tol=1e-9),(k,t,n,old,y)

for f in ("b2_fixed","b2_72k"):
    for r in rows(DATA/(f+".csv")):
        t,n=int(r["step"]),int(r["nfe"])
        if n>2:continue
        if "grid" in r:
            assert json.loads(r["grid"])==([1,0] if n==1 else [1,.36,0])
            assert r["eval_seed"]=="0" and int(r["samples"])==50000
        add(("MF",int(float(r["p"])*100),float(r["beta"]),float(r["lr"])),t,n,r["fid"])
for r in rows(DATA/"imagenet.csv"):
    if r["model"]!="B" or float(r["lr"])!=3e-6:continue
    assert int(r["samples"])==50000
    for n,key in [(1,"fid1"),(2,"fixed_h036_fid2")]:
        add((r["base"],int(100*float(r["p"])),float(r["beta"]),3e-6),int(r["step"]),n,r[key])
for r in rows(HERE/"paired.csv"):
    if r["model"]!="B/2":continue
    assert r["seed"]=="0" and int(r["samples"])==50000 and (int(r["nfe"])==1 or float(r["h"])==.36)
    for b,field in [(0.,"fid_beta0"),(.1,"fid_beta01")]:
        add(("iMF",50,b,3e-6),int(r["step"]),int(r["nfe"]),r[field])

order=[
    (("MF",0,0.,2.1e-6),"#7c8195","s","--"),
    (("MF",0,.1,2.1e-6),"#ae70a6","s","-"),
    (("MF",0,0.,3e-6),"#27485e","o","--"),
    (("MF",0,.1,3e-6),"#00816d","o","-"),
    (("MF",50,.1,3e-6),"#1895bd","^","-"),
    (("MF",50,.3,3e-6),"#d5682a","^","-."),
    (("MF",75,0.,3e-6),"#494857","D","--"),
    (("MF",75,.1,3e-6),"#275cc1","D","-"),
    (("MF",75,.3,3e-6),"#c43552","D","-."),
    (("iMF",50,0.,3e-6),"#c58b00","P","--"),
    (("iMF",50,.1,3e-6),"#7437aa","P","-")]
assert len(series)==22
with (HERE/"zhuyu-b2-all-curves.csv").open("w",encoding="utf-8",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(["objective","p_percent","beta","lr","step","fid1","fid2","h","eval_seed","samples"])
    for k,*_ in order:
        assert sorted(series[k,1])==sorted(series[k,2])
        for t in sorted(series[k,1]):
            w.writerow([("iMF_shared_boundary" if k[0]=="iMF" else "MF"),*k[1:],t,series[k,1][t],series[k,2][t],.36,0,50000])
cjk=next((f for f in ["Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","PingFang SC"] if any(t.name==f for t in font_manager.fontManager.ttflist)),None)
plt.rcParams.update({"font.family":["DejaVu Sans"]+([cjk] if cjk else []),"axes.unicode_minus":False})
def tr(a,b):return a if cjk else b
ink="#142e48"
gray="#455d74"
fig=plt.figure(figsize=(16,9.6),facecolor="white")
def label(x,y,s,sz=11,c=ink,b=False,ha="left"):
    fig.text(x,y,s,fontsize=sz,color=c,weight="bold" if b else "normal",ha=ha,va="center")
label(.035,.948,tr("ZhuYu B/2   |   11 组后训消融","ZhuYu B/2   |   11 post-training ablations"),22,b=True)
label(.036,.895,"ImageNet-256    /    Batch 256    /    FID-50K ↓    /    Seed 0    /    P = Pr(r = t)",12,gray)
label(.967,.945,tr("固定网格    ·    实测 FID","Fixed grids    ·    Observed FID"),12,gray,ha="right")
def xpos(t):
    return np.interp(t,[6000,24000,72000,200160],[0,34,72,100])
for n,y in [(1,.535),(2,.135)]:
    ax=fig.add_axes([.06,y,.633,.274])
    label(.042,y+.309,"NFE = 1" if n==1 else "NFE = 2    ·    h = 0.36",14,b=True)
    ax.axvspan(34,72,facecolor="#f3f7fa",zorder=-3)
    for border in [34,72]:ax.axvline(border,lw=1,zorder=-1,color="#bfcfdb")
    ax.set_xlim(-1.3,101.3)
    ax.set_ylim(*((5.72,6.28) if n==1 else (4.785,5.29)))
    ticks=[6000,12000,18000,24000,36000,48000,60000,72000,96000,120000,144000,168000,200160]
    ax.set_xticks([xpos(t) for t in ticks],["200.16" if t==200160 else str(t//1000) for t in ticks])
    ax.tick_params(labelsize=10.1,length=0,pad=6,colors=gray)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.spines[["left","right","top"]].set_visible(False)
    ax.spines["bottom"].set_color("#bdced9")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#d7e0e7",lw=.7)
    for k,color,m,ls in order:
        d=series[k,n]
        ts=sorted(d)
        if k==("iMF",50,0.,3e-6):
            assert ts==[6000,12000,18000,24000,72000]
            ax.plot([34,72],[d[24000],d[72000]],color=color,lw=1.6,alpha=.85,ls=(0,(1.1,3.0)))
            ax.plot(72,d[72000],marker=m,color=color,ms=10,mec="white",mew=.8,zorder=14)
            ts=ts[:-1]
        for t,v in zip(ts,ts[1:]):
            assert v-t<=6000
        ax.plot([xpos(t) for t in ts],[d[t] for t in ts],color=color,ls=ls,lw=2.05 if k[0]=="iMF" or k[2]==.1 else 1.7,zorder=3)
        for t in ts:
            ax.plot(xpos(t),d[t],ls="none",marker=m,color=color,ms=(8.6 if m=="P" else 6.3) if t<=72000 else 4.1,mec="white",mew=.63,zorder=5)
    ax.text(.997,1.085,tr("后训步数 (K)","Training steps (K)"),fontsize=10.5,color=gray,ha="right",transform=ax.transAxes)
def rect(x,y,w,h,c):
    fig.add_artist(plt.Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=c,lw=0,zorder=-1))
cols=[.785,.85,.899,.952]
for x,t in zip(cols,[tr("目标","Loss"),"P","β","LR"]):label(x,.828,t,11.6,gray,True,"center")
def rule(y):
    rect(.716,y,.262,.0012,"#d7e1ea")
rule(.807)
for i,(k,c,m,ls) in enumerate(order):
    y=.777-i*.0475-(.009 if i>=4 else 0)-(.009 if i>=6 else 0)-(.009 if i>=9 else 0)
    if i in (4,6,9):rule(y+.028)
    if k[0]=="iMF":rect(.716,y-.021,.262,.042,"#fffae9" if k[2]==0 else "#f6f3fc")
    fig.add_artist(plt.Line2D([.721,.738,.755],[y,y,y],lw=2.05,ls=ls,marker=m,markevery=[1],mec="white",mew=.5,ms=8.4,color=c,transform=fig.transFigure))
    for x,t in zip(cols,[(r"iMF$_{\mathrm{sb}}$" if k[0]=="iMF" else "MF"),str(k[1])+"%",f"{k[2]:g}","3e-6" if k[3]==3e-6 else "2.1e-6"]):label(x,y,t,11.4,c if x==cols[0] else ink,x==cols[0],"center")
rule(.244)
label(.72,.212,tr("黄色点线    |    24K 至 72K","Gold dotted line    |    24K to 72K"),11.7,"#976800",True)
label(.72,.179,tr("中间 7 个测点待补，虚线只连接端点。","Seven missing points. Only endpoints measured."),10.3,gray)
label(.72,.14,tr("sb 表示共享边界，起点为 ZhuYu MF。","sb denotes a shared boundary on ZhuYu MF."),10.3,gray)
label(.038,.049,tr("每个标记代表一次实测。横轴在 24K 和 72K 处改变刻度间距。","The horizontal scale changes at 24K and 72K. Each marker is a measurement. Curves end at the last observation."),11,gray)
label(.72,.106,tr("XT 端点约束    |    β = 0 时关闭","XT endpoint term    |    off at β = 0"),10.3,gray)
label(.72,.070,"B/2  CFG     ω = 1     κ = 0.5     t ∈ [0, 1]",10.3,gray)
fig.savefig(HERE/"zhuyu-b2-all-curves.png",dpi=138,facecolor="white")
