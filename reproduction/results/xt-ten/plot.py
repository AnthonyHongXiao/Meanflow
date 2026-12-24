"""Rebuild the paired FID and training curves from the published, numeric records."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

root = Path(__file__).resolve().parent
data = json.loads((root / "results.json").read_bytes())
series = data["series"]
font = next(x for x in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
            if x in {f.name for f in fm.fontManager.ttflist})
mpl.rcParams.update({"font.family":font, "axes.unicode_minus":False, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.spines.left":False})
ink, muted, rule = "#152E45", "#53687A", "#DFE7ED"
colors = ["#08675C", "#2456B2", "#BF4A18", "#8146A6"]
names = ["λ=0.1   P=0", "λ=0.1   P=50%", "λ=0.3   P=0", "λ=0.3   P=50%"]
styles = ["-", "--", "-", "--"]
marks = ["o", "s", "D", "^"]


def canvas(title, subtitle, count, height=10.2):
    fig = plt.figure(figsize=(15.6, height))
    fig.text(.044, .942, title, fontsize=22, weight="bold", color=ink)
    fig.text(.046, .898, subtitle, fontsize=12, color=muted)
    fig.text(.955, .944, "FID 越低越好    /    seed 0    /    {:,} 张".format(count),
             ha="right", fontsize=12, color=muted)
    fig.add_artist(Line2D([.044, .955], [.873, .873], transform=fig.transFigure, lw=1, color=rule))
    return fig


def axes(fig, x, y, w, h, title):
    ax = fig.add_axes([x, y, w, h])
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, length=0, labelsize=10, pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.spines["bottom"].set_color(rule)
    ax.grid(axis="y", color=rule, lw=.8)
    ax.set_title(title, fontsize=13, color=ink, weight="bold", pad=10, loc="left")
    return ax


def line(ax, x, y, i, small=False):
    ax.plot(x, y, color=colors[i], lw=1.9 if small else 2.4, ls=styles[i],
            marker=marks[i], ms=5.4 if small else 8, mec="white", mew=.8)


def plot_size(size):
    xl = size == "xl"
    prefix = "XL/2" if xl else "L/2"
    arms = [series[size+"_xt_"+s] for s in ("w1_p0", "w1_p50", "w3_p0", "w3_p50")]
    base = data["base"][size]
    shown = [i for i,a in enumerate(arms) if any(r["step"]==6000 for r in a["eval"])]
    sub = ("ZhuYu 200 轮  ·  LR 3e-6" if xl else "ZhuYu 140 轮  ·  LR 1e-5")
    fig = canvas(prefix+"    /    全程 XT 的首个 6K 检查点",
                 sub+"    ·    训练 seed 137    ·    两步按权重独立搜路    ·    已测齐 %s / 4 组"%len(shown), 50176)
    for i in range(4):
        h = Line2D([.065+.23*i,.095+.23*i],[.84,.84],transform=fig.transFigure,lw=2.2,
                   ls=styles[i],color=colors[i],marker=marks[i],markevery=[1],ms=6)
        fig.add_artist(h)
        fig.text(.105+.23*i,.84,names[i],fontsize=12,color=colors[i],va="center",weight="bold")
    for k,ttl in enumerate(["一步    /    1 → 0", "两步    /    1 → h → 0"],1):
        ax = axes(fig, .076+.466*(k-1),.560,.414,.212,ttl)
        pts = []
        for i in shown:
            r = next(z for z in arms[i]["eval"] if z["nfe"]==k and z["step"]==6000)["selected"]
            pts.append((r["fid"],i,r["grid"][1]))
        b = base[k-1]
        vals = [b]+[p[0] for p in pts]
        delta = max(vals)-min(vals)
        ax.set_xlim(-.37,11.4)
        ax.set_ylim(min(vals)-.17*delta,max(vals)+.22*delta)
        ax.set_xticks([0,6],["发布权重","6K"])
        ax.annotate(f"{b:.4f}", (0,b),xytext=(2,10 if xl else 24),textcoords="offset points",color=ink,fontsize=11)
        for v,i,h in pts:
            line(ax,[0,6],[b,v],i)
            label = f"{v:.4f}" + (f"    h={h:g}" if k==2 else "")
            adjust = (.0015 if i==3 else -.0015 if i==0 else 0) if xl and k==2 else 0
            if xl:
                ax.text(6.35,v+adjust,label,va="center",fontsize=11,color=colors[i],weight="bold")
            else:
                # Spread terminal labels only. Markers stay at their measured FID.
                target = ([4.001, 4.039, 3.961, 3.981] if k==1 else
                          [3.995, 4.035, 3.918, 3.956])[i]
                ax.plot([6.1,6.8],[v,target],color=colors[i],lw=1.1,alpha=.8)
                ax.text(6.95,target,label,va="center",fontsize=11,color=colors[i],weight="bold")
        ax.scatter(0,b,s=62,c=ink,edgecolor="white",zorder=5)
    fig.text(.045,.482,"训练指标    /    每 1K 步的中位数",color=ink,weight="bold",fontsize=15)
    fig.text(.953,.482,"横轴为累计后训练步数，曲线截止于各组最后一个完整窗口",ha="right",color=muted,fontsize=11)
    items = [("loss","总损失   ·   P=0",[0,2]), ("loss","总损失   ·   P=50%",[1,3]),
             ("raw_mse_nondiag","非对角样本 MSE",range(4)), ("bellman_loss","原始 Bellman 损失",range(4)),
             ("grad_norm","裁剪前梯度范数",range(4)), ("jvp_norm","JVP 范数",range(4))]
    limit = max(a["metrics"][-1]["end_step"]//1000 for a in arms)
    for j,(key,title,ix) in enumerate(items):
        ax = axes(fig,.076+.307*(j%3),.313-.213*(j//3),.263,.113,title)
        for i in ix:
            m = arms[i]["metrics"]
            line(ax,[v["end_step"]/1000 for v in m],[v[key] for v in m],i,True)
        ticks = [1]+list(range(2,limit+1,2))
        if limit % 2 and limit>1:
            ticks[-1] = limit
        ax.set_xticks(ticks,[str(u)+"K" for u in ticks])
        ax.set_xlim(.68,limit+.33)
        ax.margins(y=.17)
        ax.yaxis.set_major_locator(MaxNLocator(3))
    fig.text(.045,.024,"前 750 步未加 Bellman 项。不同 P 的总损失分图展示。上方仅连接两次实测，无法由此识别拐点。",
             fontsize=11,color=muted)
    fig.savefig(root/(size+"-6k.png"),dpi=150)
    plt.close(fig)


def plot_b():
    b = dict(series["b_xt_p0_to280"])
    recent = json.loads((root / "current.json").read_bytes())["arms"]["b_xt_p0_to280"]
    last = max(t["step"] for t in b["eval"])
    b["eval"] = b["eval"] + [t for t in recent["eval"] if t["step"] > last]
    end = max(t["step"] for t in b["eval"])
    b["metrics"] = [dict(t, end_step=t["step"]) for t in recent["metrics"] if t["step"] <= end]
    geo = root.parent / "B2-144K" / "geometric"
    rows = {}
    for f in ["confirmed.json","rollout-108k.json"]:
        source = json.loads((geo/f).read_bytes())
        assert source["count"]==50000 and source["confirmation_seed"]==0
        for r in source["rows"]:
            if r["nfe"]==2:
                assert r["grid"]==min(r["screen"],key=lambda z:z[1])[0]
                rows[r["step"]//1000]=[r["nfe1"],r["seed0"],r["fixed_fid"],r["grid"][1]]
    for r in b["eval"]:
        if r["nfe"]==2:
            one = next(t["selected"]["fid"] for t in b["eval"] if t["nfe"]==1 and t["step"]==r["step"])
            rows[r["step"]//1000] = [one,r["selected"]["fid"],r["fixed_B"]["fid"],r["selected"]["grid"][1]]
    x = sorted(rows)
    fig = canvas(f"B/2    /    90K 至 {max(x)}K 的一步和两步 FID",
                 "ZhuYu 240 轮  ·  全程 XT  ·  LR 3e-6  ·  λ=0.1  ·  P=0  ·  训练 seed 137",50000,8.1)
    for k,title in enumerate(["一步   /   1 → 0","两步   /   1 → h → 0"]):
        ax=axes(fig,.079+.464*k,.526,.40,.255,title)
        vals=[rows[s][k] for s in x]
        if k:
            ax.plot(x,[rows[s][2] for s in x],ls="--",color="#778496",marker="s",lw=2,ms=6,label="固定 B，h=0.36")
            ax.plot(x,vals,color=colors[0],marker="o",lw=2.5,ms=7,label="Geometric Rollout")
            ax.legend(loc="lower left", ncol=2, fontsize=9.5,frameon=False,labelcolor=muted)
        else:
            line(ax,x,vals,0)
        xt = x[::2] if len(x)>12 else x
        if xt[-1] != x[-1]: xt[-1] = x[-1]
        ax.set_xticks(xt,[str(u)+"K" for u in xt])
        ax.set_xlim(min(x)-3,max(x)+3)
        ax.margins(y=(.53 if k else .29))
        for i in sorted({vals.index(min(vals)),len(x)-1}):
            ax.annotate(f"{vals[i]:.4f}",(x[i],vals[i]),xytext=(9,16) if i==len(x)-1 else (0,-18),
                        textcoords="offset points",ha="center",color=colors[0],fontsize=11,weight="bold")
    fig.text(.046,.427,"108K 之后的训练指标    /    每 1K 步的中位数",fontsize=14,weight="bold",color=ink)
    for j,(key,title) in enumerate([("bellman_loss","原始 BETA 损失"),("grad_norm","裁剪前梯度范数"),("jvp_norm","JVP 范数")]):
        ax=axes(fig,.079+.307*j,.149,.255,.18,title)
        m=b["metrics"]
        line(ax,[v["end_step"]/1000 for v in m],[v[key] for v in m],0,True)
        ticks = list(range(110, m[-1]["end_step"]//1000+1, 10))
        ax.set_xticks(ticks, [f"{v}K" for v in ticks])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.margins(y=.17)
    fig.text(.045,.046,"横轴为累计后训练步数。两步先用 seed 19、每条路径 8,192 张选出 h，再用 seed 0 评测。固定 B 独立报告。",
             fontsize=11,color=muted)
    fig.savefig(root/"b-progress.png",dpi=150)
    plt.close(fig)


def plot_xl_pair():
    fig = canvas("XL/2    /    6K 后的两组 XT 对照",
                 "ZhuYu 200 轮   ·   LR 3e-6   ·   λ=0.1   ·   训练 seed 137   ·   每份权重独立选路",50176,7.0)
    for i in range(2):
        lft = .076 + i*.164
        fig.add_artist(Line2D([lft,lft+.036],[.818,.818],transform=fig.transFigure,
                              color=colors[i],ls=styles[i],lw=2.4,marker=marks[i],markevery=[1]))
        fig.text(lft+.045,.818,["P = 0","P = 50%"][i],fontsize=13,color=colors[i],weight="bold",va="center")
    fig.text(.955,.818,"两组在 12K 的一步 FID 都高于起点，两步仍低于起点。",
             fontsize=12,ha="right",color=ink,va="center")
    for k,title in enumerate(["一步   /   1 → 0","两步   /   1 → h → 0"],1):
        b=data["base"]["xl"][k-1]
        ax=axes(fig,.078+.467*(k-1),.215,.4,.485,title)
        ax.set_xlim(-1,15.5)
        ax.set_ylim((3.232,3.69) if k==1 else (3.262,3.407))
        ax.set_xticks([0,6,12],["发布权重","6K","12K"])
        ax.axhline(b,color="#93A3B2",ls=":",lw=1.6)
        ax.annotate(f"{b:.4f}",(0,b),xytext=(2,12),textcoords="offset points",
                    color=ink,fontsize=12,weight="bold")
        for i,n in enumerate(["xl_xt_w1_p0","xl_xt_w1_p50"]):
            m=[r["selected"] for r in sorted(series[n]["eval"],key=lambda r:r["step"])
               if r["nfe"]==k and r["step"] in (6000,12000)]
            assert len(m)==2
            vals=[b]+[z["fid"] for z in m]
            line(ax,[0,6,12],vals,i)
            delta = -23 if i==0 else 12
            ax.annotate(f"{vals[1]:.4f}", (6,vals[1]),xytext=(0,delta),textcoords="offset points",
                        ha="center",color=colors[i],fontsize=12,weight="bold",
                        bbox=dict(facecolor="white",edgecolor="none",pad=.5))
            ax.text(12.32,vals[-1],f"{vals[-1]:.4f}",color=colors[i],va="center",fontsize=12,weight="bold")
        ax.scatter(0,b,s=62,c=ink,edgecolor="white",zorder=5)
    fig.text(.076,.098,"两步中间点 h   /   发布权重为 0.25。P=0 从 0.20 改为 0.25，P=50% 从 0.155860 改为 0.224009。",
             color=muted,fontsize=11)
    fig.text(.076,.043,"虚线水平基准为发布权重的 FID。横轴是累计后训练步数，两个面板的纵轴范围不同。本图单列 λ=0.1 的两条轨迹。",
             color=muted,fontsize=11)
    fig.savefig(root/"xl-w1-12k.png",dpi=150)
    plt.close(fig)



def plot_xl_all():
    fig = canvas("XL/2    /    12K 时四组一步均回升，两步仍优于起点",
                 "ZhuYu 200 轮    ·    全程 XT    ·    LR 3e-6    ·    训练 seed 137    ·    Geometric Rollout 逐权重选路", 50176, 7.8)
    for i in range(4):
        xs = .068+.225*i
        fig.add_artist(Line2D([xs,xs+.031],[.823,.823],transform=fig.transFigure,lw=2.3,
                              ls=styles[i],color=colors[i],marker=marks[i],markevery=[1],ms=7))
        fig.text(xs+.044,.823,names[i],fontsize=12,color=colors[i],va="center",weight="bold")
    for k,title in enumerate(["一步   /   1 → 0", "两步   /   1 → h → 0"],1):
        ax=axes(fig,.075+.465*(k-1),.258,.415,.455,title)
        b=data["base"]["xl"][k-1]
        ax.set_xlim(-.65,16.25)
        ax.set_ylim((3.215,4.17) if k==1 else (3.239,3.405))
        ax.set_xticks([0,6,12],["发布权重","6K","12K"])
        ax.axhline(b,color="#93A3B2",ls=":",lw=1.6)
        ax.annotate(f"{b:.4f}",(0,b),xytext=(-5,13),textcoords="offset points",
                    color=ink,fontsize=11,weight="bold")
        for i,s in enumerate(("w1_p0","w1_p50","w3_p0","w3_p50")):
            m={r["step"]:r["selected"] for r in series["xl_xt_"+s]["eval"] if r["nfe"]==k}
            vals=[b,m[6000]["fid"],m[12000]["fid"]]
            line(ax,[0,6,12],vals,i)
            dest=vals[-1] if k==1 else [3.337,3.320,3.303,3.2602][i]
            ax.plot([12.2,12.85],[vals[-1],dest],color=colors[i],lw=1)
            ax.text(13,dest,f"{vals[-1]:.4f}",fontsize=12,color=colors[i],va="center",weight="bold")
            if k==2:
                x0=.068+.225*i
                fig.text(x0,.106,f'{m[6000]["grid"][1]:g}  →  {m[12000]["grid"][1]:g}',
                         color=colors[i],weight="bold",fontsize=12)
        ax.scatter(0,b,s=64,c=ink,edgecolor="white",zorder=5)
    fig.text(.068,.159,"两步中间点 h 的变化    /    6K → 12K，颜色与上方图例对应。发布权重 h = 0.25。",fontsize=11,color=ink)
    fig.text(.068,.044,"横轴为累计后训练步数。水平点线标出发布起点。绿线与橙线分别在 15,967 和 13,474 步停止，两处停点均未测 FID。",fontsize=11,color=muted)
    fig.savefig(root/"xl-12k.png",dpi=150)
    plt.close(fig)


def plot_l_detail():
    p0 = series["l_xt_w1_p0"]["diagnostics"]
    p50 = series["l_xt_w1_p50"]["diagnostics"]
    fig = plt.figure(figsize=(15.6,7.5))
    fig.text(.044,.92,"L/2    /    梯度尖峰与联合保护",fontsize=22,weight="bold",color=ink)
    fig.text(.955,.925,"全程 XT    ·    LR 1e-5    ·    λ=0.1",fontsize=13,ha="right",color=ink)
    fig.text(.046,.85,"左图每 10 步取点，另标两次梯度峰值。右图放大另一个配方停止前的 5 步，阴影表示两项都达到 15。",color=muted,fontsize=12)
    ax=axes(fig,.068,.26,.40,.48,"P=0    /    裁剪前梯度范数")
    regs=p0["regular_steps"]
    ax.plot([v["step"] for v in regs],[v["grad_norm"] for v in regs],color=colors[0],lw=1.8)
    ax.axvline(6000,color="#96A2AF",ls="--",lw=1.4)
    for i,m in enumerate(p0["peaks"]):
        ax.scatter(m["step"],m["grad_norm"],s=55,color=colors[2],zorder=4)
        ax.annotate(f'{m["step"]} 步   {m["grad_norm"]:.2f}',(m["step"],m["grad_norm"]),
                    xytext=(-9 if i==0 else 9, 7),textcoords="offset points",ha="right" if i==0 else "left",
                    color=colors[2],weight="bold",fontsize=11)
    ax.set_ylim(0,106)
    ax.set_xticks([5800,6000,6200,6400,6600,6800,7000])
    ax.margins(x=.025)
    ax=axes(fig,.54,.26,.41,.48,"P=50%    /    6,730 步触发保护")
    last=p50["last_five"]
    x=[v["step"] for v in last]
    for v in last:
        if min(v["grad_norm"],v["jvp_norm"])>=15:
            ax.axvspan(v["step"]-.42,v["step"]+.42,color="#FCF0E6",zorder=-1)
    ax.axhline(15,color="#6F7982",ls=":",lw=1.7)
    ax.text(6725.66,13.45,"15",color=muted,fontsize=10)
    for key,col,marker,txt in [("grad_norm",colors[1],"o","裁剪前梯度范数"),("jvp_norm",colors[3],"D","JVP 范数")]:
        y=[v[key] for v in last]
        ax.plot(x,y,color=col,lw=2.2,marker=marker,ms=7,mec="white",label=txt)
        ax.text(6730.09,y[-1],f"{y[-1]:.2f}",va="center",color=col,weight="bold",fontsize=11)
    ax.legend(frameon=False,loc="lower center",ncol=2,fontsize=11,labelcolor=ink)
    ax.set_ylim(0,41)
    ax.set_xticks(x)
    ax.set_xlim(6725.58,6730.58)
    fig.text(.067,.15,"横轴为后训练步数。P=0 在 6,407 步的 JVP 范数为 0.98，梯度尖峰后继续训练。",color=ink,fontsize=12)
    fig.text(.067,.08,"P=50% 的最后 5 步中有 4 步同时超过阈值。6,730 步已保存训练状态，最近一次正式 FID 仍在 6K。",color=muted,fontsize=12)
    fig.savefig(root/"l-6k-grad.png",dpi=150)
    plt.close(fig)


def plot_l_stop():
    last = series["l_xt_w3_p0"]["diagnostics"]["last_ten"]
    fig = plt.figure(figsize=(15.6,6.4))
    fig.text(.044,.91,"L/2    /    6K 领先组在 6,408 步停止",fontsize=22,weight="bold",color=ink)
    fig.text(.954,.914,"全程 XT    ·    LR 1e-5    ·    λ=0.3    ·    P=0",ha="right",fontsize=13,color=ink)
    fig.text(.046,.836,"横轴为停止前连续 10 次更新的步数。橙色点标出裁剪前梯度范数达到 30 的 8 次更新。",fontsize=12,color=muted)
    x = [v["step"] for v in last]
    for i,(key,title) in enumerate([("grad_norm","裁剪前梯度范数"),("jvp_norm","JVP 范数")]):
        ax = axes(fig,.07+.465*i,.225,.409,.49,title)
        y = [z[key] for z in last]
        ax.plot(x,y,color=ink,lw=2)
        ax.scatter(x,y,s=62,c=[colors[2] if i==0 and v>=30 else colors[0] for v in y],
                   zorder=4,edgecolor="white",lw=.7)
        ax.set_xticks(x)
        ax.set_xlim(x[0]-.5,x[-1]+.6)
        ax.set_ylim(0,115 if i==0 else 1.72)
        if i==0:
            ax.axhline(30,color=colors[2],ls="--",lw=1.3)
            ax.text(6407.96,23,"阈值 30",color=colors[2],ha="right",fontsize=10)
        for index in (y.index(max(y)),len(y)-1):
            ax.annotate(f"{y[index]:.2f}",(x[index],y[index]),xytext=(0,10),textcoords="offset points",
                        ha="center",color=ink,weight="bold",fontsize=11)
    fig.text(.046,.08,"两图纵轴尺度不同。此窗口内 JVP 范数最高仅 1.41，停止由连续窗口内的高梯度触发。6,408 步保留了训练状态，未测 FID。",
             fontsize=11.5,color=muted)
    fig.savefig(root/"l-6408.png",dpi=150)
    plt.close(fig)


def plot_xl_stop():
    d=series["xl_xt_w1_p0"]["diagnostics"]
    fig=plt.figure(figsize=(15.6,6.7))
    fig.text(.045,.916,"XL/2    /    15,967 步触发联合保护",fontsize=22,weight="bold",color=ink)
    fig.text(.953,.92,"全程 XT    ·    LR 3e-6    ·    λ=0.1    ·    P=0",ha="right",fontsize=13,color=ink)
    fig.text(.045,.84,"两图都以更新步数为横轴。左图每 10 步取点，右图放大停止前连续 5 步。横虚线标出两项的联合保护阈值。",fontsize=12,color=muted)
    for i,(key,title) in enumerate([("tail","15,400 至 15,960 步"),("last_five","停止前 5 步    /    阴影内两项均超过 15")]):
        ax=axes(fig,.066+i*.468,.24,.415,.48,title)
        a=d[key]
        x=[v["step"] for v in a]
        if i:
            ax.axvspan(15963.65,15967.35,color="#FCF0E6",zorder=-1)
        ax.axhline(15,ls="--",color="#6F7982",lw=1.4)
        for k,c,m,lab in [("grad_norm",colors[2],"o","裁剪前梯度范数"),("jvp_norm",colors[1],"s","JVP 范数")]:
            y=[v[k] for v in a]
            ax.plot(x,y,color=c,marker=m,ms=7 if i else 3.2,lw=2 if i else 1.5,label=lab)
            if i:
                ax.text(x[-1]+.11,y[-1],f"{y[-1]:.2f}",color=c,weight="bold",va="center",fontsize=11)
        ax.set_ylim(0,46)
        ticks=x if i else range(15400,15961,100)
        ax.set_xticks(ticks,[f'{n:,}' for n in ticks])
        ax.set_xlim((15962.75,15967.64) if i else (15386,15973))
        ax.legend(loc="lower center" if i else "upper left",ncol=2,fontsize=11,labelcolor=ink,frameon=False)
    fig.text(.045,.113,"15,964 至 15,967 步连续四次同时越过阈值，停点已保存。最近一次正式评测在 12K，不能由此推算 15,967 步的 FID。",
             color=ink,fontsize=12)
    fig.savefig(root/"xl-15967.png",dpi=150)
    plt.close(fig)


def plot_xl_stop_w3():
    d=series["xl_xt_w3_p0"]["diagnostics"]
    fig=plt.figure(figsize=(15.6,6.7))
    fig.text(.045,.916,"XL/2    /    13,474 步触发联合保护",fontsize=22,weight="bold",color=ink)
    fig.text(.953,.92,"全程 XT    ·    LR 3e-6    ·    SUM    ·    λ=0.3    ·    P=0",ha="right",fontsize=13,color=ink)
    fig.text(.045,.84,"两图都以更新步数为横轴。左图每 10 步取点，右图放大停止前连续 5 步。横虚线标出两项的联合保护阈值。",fontsize=12,color=muted)
    for i,(key,title) in enumerate([("tail","12,900 至 13,460 步"),("last_five","停止前 5 步    /    阴影内两项均超过 15")]):
        ax=axes(fig,.066+i*.468,.24,.415,.48,title)
        a=d[key]
        x=[v["step"] for v in a]
        if i:
            for row in a:
                if min(row["grad_norm"],row["jvp_norm"])>=15:
                    ax.axvspan(row["step"]-.42,row["step"]+.42,color="#FCF0E6",zorder=-1)
        ax.axhline(15,ls="--",color="#6F7982",lw=1.4)
        for k,c,m,lab in [("grad_norm",colors[2],"o","裁剪前梯度范数"),("jvp_norm",colors[1],"s","JVP 范数")]:
            y=[v[k] for v in a]
            ax.plot(x,y,color=c,marker=m,ms=7 if i else 3.2,lw=2 if i else 1.5,label=lab)
            if i:
                ax.text(x[-1]+.11,y[-1],f"{y[-1]:.2f}",color=c,weight="bold",va="center",fontsize=11)
        ax.set_ylim(0,max(42,max(max(r["grad_norm"],r["jvp_norm"]) for r in a)*1.3))
        ticks=x if i else range(12900,13461,100)
        ax.set_xticks(ticks,[f'{n:,}' for n in ticks])
        ax.set_xlim((13469.55,13474.64) if i else (12886,13473))
        ax.legend(loc="lower center" if i else "upper left",ncol=2,fontsize=11,labelcolor=ink,frameon=False)
    fig.text(.045,.113,"最后五步中有四步同时越过阈值，停点已保存。最近一次正式评测在 12K，不能由此推算 13,474 步的 FID。",
             color=ink,fontsize=12)
    fig.savefig(root/"xl-13474.png",dpi=150)
    plt.close(fig)


def plot_l_failure():
    arm = series["l_xt_w1_p0"]
    diag = arm["diagnostics"]
    pt = diag["unpaired_fid"]
    assert pt["step"] == 12000 and pt["seed"] == 0 and pt["samples"] == 50176
    assert pt["grid"] == [1.,0.] and not diag["nfe2_measured"]
    f6 = next(r["selected"]["fid"] for r in arm["eval"] if r["step"] == 6000 and r["nfe"] == 1)
    fig = canvas("L/2    /    12K 的一步 FID 触发评测保护",
                 "ZhuYu 140 轮    ·    XT    ·    LR 1e-5    ·    λ=0.1    ·    P=0    ·    训练 seed 137    ·    SUM",50176,8.2)
    ax = axes(fig,.077,.245,.395,.516,"一步 FID    /    1 → 0")
    x = [0,6,12]
    y = [data["base"]["l"][0],f6,pt["fid"]]
    line(ax,x,y,0)
    ax.set_xticks(x,["发布权重","6K","12K"])
    ax.set_xlim(-1,13.3)
    ax.set_ylim(0,53)
    ax.axhline(diag["guard_fid"],ls="--",color=colors[2],lw=1.3)
    ax.text(-.4,11.6,"停止阈值 10",fontsize=11,color=colors[2])
    for i,(u,v) in enumerate(zip(x,y)):
        ax.annotate(f"{v:.4f}",(u,v),xytext=(-23,11) if i==1 else (0,11),textcoords="offset points",
                    color=colors[2] if i==2 else colors[0],fontsize=13,ha="center",weight="bold")
    ax.scatter(12,y[-1],color=colors[2],s=85,zorder=5,edgecolor="white")
    for i,(key,title) in enumerate([("raw_mse_nondiag","非对角样本 MSE    /    对数刻度"),("jvp_norm","JVP 范数")]):
        ax=axes(fig,.566,.568-.323*i,.38,.193,title)
        rows=[v for v in arm["metrics"] if v["end_step"]<=12000]
        t=[v["end_step"]//1000 for v in rows]
        if not i:
            ax.set_yscale("log")
            ax.set_yticks([.03,.1,1,10],["0.03","0.1","1","10"])
            ax.minorticks_off()
        line(ax,t,[v[key] for v in rows],1,True)
        ax.set_xticks([1,3,6,9,12],["1K","3K","6K","9K","12K"])
        ax.axvline(6,color=muted,ls=":",lw=1.3)
        ax.margins(y=.16)
    fig.text(.064,.115,"横轴为后训练步数。左图仅连接三次实测。右图每点为 1K 步的中位数，6K 后两项读数下降，一步 FID 却显著恶化。",fontsize=12,color=ink)
    fig.text(.064,.057,"12K 已完成 50,176 张的一步评测，随后停止。两步尚未开始搜路，该检查点不参与两档联合排名。",fontsize=11.5,color=muted)
    fig.savefig(root/"l-12k-stop.png",dpi=150)
    plt.close(fig)


def plot_sum_followup(size, name, upto, output):
    xl = size == "xl"
    arms = [(1, series[name]), (3, series["xl_xt_w3_p50"])] if xl else [(3, series[name])]
    arm = "XL/2" if xl else "L/2"
    label = ("ZhuYu 200 轮    ·    LR 3e-6" if xl else "ZhuYu 140 轮    ·    LR 1e-5    ·    λ=0.3")
    title = ("两组从 12K 到 18K 的一步和两步 FID 都升高" if xl else
             "12K 时两档 FID 均升高，一步增幅更大")
    fig = canvas(arm + "    /    " + title, label + "    ·    P=50%    ·    全程 XT    ·    SUM    ·    训练 seed 137",50176,8.8)
    x = [0] + list(range(6, upto//1000+1, 6))
    if xl:
        for i,(idx,a) in enumerate(arms):
            fig.text(.747+.12*i, .894, ("■  " if i==0 else "▲  ") + f'λ={a["lambda"]}', color=colors[idx], weight="bold", fontsize=14)
    for k, lab in enumerate(("一步    /    1 → 0","两步    /    1 → h → 0"),1):
        ax = axes(fig, .078+.46*(k-1), .538, .398, .245, lab)
        ax.axhline(data["base"][size][k-1],ls=":",lw=1.3,color=muted)
        for idx,a in arms:
            dots = [r for r in a["eval"] if r["step"]<=upto and r["nfe"]==k]
            assert [r["step"] for r in dots]==[t*1000 for t in x[1:]]
            y = [data["base"][size][k-1]] + [r["selected"]["fid"] for r in dots]
            line(ax,x,y,idx)
            for j,(t,v) in enumerate(zip(x,y)):
                if xl and j==0 and idx==3:
                    continue
                yp = -21 if v < (min(y)+max(y))*.5 else 10
                if xl and j>0:
                    yp = 10 if (idx==3)==(k==1) else -21
                ax.annotate(f"{v:.4f}",(t,v),xytext=(0,yp),textcoords="offset points",ha="center",
                            fontsize=11.5,color=colors[idx] if j else ink,weight="bold",
                            bbox={"facecolor":"white","edgecolor":"none","pad":.6})
        ax.set_xticks(x,["发布权重"]+[f"{s}K" for s in x[1:]])
        ax.set_xlim(-1.7,x[-1]+1.7)
        ax.margins(y=.30)
    if xl:
        fig.text(.046,.447,"两步中间点 h    /    Geometric Rollout",fontsize=11.5,color=muted)
        for i,(idx,a) in enumerate(arms):
            h=[0.25]+[r["selected"]["grid"][1] for r in a["eval"] if r["step"]<=upto and r["nfe"]==2]
            fig.text(.319+i*.339,.447,f'λ={a["lambda"]}    '+" → ".join(f"{v:g}" for v in h),fontsize=11.5,weight="bold",color=colors[idx])
    else:
        h = [0.20] + [r["selected"]["grid"][1] for r in dots]
        fig.text(.046,.447,"两步中间点 h    /    从发布权重起，每 6K 由 Geometric Rollout 独立选择",fontsize=11.5,color=muted)
        fig.text(.954,.447,"  →  ".join(f"{v:g}" for v in h),ha="right",fontsize=12,weight="bold",color=colors[idx])
    keys=[("raw_mse_nondiag","非对角样本 MSE"),("grad_norm","裁剪前梯度范数"),("jvp_norm","JVP 范数")]
    for j,(key,lab) in enumerate(keys):
        ax=axes(fig,.077+.307*j,.142,.253,.185,lab)
        for idx,a in arms:
            m=[v for v in a["metrics"] if v["end_step"]<=upto]
            line(ax,[v["end_step"]/1000 for v in m],[v[key] for v in m],idx,True)
        ticks = [1]+list(range(3,x[-1]+1,3))
        ax.set_xticks(ticks,[f"{t}K" for t in ticks])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.margins(y=.2)
    fig.text(.046,.042,"横轴为累计后训练步数。上排水平虚线表示发布起点，两图纵轴范围不同。下排每点为完整 1K 步的中位数。",fontsize=11.5,color=muted)
    fig.savefig(root/output,dpi=150)
    plt.close(fig)


def plot_xl_mean_stop():
    mean = series["xl_xt_w1_p50_mean"]["diagnostics"]
    summed = series["xl_xt_w1_p50"]["diagnostics"]
    fig = plt.figure(figsize=(15.6, 6.9))
    fig.text(.045, .914, "XL/2    /    MEAN 在 4,874 步触发停训保护", fontsize=22, weight="bold", color=ink)
    fig.text(.955, .92, "全程 XT    ·    LR 3e-6    ·    λ=0.1    ·    P=50%", ha="right", fontsize=13, color=ink)
    fig.text(.045, .838, "两组都从 200 轮发布权重起训。左图每 10 步取点，右图放大 MEAN 最后 5 步。虚线为联合保护阈值 15。", fontsize=12, color=muted)
    ax = axes(fig, .066, .24, .415, .48, "裁剪前梯度范数    /    相同训练步数")
    for rec, c, label in [(summed, colors[0], "SUM"), (mean, colors[2], "MEAN")]:
        seq = rec["aligned"]
        ax.plot([r["step"] for r in seq], [r["grad_norm"] for r in seq], color=c, label=label, lw=2, marker="o", ms=3)
    ax.axhline(15, ls="--", color=muted, lw=1.3)
    ax.set_xticks([4200,4300,4400,4500,4600,4700,4800,4870])
    ax.set_xlim(4185,4885)
    ax.set_ylim(0,39)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=12)
    ax = axes(fig, .534, .24, .415, .48, "MEAN 停止前    /    阴影标出两项同时达标的 4 步")
    rows = mean["last_five"]
    x = [r["step"] for r in rows]
    for r in rows:
        if min(r["grad_norm"], r["jvp_norm"]) >= 15:
            ax.axvspan(r["step"]-.42, r["step"]+.42, color="#FCEEE3", zorder=-1)
    ax.axhline(15, ls="--", color=muted, lw=1.3)
    for k,c,m,label in [("grad_norm",colors[2],"o","裁剪前梯度范数"),("jvp_norm",colors[1],"s","JVP 范数")]:
        y = [r[k] for r in rows]
        ax.plot(x,y,color=c,marker=m,ms=7,lw=2,label=label)
        ax.text(x[-1]+.1,y[-1],f"{y[-1]:.2f}",color=c,weight="bold",va="center",fontsize=11)
    ax.set_xticks(x)
    ax.set_xlim(4869.55,4874.67)
    ax.set_ylim(0,81)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=11)
    fig.text(.045,.11,"同一训练种子下，MEAN 在首次 6K 评测前停止。SUM 完成 6K 评测，但两组没有可配对的 FID。", color=ink, fontsize=12)
    fig.savefig(root/"xl-mean-4874.png", dpi=150)
    plt.close(fig)


def plot_xl_20709():
    tail = series["xl_xt_w3_p50"]["diagnostics"]["tail"]
    assert tail[-1]["step"] == 20709
    fig = plt.figure(figsize=(14.4, 5.65))
    fig.text(.048, .885, "XL/2    /    λ=0.3、P=50% 的 XT 在第 20,709 步触发保护", fontsize=20, color=ink, weight="bold")
    fig.text(.048, .797, "ZhuYu 200 轮    ·    LR 3e-6    ·    SUM    ·    训练 seed 137    ·    只显示最后 100 步内记录到的数值", fontsize=12, color=muted)
    for j,(key,lab,ceiling,color) in enumerate([("grad_norm","裁剪前梯度范数",36,colors[2]), ("jvp_norm","JVP 范数",130,colors[3])]):
        ax = axes(fig,.078+.47*j,.20,.397,.462,lab)
        x = [v["step"] for v in tail]
        y = [v[key] for v in tail]
        ax.axvspan(20703,20709,color="#fff0df")
        ax.axhline(15,color=muted,ls="--",lw=1)
        ax.text(20611,15+.045*ceiling,"15",color=muted,fontsize=11)
        ax.scatter(x,y,c=color,s=43,edgecolors="white",lw=.7,zorder=4)
        ax.set_xlim(20607,20719)
        ax.set_ylim(0,ceiling)
        ax.set_xticks([20620,20640,20660,20680,20700])
        ax.annotate(f"{max(y):.2f}", (x[y.index(max(y))],max(y)),xytext=(0,10),textcoords="offset points",ha="center",fontsize=12,weight="bold",color=color)
    fig.text(.048,.065,"横轴为累计后训练步数。每 10 步记录一次，异常另记。虚线为联合告警阈值，浅橙色标出最后五条记录所在区间。",fontsize=11,color=muted)
    fig.savefig(root/"xl-20709.png",dpi=150)
    plt.close(fig)


def plot_cifar_first():
    records = data["cifar"]
    base = [v["fid"] for v in records["official"]["selected"]]
    rows = [(lr, w, p, records[f"xt_lr{lr}_w{w}_p{p}"])
            for lr in ("3e-6", "1e-5") for w in (1, 3) for p in (0, 50)]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.6))
    fig.subplots_adjust(left=.228, right=.969, top=.736, bottom=.177, wspace=.135)
    fig.text(.034, .914, "CIFAR-10    |    首轮八组 XT 的两档 FID 均略低于起点",
             color=ink, weight="bold", fontsize=19)
    fig.text(.035, .847, "Gsunshine SongUNet    ·    781 步    ·    训练 seed 11    ·    评测 seed 67    ·    每点 50,000 张",
             color=muted, fontsize=12)
    fig.text(.035, .757, "峰值 LR       λ        P(r=t)", color=ink, fontsize=12, weight="bold")
    for i, ax in enumerate(axes):
        ax.set_title(f"NFE = {i+1}       官方起点 {base[i]:.6f}", loc="left", pad=10,
                     weight="bold", color=ink, fontsize=13)
        ax.set_xlim(-.00535, .00195)
        ax.set_ylim(7.65, -.65)
        ax.set_yticks([])
        ax.set_xticks([-.005, -.004, -.003, -.002, -.001, 0], ["−5", "−4", "−3", "−2", "−1", "0"])
        ax.tick_params(length=0, colors=muted, pad=7)
        ax.spines["bottom"].set_color(rule)
        ax.grid(axis="x", color=rule, lw=.8)
        ax.axvline(0, color=muted, lw=1.1)
        for y in [1.5, 3.5, 5.5]:
            ax.axhline(y, color=rule, lw=1.2 if y == 3.5 else .6)
        for j, (lr, w, p, rec) in enumerate(rows):
            assert rec["epoch"] == 1 and rec["step"] == 781
            val = rec["selected"][i]["fid"]
            col = "#116A63" if p == 0 else "#3157AC"
            if i == 0:
                for x, label in [(-.49, lr), (-.277, f"0.{w}"), (-.137, f"{p}%")]:
                    ax.text(x, j, label, color=col, transform=ax.get_yaxis_transform(),
                            ha="left", va="center", fontsize=11.5)
            ax.hlines(j, val-base[i], 0, color=col, lw=2.5, alpha=.48)
            ax.scatter(val-base[i], j, marker="s" if p else "o", s=64, color=col, zorder=3)
            ax.text(.00023, j, f"{val:.6f}", color=col, va="center", fontsize=11.5)
    fig.text(.035, .052, "横轴为相对官方的 FID 差值（× 0.001），越靠左越好。右侧数字是实测 FID。两步为每份权重单独选路。", color=muted, fontsize=11.5)
    fig.savefig(root/"cifar-epoch1.png", dpi=160)
    plt.close(fig)


def plot_xl_24k():
    import csv
    p = root / "xl-w1-p50-24k"
    with p.with_suffix(".csv").open(encoding="utf8") as f:
        data = [(int(r["step"])/1000, float(r["nfe1"]), float(r["nfe2"]) if r["nfe2"] else None)
                for r in csv.DictReader(f)]
    assert data[-1][2] is None and data[-1][0] == 24
    fig=plt.figure(figsize=(12,5.6),facecolor='white')
    a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1.55,1]})
    fig.subplots_adjust(left=.075,right=.966,top=.74,bottom=.22,wspace=.24)
    blue='#174DAB';green='#087869';red='#BC3824';dark='#152E45'
    fig.text(.035,.91,'XL/2   原 MeanFlow + XT Bellman',color=dark,fontsize=19,weight='bold')
    fig.text(.035,.846,'ZhuYu 200 轮起训     LR = 3e−6     λ = 0.1     P(r=t) = 50%     FID 越低越好',color='#44596F')
    for ax in [a,b]:
     ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#A2B0BA')
     ax.grid(axis='y',color='#DFE7EE',lw=.9);ax.set_axisbelow(True)
     ax.tick_params(colors='#425A6B',length=0,pad=7)
     ax.set_title('0–18K    已测齐两档 FID' if ax==a else '0–24K    一步 FID 全程',loc='left',color=dark,pad=10,weight='bold',fontsize=12)
     ax.set_xticks([0,6,12,18]+([24] if ax==b else []),['官方','6K','12K','18K']+(['24K'] if ax==b else []))
     ax.set_xlim(-1.85,20 if ax==a else 26.8)
    a.set_ylim(3.245,3.96);b.set_ylim(0,50)
    for j,c,label,m in [(1,blue,'NFE = 1','o'),(2,green,'NFE = 2','s')]:
     x=[d[0] for d in data[:-1]];y=[d[j] for d in data[:-1]]
     a.plot(x,y,lw=2.4,marker=m,color=c,mec='white',ms=8,label=label)
     for i,(xx,yy) in enumerate(zip(x,y)):
      a.annotate('%.4f'%yy,(xx,yy),xytext=(-10 if xx==12 and j==1 else 0,11 if j==1 else -19),textcoords='offset points',color=c,weight='bold',fontsize=10,ha='center')
    a.legend(frameon=False,loc='upper left',ncol=2)
    b.plot([d[0] for d in data],[d[1] for d in data],lw=2.3,marker='o',ms=7,color=blue,mec='white')
    b.scatter([24],[data[-1][1]],c=red,s=90,zorder=5)
    b.text(22.4,data[-1][1],f'{data[-1][1]:.4f}',ha='right',va='center',color=red,fontsize=15,weight='bold')
    b.text(.4,30,'24K 触发保护停止',color=red,weight='bold');b.text(.4,25,'两步 FID 缺测',color=dark)
    fig.text(.035,.080,'每点 50,176 张，seed 0。两步用 Geometric Rollout 单独选点。两图纵轴刻度不同。',color='#44596F',fontsize=10)
    fig.savefig(p.with_suffix('.png'),dpi=175)
    fig.savefig('training-monitor/check-xl24.png',dpi=82)
    plt.close(fig)


if __name__ == "__main__":
    plot_cifar_first()
    plot_xl_24k()
    plot_xl_20709()
    plot_xl_mean_stop()
    plot_sum_followup("l", "l_xt_w3_p50", 12000, "l-p50-12k.png")
    plot_sum_followup("xl", "xl_xt_w1_p50", 18000, "xl-p50-18k.png")
    plot_l_failure()
    plot_xl_stop()
    plot_xl_stop_w3()
    plot_l_stop()
    plot_l_detail()
    plot_xl_pair()
    plot_xl_all()
    plot_size("xl")
    plot_size("l")
    plot_b()
