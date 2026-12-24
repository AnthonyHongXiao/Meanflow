"""Render paired-analysis.json. Run from the directory containing that file."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from matplotlib import font_manager
base = Path(__file__).resolve().parent
a = json.loads((base / "paired-analysis.json").read_text(encoding="utf-8"))
fonts = {f.name for f in font_manager.fontManager.ttflist}
family = next((name for name in ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"] if name in fonts), "DejaVu Sans")
ink, grey, blue, green, orange = "#142C43", "#475E74", "#155DA6", "#008365", "#B85814"
mpl.rcParams.update({"font.family":family, "axes.unicode_minus":False, "font.size":11, "axes.spines.right":False, "axes.spines.left":False, "axes.spines.top":False, "axes.edgecolor":"#C1CED9", "text.color":ink, "axes.labelcolor":grey, "xtick.color":grey, "ytick.color":grey, "xtick.major.size":0, "ytick.major.size":0})
def style(ax):
    ax.grid(axis="y", color="#DCE4EC", lw=.8)
    ax.set_axisbelow(True)
    ax.margins(x=.025, y=.13)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(pad=6)
def save(fig, name):
    fig.savefig(base / (name+".png"),dpi=165)
    plt.close(fig)
def label(fig, title, subtitle):
    fig.text(.04, .924, title, fontweight="bold", size=17)
    fig.text(.04, .851, subtitle, size=10.5, color=grey)
def batches(ax, j, lim):
    style(ax)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    if lim==20:
        ax.axvspan(19,20,color="#F2F4F6")
    for k,col,mark in [("1024",orange,"^"),("256",green,"s"),("64",blue,"o")]:
        series=a["CIFAR_batch"]["rows"][k][:lim+1]
        ep=[row[0] for row in series]
        fid=[row[j+1] for row in series]
        b=min(range(1,len(fid)),key=fid.__getitem__)
        ax.plot(ep,fid, marker=mark, markersize=4.5,color=col,lw=2.0,label="批量 "+k)
        ax.scatter(b,fid[b],s=121,facecolors="none",edgecolors=col,lw=1.6,zorder=6)
    ax.set_xticks(range(0,lim+1,1 if lim==15 else 2))
    ax.scatter(0,fid[0],s=45,color=ink,zorder=7)
    ax.set_xlabel("后训练轮次")
    ax.set_ylabel("FID")
for j in [1,2]:
    fig,ax=plt.subplots(figsize=(10.7,4.8))
    fig.subplots_adjust(left=.091,right=.967,bottom=.20,top=.767)
    label(fig,f"CIFAR-10    /    NFE = {j}    ·    前 15 轮", "XT    ·    P = 0    ·    LR 3e-6    ·    λ = 0.1    ·    训练种子 11    ·    FID-50K，种子 67")
    batches(ax,j,15)
    h,l=ax.get_legend_handles_labels()
    fig.legend(h[::-1],l[::-1],loc="upper right",bbox_to_anchor=(.984,.987),ncol=3,frameon=False)
    fig.text(.04,.033,"深色点为共同发布起点。圆环标注各组前 15 轮最低 FID。"+("一步采用 1 → 0。" if j==1 else "每轮独立搜路后锁定中间点与噪声标准差。"),size=10,color=grey)
    save(fig,f"batch15-nfe{j}")
fig,axes=plt.subplots(1,2,figsize=(12,4.9))
fig.subplots_adjust(left=.076,right=.975,bottom=.2,top=.706,wspace=.23)
label(fig,"CIFAR-10    /    有效批量与后训练步数","三种批量共同测至第 19 轮。灰色区域内仅批量 256 与 1024 有成绩。")
for j,ax in enumerate(axes,1):
    batches(ax,j,20)
    ax.set_title(f"NFE = {j}",loc="left",fontweight="bold",pad=8)
fig.text(.04,.027,"每组的圆环对应实测轮次内该档最低 FID。批量 64 的第 20 轮缺测，曲线止于第 19 轮。",size=10,color=grey)
h,l=axes[0].get_legend_handles_labels()
fig.legend(h[::-1],l[::-1],loc="upper right",bbox_to_anchor=(.98,.975),ncol=3,frameon=False)
save(fig,"batch20-available")
fig,axes=plt.subplots(1,3,figsize=(12.6,4.5))
fig.subplots_adjust(left=.058,right=.98,bottom=.22,top=.71,wspace=.24)
label(fig,"ZhuYu iMF-BETA    /    中间点相同时的 FID 变化","各面板以本组窗口首个检查点为零。负值表示 FID 降低，纵轴刻度随模型变化。")
for ax,k in zip(axes,["B","L","XL"]):
    series=a[k]
    style(ax)
    x=[row[0]//1000 for row in series]
    ax.set_xticks(x)
    ax.set_xlim(x[0]-.03*(x[-1]-x[0]),x[-1]+.31*(x[-1]-x[0]))
    ax.axhline(0,color="#8297A7",lw=1)
    for j,c in [(1,orange),(2,blue)]:
        y=[r[j]-series[0][j] for r in series]
        ax.plot(x,y,marker="o",lw=2,color=c,label=f"NFE = {j}")
        ax.annotate(f"{y[-1]:+.3f}",(x[-1],y[-1]),xytext=(6,-3),textcoords="offset points",ha="left",color=c,weight="bold")
    ax.set_title(f"{k}/2    ·    h = {series[0][3]:.2f}",loc="left",fontweight="bold")
    ax.set_xlabel("后训练步数（千步）")
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,frameon=False,loc="upper right",bbox_to_anchor=(.988,.982))
fig.text(.04,.03,"B/2 使用额外固定路径。L/2 与 XL/2 使用各检查点独立预选后恰好相同的路径。只比较各自窗口的变化方向。",size=10,color=grey)
save(fig,"fixed-h-change")
fig,axes=plt.subplots(1,3,figsize=(12.6,4.9))
fig.subplots_adjust(left=.064,right=.977,bottom=.235,top=.686,wspace=.24)
label(fig,"XL/2    /    梯度异常前后的训练信号","左、中为每千步中位数。右图只放大绿线，圆圈标出两次触发保护的更新。")
for ax,j,desc in [(axes[0],3,"边界速度预测 RMS"),(axes[1],2,"JVP 范数")]:
    style(ax)
    for k,color in [("P0",green),("P50",blue)]:
        s=a[k]["median_per_1000"]
        ax.plot([p[0]/1000 for p in s],[p[j] for p in s],lw=2,marker="o",color=color,label="P = 0" if k=="P0" else "P = 50%")
    ax.axvline(20.183,color=orange,lw=1,ls="--")
    ax.set_xticks([16,18,20,22,24])
    ax.set_title(desc,loc="left",weight="bold")
    ax.set_xlabel("窗口末步（千步）")
ax=axes[2]
style(ax)
ss=a["P0"]["near_pause"]
for j,color in [(1,green),(2,blue)]:
    for v in ss:
        ax.scatter(v[0]-20000,v[j],c=color,s=13)
    ax.plot([v[0]-20000 for v in ss],[v[j] for v in ss],color=color,lw=1.2)
    for v in ss:
        if v[0] in (20183,20188):
            ax.scatter(v[0]-20000,v[j],facecolors="none",edgecolors=orange,lw=1.5,s=94,zorder=5)
ax.set_xticks([170,180,190,200])
ax.set_title("P = 0    ·    裁剪前梯度与 JVP",loc="left",weight="bold")
ax.set_xlabel("20,000 步后的更新次数")
fig.text(.065,.797,"绿线 P = 0      /      蓝线 P = 50%      /      虚线为首次保护",fontsize=10,color=grey)
fig.text(.712,.797,"绿色为梯度，蓝色为 JVP",fontsize=10,color=grey)
fig.text(.04,.034,"左、中每 10 步取一条记录，剔除异常加密记录的影响。右图保留所有已记录的点。训练信号随时间变化，不能单独指认 FID 恶化原因。",size=10,color=grey)
save(fig,"xl-recovery")
