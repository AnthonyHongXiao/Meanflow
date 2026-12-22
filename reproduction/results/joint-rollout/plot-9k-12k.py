"""Recreate the paired 9K to 12K L/2 comparison from verified FID records."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm
p=Path(__file__).resolve().parent
data=json.loads((p/"confirmed.json").read_text(encoding="utf-8"))
fonts={f.name for f in fm.fontManager.ttflist}
zh=next(f for f in ["Microsoft YaHei","PingFang SC","Noto Sans CJK SC","SimHei"] if f in fonts)
navy,gray,blue,orange="#102a43","#546a7c","#175caf","#b44d20"
mpl.rcParams.update({"font.family":[zh,"DejaVu Sans"],"font.size":11,"text.color":navy,"ytick.color":gray,"xtick.color":navy,"axes.unicode_minus":False})
fig,ax=plt.subplots(1,2,figsize=(11,4.6))
fig.subplots_adjust(left=.082,bottom=.243,right=.965,top=.715,wspace=.275)
fig.text(.03,.914,"L/2    从同一份 9K 权重继续训练，降低学习率有用吗？",size=17,weight="bold")
fig.text(.03,.837,"XT 3K 后转 VT    /    λ = 0.3    /    P = 75%    /    Geometric Rollout    /    FID 越低越好",color=gray,size=10.5)
labels=["维持 3e-6","降至 1e-6"]
left=data["l_vt_cool9-9000"]
right=[data[k+"-12000"] for k in ["l_vt_direct_original","l_vt_cool9"]]
for j,a in enumerate(ax):
    k="fid"+str(j+1)
    a.set_title(["一步    两组 FID 均升高","两步    降低 LR 后仅低 0.0017"][j],loc="left",weight="bold",fontsize=12.5,pad=10,color=navy)
    a.spines[:].set_visible(False)
    a.set_axisbelow(True);a.grid(axis="y",lw=.8,color="#d6e1eb")
    a.set(xlim=(8.62,13.18),xticks=[9,12],xticklabels=["9K","12K"],ylim=[(3.81,3.958),(3.553,3.619)][j])
    a.tick_params(length=0,pad=5)
    for i,(color,style) in enumerate([(blue,"-"),(orange,"--")]):
        y=right[i][k]
        a.plot([9,12],[left[k],y],lw=2.4,color=color,ls=style)
        a.scatter(12,y,marker=["o","D"][i],s=46,color=color,zorder=5,edgecolor="white")
        a.annotate(f"{y:.5f}",(12,y),xytext=(9,0 if not j else [7,-9][i]),textcoords="offset points",color=color,weight="bold",va="center",fontsize=10.7)
    a.scatter(9,left[k],s=55,zorder=6,c=navy,edgecolor="white")
    a.annotate(f"{left[k]:.5f}",(9,left[k]),xytext=(0,16 if not j else 10),textcoords="offset points",ha="center",weight="bold",size=10)
fig.legend(handles=[Line2D([0],[0],color=c,marker=m,ls=s,lw=2.4,label=l) for c,m,s,l in zip([blue,orange],["o","D"],["-","--"],labels)],loc="lower left",bbox_to_anchor=(.035,.073),frameon=False,ncol=2,fontsize=10.5)
fig.text(.04,.037,"每点 50,176 张，seed 0。两步中间点从 9K 的 0.20 变为 12K 的 0.224009。连线仅表示两次实测的变化。",color=gray,fontsize=9.6)
fig.savefig(p/"L2-9k-12k.png",dpi=165,facecolor="white")
