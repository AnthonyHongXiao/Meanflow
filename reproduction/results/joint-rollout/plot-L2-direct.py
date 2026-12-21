"""Reproduce the paired L/2 curves from the release checkpoint, with no XT/VT switches."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from matplotlib import font_manager as fm
from pathlib import Path
import json
p=Path(__file__).resolve().parent
d=json.loads((p/'L2-direct.json').read_bytes())
frames=d['fids']
fonts={f.name for f in fm.fontManager.ttflist}
zh=next(k for k in ['Microsoft YaHei','PingFang SC','Noto Sans CJK SC','SimHei'] if k in fonts)
ink,muted,blue,coral,teal,gray,gold,purple='#142E45','#4C6277','#1857A6','#BE4034','#00796A','#6B8195','#AC6200','#744295'
mpl.rcParams.update({'font.family':[zh,'DejaVu Sans'],'font.size':11.4,'axes.unicode_minus':False,
 'text.color':ink,'axes.titlecolor':ink,'ytick.color':muted,'xtick.color':muted,
 'lines.solid_capstyle':'round','axes.formatter.useoffset':False})
def style(ax,title,ticks,lims=None):
 ax.set_title(title,loc='left',weight='bold',pad=12,size=14)
 ax.grid(axis='y',color='#d5e1ed',lw=.8)
 ax.set_axisbelow(True);ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=6);ax.set_xticks(ticks,[str(x)+'K' if x else '0' for x in ticks])
 ax.set_xlim(-.2,ticks[-1]+.65)
 if lims:ax.set_ylim(*lims)
 ax.yaxis.set_major_locator(MaxNLocator(nbins=5));ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
def curve(ax,pt,c,m='o',s='-',width=2.5,label=None,z=4):
 x=sorted(pt)
 ax.plot(x,[pt[k] for k in x],c=c,marker=m,ls=s,lw=width,mec='white',mew=.8,ms=7.8,label=label,zorder=z)
def note(ax,xy,s,offset,c):
 ax.annotate(s,xy=xy,xytext=offset,textcoords='offset points',ha='center',va='center',color=c,fontsize=10.5,
  weight='bold',bbox=dict(fc='white',alpha=.9,ec='none',pad=1.2),zorder=11)

fig,axs=plt.subplots(2,2,figsize=(14.85,10.1))
fig.subplots_adjust(left=.068,right=.949,top=.742,bottom=.155,wspace=.19,hspace=.81)
fig.text(.039,.94,'ImageNet L/2   |   从 140 轮发布权重直接起训的 ARM',weight='bold',size=21)
fig.text(.04,.893,'各组均全程使用同一种参数化。旧评测统一为 seed 0、50,176 张，两步路径为 1 → 0.20 → 0。',color=muted,size=12)
fig.text(.04,.847,'X1   当前 XT    ·    1.5e-6    ·    λ = 0.1    ·    P 从 0 升至 50%    ·    '+f"已训练 {d['step']:,} 步，未到 3K 首测",size=12,color=teal,weight='bold')
fig.text(.95,.95,d['asof'],ha='right',color=muted,size=10.5)
specs=[
 [('X2','3e-6',.1,50,coral,'o','-'),('X3','3e-6',.1,75,blue,'s','-'),('X4','1e-5',.3,75,gold,'D','--'),('X0','3e-6',0,75,gray,'X','None')],
 [('V1','3e-6',.1,75,blue,'o','-'),('V2','1e-5',.3,75,gold,'D','--'),('V3','1e-4',.5,75,purple,'s','-.')]]
for i,spec in enumerate(specs):
 for j,ax in enumerate(axs[i],1):
  ticks=([0,3,6,9,12,15,18]if not i else [0,3,6,9,12])
  style(ax,('全程 XT'if not i else '全程 VT')+f'   /   NFE = {j}     ·     FID ↓',ticks,
        ([(3.76,4.88),(3.60,4.92)],[(3.855,4.15),(3.58,3.83)])[i][j-1])
  ax.set_xlim(-.37,ticks[-1]+(1.55 if not i else 1.22))
  base=d['source'][j-1]
  ax.axhline(base,c=gray,ls=':',lw=1.4)
  for name,lr,w,pct,c,m,ls in spec:
   pts={k//1000:row[j] for row in frames[name] for k in [row[0]]}
   if len(pts)>1:pts[0]=base
   curve(ax,pts,c,m,ls,width=2.3,label=f'{name}   {lr}   λ={w}   P={pct}%',z=9 if name=='X0' else 4)
   if name!='X0':
    t=max(pts)
    y=pts[t]
    shift={('X3',1):-13,('X4',1):22,('V1',1):-8,('V2',1):9,('V1',2):-10,('V2',2):10}.get((name,j),0)
    ax.annotate(name,(t,y),xytext=(10,shift),textcoords='offset points',color=c,va='center',weight='bold')
  if j==1:
   ax.legend(loc='upper left',bbox_to_anchor=(-.067,-.168),ncol=len(spec),frameon=False,fontsize=10.6,handlelength=2.3,columnspacing=1.48)
fig.text(.042,.06,'灰色水平线为发布权重。X0 是纯 MeanFlow 对照，仅测过 6K。X5（XT，1e-4，λ=0.5，P=75%）发散，见单独的异常值图。',size=10.7,color=muted)
fig.text(.042,.025,'X5 在 6K 的一步 / 两步 FID 为 337.39 / 341.92。各图纵轴范围不同。曲线仅连接实测点，未绘制任何 XT 与 VT 之间的切换组。',size=10.7,color=muted)
fig.savefig(p/'L2-direct.png',dpi=165)
plt.close(fig)
