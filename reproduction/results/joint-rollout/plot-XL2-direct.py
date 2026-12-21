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
d=json.loads((p/'XL2-direct.json').read_bytes())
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


def panels(file,title,subtitle,specs,foot):
 fig,axs=plt.subplots(2,2,figsize=(14.7,10.25))
 fig.subplots_adjust(left=.067,right=.945,top=.786,bottom=.17,wspace=.177,hspace=.855)
 fig.text(.038,.93,title,weight='bold',size=20)
 fig.text(.039,.876,subtitle,size=12,color=muted)
 for i,(head,ticks,limits,groups) in enumerate(specs):
  for j,ax in enumerate(axs[i],1):
   style(ax,head+f'   /   NFE = {j}    ·    FID ↓',ticks,limits[j-1])
   ax.set_xlim(-.03*ticks[-1],ticks[-1]*1.14)
   base=d['source'][j-1]
   ax.axhline(base,c=gray,ls=':',lw=1.4)
   for k,(name,label,color,marker,ls) in enumerate(groups):
    pts={0:base,**{r[0]/1000:r[j]for r in frames[name]if r[0]<=ticks[-1]*1000 and r[j] is not None}}
    if name=='X4' and j==1:pts[5]=float('nan')
    curve(ax,pts,color,marker,ls,2.35,name+'   '+label,7-k)
    t=max(pts)
    adj={('X6',2):6,('X7',2):-6,('V2',1):2,('V4',1):-12,('V5',1):13,('V6',2):12,('V5',2):0,('V4',2):-9,('X9',2):-16,('X9',1):17}.get((name,j),0)
    ax.annotate(name,(t,pts[t]),xytext=((-15 if name=='X9' else 9),adj),textcoords='offset points',ha='left',va='center',weight='bold',fontsize=11,color=color,bbox=dict(fc='white',alpha=.92,pad=.2,ec='none'))
   if j==1:ax.legend(loc='upper left',bbox_to_anchor=(-.06,-.171),ncol=len(groups),frameon=False,fontsize=11,columnspacing=2.2,handlelength=2.35)
 for i,txt in enumerate(foot):
  fig.text(.038,.066-i*.034,txt,size=10.8,color=muted)
 fig.savefig(p/file,dpi=165)
 plt.close(fig)
panels('XL2-direct.png','ImageNet XL/2   |   200 轮发布权重起训，P = 75% 的八组对照',
 '每一行使用同一种参数化，图例分别标明 ARM、LR 和 λ。灰色水平线为发布权重的 FID。',
 [('全程 XT',[0,3,4,5,6],[(3.287,3.67),(3.25,3.45)],[
 ('X4','1e-5   λ=0.3',gold,'D','-'),('X6','3e-6   λ=0.3',blue,'o','-'),
 ('X7','3e-6   λ=0.5',teal,'s','--'),('X8','1e-5   λ=0.5',coral,'^','--')]),
 ('全程 VT',[0,3,4,5,6],[(3.27,4.23),(3.28,3.47)],[
 ('V2','1e-5   λ=0.3',gold,'D','-'),('V4','3e-6   λ=0.3',blue,'o','-'),
 ('V5','3e-6   λ=0.5',teal,'s','--'),('V6','1e-5   λ=0.5',coral,'^','--')])],
 ['固定路径对照，seed 0，每点 50,176 张。两步路径统一为 1 → 0.25 → 0。横轴为从发布权重开始的后训练步数。各图纵轴刻度不同。',
  'X4 在 5K 缺测，6K 只有一步 FID。V2 在第 6K 步之后才降 LR，图中实测点均使用原 LR。'])
panels('XL2-diagonal-direct.png','ImageNet XL/2   |   λ = 0.1 对照与对角概率消融',
 'X1 为在训 XT，LR = 1.5e-6、λ = 0.1、P 从 0 升至 50%。截至 '+d['asof']+' 已训练 '+f"{d['step']:,}"+' 步，未到首测。',
 [('P = 75%，λ = 0.1',[0,6,12],[(3.15,4.82),(3.31,3.78)],[
 ('X3','全程 XT   3e-6',blue,'o','-'),('V1','全程 VT   3e-6',gold,'D','--')]),
 ('全程 XT，λ = 0.5',[0,3,6,9],[(3.20,4.88),(3.19,3.93)],[
 ('X9','5e-6   P=0',teal,'^','-'),('X10','5.774e-6   P=25%',gold,'D','--'),('X11','7.071e-6   P=50%',coral,'s','-')])],
 ['固定路径对照，seed 0，每点 50,176 张。两步中间点为 0.25。下排包括 7,431、7,731、7,810 步的保护停点复测。',
  'X9 到 7,731 步后无新 FID。X10 和 X11 在 12K 的异常值见单独图。P 与 LR 同时变化，不能仅据这些差异判定 P 的作用。'])
l=json.loads((p/'L2-direct.json').read_bytes())
fig,axs=plt.subplots(1,2,figsize=(13.7,5.8))
fig.subplots_adjust(left=.068,right=.965,bottom=.27,top=.723,wspace=.18)
fig.text(.043,.905,'提前终止的全程 XT   |   保留发散前后的实测点',size=19,weight='bold')
fig.text(.044,.824,'两种尺寸分别使用自己的固定两步路径。上升表示 FID 恶化。缺测点不填补。',size=12,color=muted)
for i,ax in enumerate(axs):
 style(ax,['L/2   ·   X5，1e-4，λ=0.5，P=75%','XL/2   ·   X10 和 X11，λ=0.5'][i],[0,3,6] if not i else [0,3,6,9,12])
 ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
 for name,c in ([('X5',purple)] if not i else [('X10',gold),('X11',coral)]):
  dat=d if i else l
  for j in [1,2]:
   series={0:dat['source'][j-1],**{r[0]/1000:r[j] for r in dat['fids'][name] if r[j] is not None}}
   curve(ax,series,c,'o' if j==1 else 's','-' if j==1 else '--',2.1,f'{name}  NFE={j}')
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),frameon=False,ncol=2,fontsize=10.5)
fig.text(.036,.031,'L/2 的 X5 在 6K 一步和两步为 337.39、341.92。XL/2 在 12K 的 X10 一步为 35.97，X11 一步和两步为 28.56、30.27。',size=10.8,color=muted)
fig.savefig(p/'LXL-outliers.png',dpi=160)
plt.close(fig)
