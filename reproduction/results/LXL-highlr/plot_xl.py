"""Replot reported measurements only. Python 3, Matplotlib, CJK sans fonts."""
import json,csv,os
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager as fm
loc=Path(__file__).resolve().parent
for font in ('Microsoft YaHei','Noto Sans CJK SC','Source Han Sans CN','PingFang SC'):
    if any(f.name==font for f in fm.fontManager.ttflist):break
else:raise RuntimeError('Please install a Simplified Chinese sans font')
ink='#132C41';sub='#4D6076';teal='#007B71';red='#C64E21';blue='#325AA6';violet='#814D93';gray='#75879A';gold='#AB6500'
mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'text.color':ink,'axes.labelcolor':sub,'axes.unicode_minus':False,
    'xtick.color':sub,'ytick.color':sub,'axes.titlecolor':ink,'axes.titleweight':'bold','axes.titlesize':14,'font.size':11,
    'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#C9D4DE','lines.solid_capstyle':'round','figure.facecolor':'white','axes.facecolor':'white'})
def chart(r,c,title,subtitle,height=9,top=.775):
    f,aa=plt.subplots(r,c,figsize=(14,height),squeeze=False)
    f.subplots_adjust(top=top,bottom=.92/height,left=.068,right=.972,hspace=.49,wspace=.205 if c==2 else .28)
    f.text(.04,1-.30/height,title,fontsize=20,ha='left',va='top',weight='bold')
    f.text(.04,1-.86/height,subtitle,fontsize=11.2,ha='left',va='top',color=sub)
    return f,aa.flat
def legend(f,handles,y,ncol):
    f.legend(handles=handles,ncol=ncol,loc='upper left',bbox_to_anchor=(.033,y),fontsize=10.7,handlelength=2.1,columnspacing=1.65)
ref=Line2D([],[],color=gray,ls='--',lw=1.4,label='发布起点')

import json
from pathlib import Path
root=Path(__file__).resolve().parent
z=json.loads((root/'verified-records-20261218.json').read_bytes())
rows={v['arm']:[a['selected']['fid'] for a in v['rows']] for k,v in z.items() if k.startswith('arms/xl_') and '/eval/' in k}
assert len(rows)==9
params=[('1e-5','0p3'),('1e-5','0p5'),('3e-6','0p3'),('3e-6','0p5')]
f,aa=chart(2,2,'XL/2   |   3K 时，四个配方的 XT 一步更低，VT 多步更低',
   '同一行连接相同 LR 和 λ 下的两种模式。横轴为 FID，越靠左越好。竖虚线标记同一路径下的发布起点。',8.1,.73)
f.subplots_adjust(left=.123,right=.98,wspace=.38,hspace=.65)
legend(f,[Line2D([],[],color=c,marker=m,ls='None',ms=8,label=k) for k,c,m in [('XT',red,'o'),('VT',teal,'s')]]+[ref],.84,3)
for j,ax in enumerate(aa):
    ax.set_title(['一步','两步  ·  中间点 0.25','四步  ·  固定几何路径','六步  ·  固定几何路径'][j],loc='left',pad=14)
    ax.set_xlim((3.29,3.595) if j==0 else (3.29,3.413))
    ax.set_ylim(-.48,3.73)
    ax.axvline(rows['xl_source'][j],color=gray,ls='--',lw=1.25)
    ax.tick_params(length=0,pad=6,labelsize=10)
    ax.grid(axis='x',color='#E6ECF1',lw=.85)
    ax.set_yticks([3,2,1,0],[f"{lr}   λ={w.replace('p','.')}" for lr,w in params])
    for k,(lr,w) in enumerate(params):
        x,v=[rows['xl_'+m+'_lr'+lr+'_w'+w][j] for m in ['xt','vt']]
        assert (x<v)==(j==0)
        y=3-k
        ax.plot([x,v],[y,y],color='#ACBECB',lw=2.3,zorder=2)
        for val,c,mark in [(x,red,'o'),(v,teal,'s')]:
            ax.plot(val,y,color=c,marker=mark,ms=7,zorder=4)
            ax.annotate(f'{val:.4f}',(val,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=10,color=c,weight='bold',backgroundcolor='white')
f.text(.043,.038,'全局采样 seed 0，每点 50,176 张。这里比较同一步数的检查点，尚无这些配方在 4K 之后的趋势证据。',color=sub,fontsize=10.5)
f.savefig(root/'xl2-pairs.png',dpi=150)
plt.close(f)
