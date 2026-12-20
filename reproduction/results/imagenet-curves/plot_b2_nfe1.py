from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
stem = 'B2-nfe1-120k'
with (root / (stem+'.csv')).open(encoding='utf-8-sig') as f:
    records=list(csv.DictReader(f))
def curve(name):
    return {int(r['step'])//1000:float(r[name]) for r in records if r[name]}

xt=curve('xt_p75')
vt=curve('vt_parent_p75')
switch=curve('xt_after_vt24k_p75')
p0=curve('xt_p0')
diff={k:v-xt[k] for k,v in switch.items()}
assert len(diff)==16 and max(switch)==120 and max(xt)==144
assert all(diff[k]<0 for k in (102,108,114,120))
fonts={f.name for f in fm.fontManager.ttflist}
zh=next(f for f in ['Microsoft YaHei','PingFang SC','Noto Sans CJK SC','WenQuanYi Zen Hei','SimHei'] if f in fonts)
ink,muted,teal,blue,gold,gray,grid='#102C41','#455E72','#007665','#325EAC','#AD5B0C','#687F92','#DCE5EC'
mpl.rcParams.update({'font.family':[zh,'DejaVu Sans'],'font.size':11.5,'axes.unicode_minus':False,'text.color':ink,
    'axes.titlecolor':ink,'ytick.color':muted,'xtick.color':muted,'lines.solid_capstyle':'round'})
fig=plt.figure(figsize=(13.25,8.15),facecolor='white')
ax=fig.add_axes([.085,.399,.87,.386])
di=fig.add_axes([.085,.139,.87,.158])
fig.text(.044,.93,'B/2 一步 FID   |   24K 时 P=0 领先，120K 时 VT→XT 降至 5.9184',size=20,weight='bold')
fig.text(.045,.878,'ZhuYu 240 轮起训     ·     LR 3e-6     ·     λ = 0.1     ·     NFE = 1     ·     采样 seed 0     ·     FID-50K 越低越好',size=12.2,color=muted)
for a in (ax,di):
    a.spines[:].set_visible(False)
    a.set_axisbelow(True)
    a.grid(axis='y',color=grid,lw=.85)
    a.tick_params(length=0,pad=6)
    a.set_xlim(2,148)
    a.set_xticks(list(range(6,145,6)),[f'{t}K' if t in (6,102) or not t%12 else '' for t in range(6,145,6)])
    a.axvspan(99,123,fc='#E8F6F1',zorder=-1)
ax.axvline(24,lw=1.05,ls=(0,(4,3)),color=gray)
ax.set_ylim(5.886,6.309)
ax.set_yticks([5.9,5.95,6.0,6.05,6.1,6.15,6.2,6.25,6.3],[f'{x/100:.2f}' for x in range(590,631,5)])
def line(a,data,c,m,label,ls='-',lw=2.2):
    return a.plot(list(data),list(data.values()),color=c,marker=m,mfc='white',mec=c,mew=1.5,markersize=5.4,ls=ls,lw=lw,label=label)[0]
main=line(ax,switch,teal,'o','24K VT → XT   (P=75%)')
base=line(ax,xt,blue,'s','全程 XT   (P=75%)')
parent=line(ax,vt,gray,'D','切换前的 VT 实测',ls='None')
early=line(ax,p0,gold,'^','全程 XT   (P=0)',ls='--',lw=1.75)
fig.legend([main,base,parent,early],[h.get_label() for h in (main,base,parent,early)],loc='center left',
    bbox_to_anchor=(.061,.828),frameon=False,ncol=4,columnspacing=2.15,handlelength=2.5,fontsize=11.3)
ax.text(22.5,6.269,'24K 切到 XT',color=muted,ha='right',va='center',size=10.6)
ax.text(111,6.259,'102K – 120K',ha='center',color=teal,size=11.5,weight='bold')
ax.text(111,6.212,'切换组连续领先',ha='center',color=teal,size=11)
def callout(a,x,y,tx,ty,c,txt):
    a.annotate(txt,xy=(x,y),xytext=(tx,ty),color=c,weight='bold',fontsize=11.5,ha='center',va='center',
        arrowprops=dict(arrowstyle='-',color=c,lw=1.25,shrinkA=3,shrinkB=4),bbox=dict(fc='white',ec='none',alpha=.95,pad=1.7))
callout(ax,24,p0[24],35,5.953,gold,f'{p0[24]:.6f}')
callout(ax,120,switch[120],110,5.902,teal,f'{switch[120]:.6f}')
callout(ax,120,xt[120],122.5,6.069,blue,f'{xt[120]:.6f}')
ax.plot(120,switch[120],marker='o',ms=7,mfc=teal,mec='white',mew=1.1)
ax.plot(120,xt[120],marker='s',ms=6.8,mfc=blue,mec='white',mew=1.1)
di.set_title('同一步数的 FID 差值     VT→XT 减全程 XT（均为 P=75%）',loc='left',fontsize=12.7,pad=9,weight='bold')
di.set_ylim(-.092,.166)
di.set_yticks([-.05,0,.05,.10,.15],['−0.05','0','+0.05','+0.10','+0.15'])
di.axhline(0,color=gray,lw=1)
di.bar(list(diff),list(diff.values()),width=3.7,color=[teal if d<0 else blue for d in diff.values()])
di.text(17,.070,'全程 XT 更低',ha='center',color=blue,size=10.5)
di.text(17,-.057,'切换组更低',ha='center',color=teal,size=10.5)
di.text(123,-.051,f'120K   −{abs(diff[120]):.6f}',color=teal,weight='bold',size=10.5)
fig.text(.047,.038,'横轴为累计后训步数。切换组 18K 缺测，30K 为切换后首次评测。P=0 的 XT 只作早期参照，未纳入差值。',size=10.9,color=muted)
fig.savefig(root/(stem+'.png'),dpi=155)
plt.close(fig)
