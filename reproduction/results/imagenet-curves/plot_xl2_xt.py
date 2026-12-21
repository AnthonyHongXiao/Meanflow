"""XL/2 XT trajectories on the common protocol, with separate diagnostics."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import csv, json
d=Path(__file__).resolve().parent
rows=list(csv.DictReader((d.parent/'imagenet-curves/fid.csv').open(encoding='utf-8-sig')))
fonts={f.name for f in fm.fontManager.ttflist}
zh=next(f for f in ['Microsoft YaHei','PingFang SC','Noto Sans CJK SC','WenQuanYi Zen Hei','SimHei'] if f in fonts)
ink,muted,blue,violet,gold,teal='#102C41','#455E72','#285CAB','#824A99','#B25809','#007765'
mpl.rcParams.update({'font.family':[zh,'DejaVu Sans'],'font.size':11.8,'axes.unicode_minus':False,'text.color':ink,
 'axes.titlecolor':ink,'ytick.color':muted,'xtick.color':muted,'lines.solid_capstyle':'round'})
fig,axs=plt.subplots(2,2,figsize=(13.45,8.55))
fig.subplots_adjust(left=.081,right=.96,top=.775,bottom=.174,wspace=.215,hspace=.45)
fig.text(.044,.924,'XL/2   |   三组全程 XT 的单步和多步 FID',size=20.7,weight='bold')
fig.text(.045,.869,'从 ZhuYu 发布权重开始，λ = 0.5。固定几何路径，评测 seed 0，每点 50,176 张。FID 越低越好。',color=muted,size=12.4)
specs=[('50',teal,'o','50%    LR 7.07e-6'),('25',violet,'s','25%    LR 5.77e-6'),('00',gold,'^','0%    LR 5e-6')]
handles=[]
for ax,n in zip(axs.flat,[1,2,4,6]):
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=6)
 ax.grid(axis='y',color='#DBE5EF',lw=.86)
 ax.set_axisbelow(True)
 ax.set_title(f'NFE = {n}'+('     中间点 0.25' if n==2 else ''),loc='left',fontsize=13.7,pad=7,weight='bold')
 ax.set_xlim(2.64,9.96)
 ax.set_xticks([3,4,5,6,7,8,9],[f'{i}K' for i in range(3,10)])
 ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 for suffix,c,m,lab in specs:
  subset=[r for r in rows if r['size']=='XL' and r['arm']=='xl_xt_q'+suffix and int(r['nfe'])==n and r['route'] in ['fixed','stop_selected']]
  assert all(int(x['samples'])==50176 and x['eval_seed']=='0' for x in subset)
  if n==2:assert all(json.loads(x['grid'])==[1,.25,0] for x in subset)
  fix={int(r['step'])/1000:float(r['fid']) for r in subset if r['route']=='fixed' and int(r['step'])<=9000}
  assert sorted(fix)==([3,6] if suffix=='00' else [3,6,9])
  stop,=[r for r in subset if r['route']=='stop_selected']
  tx,fy=int(stop['step'])/1000,float(stop['fid'])
  pts={**fix,tx:fy}
  xs=sorted(pts)
  for start,end in zip(xs,xs[1:]):
   ax.plot([start,end],[pts[start],pts[end]],color=c,ls=':' if suffix=='00' and end==tx else '-',lw=2.3,zorder=2)
  ax.scatter(list(fix),list(fix.values()),marker=m,edgecolors='white',c=c,s=56,linewidth=.7,zorder=4)
  ax.scatter(tx,fy,marker=m,edgecolors=c,facecolors='white',s=60,linewidth=1.65,zorder=5)
  if suffix!='00':ax.annotate(f"{fix[9]:.3f}",(9,fix[9]),xytext=(8,0),textcoords='offset points',ha='left',va='center',weight='bold',fontsize=10.7,color=c)
  if n==1:handles.append(Line2D([0],[0],marker=m,color=c,lw=2.2,ms=6.7,label='P = '+lab))
 ax.margins(y=.145)
handles.append(Line2D([0],[0],ls='None',marker='o',mfc='white',mew=1.5,color=muted,ms=6.8,label='首次保护停点复测'))
fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.039,.827),ncol=4,columnspacing=1.9,handlelength=2.25,fontsize=11.1,frameon=False)
fig.text(.045,.086,'空心点为 7,810、7,431、7,731 步的额外评测，不计入同预算排名。P=0 在 7,901 步再次停训。',color=muted,size=11.1)
fig.text(.045,.039,'12K 只测完部分档位，单独列出    |    P=50%   一步 28.5640、两步 30.2705          P=25%   一步 35.9704',color=ink,size=11.3,weight='bold')
fig.savefig(d/'XL2-XT-curves.png',dpi=152,bbox_inches='tight',pad_inches=.22)
plt.close(fig)
