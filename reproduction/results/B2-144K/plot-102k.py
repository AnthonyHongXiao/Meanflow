from pathlib import Path
import csv, json, runpy
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter,MaxNLocator
from PIL import Image
root=Path(__file__).resolve().parent
p=root.parent/'imagenet-curves'
s=(p/'plot.py').read_text(encoding='utf8')
exec(s[:s.index('def plot(')],{'__file__':str(p/'plot.py')})
ink,muted,blue,gray,red,teal='#152F45','#486077','#165EB1','#788999','#B14732','#008071'
def get(names):
 a={}
 for r in csv.DictReader((p/'fid.csv').open(encoding='utf-8-sig')):
  if r['size']!='B' or r['arm'] not in names or r['route']!='fixed':continue
  t=int(r['step'])//1000;n=int(r['nfe'])
  if t>102 or n not in (1,2):continue
  assert int(r['eval_seed'])==0 and int(r['samples'])==50000 and json.loads(r['grid'])==([1,0] if n==1 else [1,.36,0])
  assert (t,n) not in a
  a[t,n]=float(r['fid'])
 return a
x=list(range(6,103,6))
a=get(['b2_xt_r0_lr3e-6_w0p1','b2_xt_r0_lr3e-6_w0p1_to144'])
b=get(['lr3e-6_w0p1_official_state'])
assert len(a)==len(b)==34 and a.keys()==b.keys()
def axis(ax,title,ticks):
 ax.set_title(title,loc='left',size=14,weight='bold',pad=12)
 ax.spines[:].set_visible(False);ax.grid(axis='y',c='#d8e3ed',lw=.85);ax.set_axisbelow(True)
 ax.set_xticks(ticks,[str(t)+'K' for t in ticks]);ax.tick_params(length=0,pad=5,labelsize=10.4)
 ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
def save(fig,name):
 fig.savefig(root/(name+'.png'),dpi=165,facecolor='white');plt.close(fig)
 im=Image.open(root/(name+'.png'));im.thumbnail((960,650));im.save(root/(name+'-preview.png'))
fig,axs=plt.subplots(1,2,figsize=(13.6,5.78))
fig.subplots_adjust(left=.061,right=.962,top=.71,bottom=.184,wspace=.173)
fig.text(.041,.884,'ImageNet B/2   |   一步在 102K 创新低，两步最低在 90K',weight='bold',size=20)
fig.text(.043,.811,'全程 XT    /    LR = 3e-6    /    λ = 0.1    /    从 240 轮发布权重起训    /    仅比较共同测齐的 17 个检查点',size=12,color=muted)
for n,ax in enumerate(axs,1):
 axis(ax,'NFE = '+str(n)+'    ·    FID ↓',[6,24,42,60,78,90,102])
 ax.set_xlim(2,119);ax.set_ylim((5.798,6.226) if n==1 else (4.799,5.208))
 ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 ax.axvspan(90,102,color='#eef5fb',zorder=-1)
 for d,clr,ls,name in [(b,gray,'--','75%'),(a,blue,'-','0%')]:
  y=[d[t,n] for t in x]
  ax.plot(x,y,color=clr,marker='o',mec='white',mew=.8,ms=6.2,ls=ls,lw=2.55 if d==a else 1.95)
  ax.text(104.5,y[-1],f'{y[-1]:.4f}',ha='left',va='center',size=11,c=clr,weight='bold')
 best=min(x,key=lambda k:a[k,n])
 ax.scatter([best],[a[best,n]],s=83,edgecolor=blue,facecolor='white',lw=2,zorder=6)
 ax.annotate(f'{best}K 最低  {a[best,n]:.4f}',xy=(best,a[best,n]),xytext=(45 if n==1 else 35,a[best,n]-.036),size=11.4,weight='bold',color=blue,arrowprops=dict(arrowstyle='->',lw=1.25,color=blue,shrinkB=6))
fig.legend(handles=[Line2D([],[],ls=ls,color=clr,marker='o',lw=2.4,label=name)for ls,clr,name in [('-',blue,'P = 0'),('--',gray,'P = 75%')]],loc='upper right',bbox_to_anchor=(.97,.792),ncol=2,frameon=False,fontsize=11.4)
fig.text(.042,.055,'横轴为累计后训练步数。每点 50,000 张，评测 seed 0。一步 1 → 0，两步使用固定 Geometric B 路径 1 → 0.36 → 0。',size=11,color=muted)
save(fig,'B2-FID-102K')
rows=list(csv.DictReader((root/'p0-loss-105k.csv').open()))
x=[int(r['step'])/1000 for r in rows]
fig,axs=plt.subplots(2,2,figsize=(13.6,8.1))
fig.subplots_adjust(left=.089,right=.964,top=.764,bottom=.14,wspace=.20,hspace=.44)
fig.text(.043,.914,'ImageNet B/2   |   P = 0 的训练指标至 105K',size=20,weight='bold')
fig.text(.045,.855,'每点为过去 3K 步训练日志的中位数    /    浅蓝色区间为 90K 至 102K    /    各图纵轴局部放大',size=12,color=muted)
for i,(ax,key,label,fmt,lim) in enumerate(zip(axs.flat,['loss','bellman_loss','grad_norm','jvp_norm'],['总损失与 MeanFlow 主损失','Bellman 损失  ·  未乘 λ，单位 10⁻³','梯度范数  ·  裁剪前','JVP 范数'],['%.4f','%.2f','%.2f','%.2f'],[(.99733,.99935),(.84,1.19),(.279,.347),(1.999,2.201)])):
 axis(ax,label,[3,18,36,54,72,90,105])
 ax.set_xlim(0,108);ax.set_ylim(lim)
 ax.yaxis.set_major_formatter(FormatStrFormatter(fmt));ax.axvspan(90,102,color='#eef5fb',zorder=-1)
 ax.plot(x,[float(r[key])*(1000 if i==1 else 1)for r in rows],color=blue if i!=1 else teal,lw=1.9,ms=4,marker='o',label='总损失')
 if i==0:
  ax.plot(x,[float(r['main_loss']) for r in rows],ls='--',color=gray,lw=1.65,label='MeanFlow')
  ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=10.4)
fig.text(.043,.045,'λ = 0.1。总损失按每条日志计算后再取中位数。训练指标已到 105K，FID 只测至 102K。',size=11.3,c=muted)
save(fig,'B2-loss-105K')
