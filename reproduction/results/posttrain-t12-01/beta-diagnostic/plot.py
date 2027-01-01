"""Render this review's measured checkpoints only, including the separate fixed-h audit."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
def rows(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def data(name):
    return json.loads((root/name).read_bytes())

navy='#152B47'
blue='#175DC7'
green='#07805E'
gold='#B55227'
grey='#5C6C80'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':navy,
                     'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':grey})
fig,axes=plt.subplots(4,2,figsize=(13.6,13.9))
fig.subplots_adjust(left=.075,right=.956,top=.893,bottom=.067,wspace=.25,hspace=.67)
fig.text(.075,.962,'β-Flow    /    Measured FID',fontsize=23,weight='bold')
fig.text(.075,.932,'Lower is better.  Each dot is a measured score.  Lines join observations only within one series.',color=grey,fontsize=11)
fig.text(.956,.963,'01 JAN 2027    /    00:56 UTC',ha='right',fontsize=10,weight='bold',color=grey)
def pane(ax,title,xlabel):
    ax.set_title(title,loc='left',pad=10,fontsize=12,weight='bold',color=navy)
    ax.set_xlabel(xlabel,fontsize=9)
    ax.spines[:].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis='y',color='#DCE4EE',linewidth=.8)
    ax.tick_params(length=0,pad=5,labelsize=9)
    ax.set_axisbelow(True)
def line(ax,x,y,color,label,mark='o',annotation=0):
    ax.plot(x,y,lw=2,marker=mark,ms=4.7,color=color,label=label)
    if annotation is not None:
        ax.annotate(f'{y[-1]:.4f}',(x[-1],y[-1]),xytext=(6,annotation),textcoords='offset points',
                    va='center',color=color,weight='bold',fontsize=9)
def legend(ax,loc='best',n=1):
    ax.legend(loc=loc,ncol=n,frameon=True,facecolor='white',edgecolor='none',framealpha=.9,
              handlelength=1.5,columnspacing=1.2,fontsize=8.6)
s=rows('snap-xl-48k.csv')
fix=data('Snap-XL-p50/fid-0048000-h0593122.json')['selected']
assert fix['samples']==50000 and fix['grid'][1]==.593122
for k,ax in enumerate(axes[0],1):
    pane(ax,f'Snap XL/2   ·   NFE {k}', 'Added updates (thousands)')
    for p,c,of in [(.5,blue,-8 if k==1 else 0),(0.,green,6 if k==1 else 0)]:
        r=[i for i in s if float(i['p_equal'])==p and int(i['step'])<=48000]
        x=[int(i['step'])/1000 for i in r]
        y=[float(i[f'fid{k}']) for i in r]
        if p==0 and 42 not in x:
            x.insert(-1,42)
            y.insert(-1,np.nan)
        if k==2 and p==.5:
            ax.scatter(48,y[-1],marker='D',color='white',edgecolors=blue,zorder=4,s=38,label='P=50%   h=0.5 at 48k')
            ax.annotate(f'{y[-1]:.4f}',(48,y[-1]),xytext=(6,0),textcoords='offset points',va='center',color=blue,fontsize=9)
            y[-1]=fix['fid']
        line(ax,x,y,c,('P=50%   fixed h at 48k' if k==2 else 'P=50%') if p else 'P=0',annotation=of)
    ax.set(xlim=(-1.5,56),xticks=range(0,49,6),ylim=(3.2,5.65) if k==1 else (2.26,2.63))
    legend(ax,'upper left' if k==1 else 'upper right',1)
l=rows('L-shared-boundary/L2-120k.csv')
for k,ax in enumerate(axes[1],1):
    pane(ax,f'ZhuYu L/2   ·   shared boundary   ·   NFE {k}','Added updates (thousands)')
    x=[int(i['step'])/1000 for i in l if int(i['step'])<=120000]
    y=[float(i[f'fid{k}']) for i in l if int(i['step'])<=120000]
    ax.axhline(y[0],color=grey,lw=1,ls='--',label='Release')
    line(ax,x,y,blue,'P=50%')
    ax.set(xlim=(-4,146),xticks=range(0,121,20))
    ax.margins(y=.15)
    legend(ax,'upper right',2)
for i,m in enumerate(['I-B','I-XL']):
    ax=axes[2,i]
    pane(ax,'Native iMF   ·   '+['B/2','XL/2'][i]+'   ·   batch 256','Added epochs')
    a=data(m+'/epoch-01-bs256.json')['scores']
    at=[a['release'],a['batch256']]
    if i==0:
        b=data('I-B/epoch-10-bs256.json')['scores']
        at.extend([b['epoch8_batch256'],b['batch256']])
    for j,c in [(1,blue),(2,gold)]:
        rr=[next(u for u in li if u['nfe']==j) for li in at]
        line(ax,[r['epoch'] for r in rr],[r['fid'] for r in rr],c,'NFE '+str(j))
    ax.set(xlim=(-.2,12.1) if i==0 else (-.05,1.2),xticks=[0,1,8,10] if i==0 else [0,1])
    ax.margins(y=.22)
    legend(ax,'center left' if i else 'upper right',2)
ax=axes[3,0]
pane(ax,'IMM XL/2   ·   ImageNet-256   ·   NFE 2','Added updates')
im0,im1=[data('IN-IMM/'+f+'.json') for f in ['epoch-01','step-001500']]
line(ax,[0,312,1500],[im1['release_fid'],im0['fid'],im1['fid']],gold,'CFG 1.25')
ax.set(xlim=(-50,1780),xticks=[0,312,1500])
ax.margins(y=.18)
legend(ax,'upper left')
ax=axes[3,1]
pane(ax,'CIFAR-10   ·   IMM and CTM','Function evaluations (NFE)')
for model,phase,color,marker in [('IMM','release',grey,'s'),('CTM','release',green,'^'),('IMM','post',blue,'o')]:
    xs=[1,2,4,6] if phase=='post' else [4,6]
    ys=[data(f'C-{model}/{phase}-nfe{k}.json')['fid'] for k in xs]
    if phase=='release':
        ax.scatter(xs,ys,c=color,marker=marker,label=model+' release',s=48)
    else:
        ax.plot(xs,ys,lw=2,ms=6,marker=marker,markerfacecolor='none',color=color,label='IMM E8')
    for k,v in zip(xs,ys):
        if phase=='post' or model=='CTM':
            ax.annotate(f'{v:.4f}',(k,v),xytext=(16 if k==2 else 1,10 if phase=='post' else -15),textcoords='offset points',
                        ha='center',color=color,fontsize=9,weight='bold')
ax.set(xticks=[1,2,4,6],xlim=(.25,6.85),ylim=(1.61,3.55))
legend(ax,'upper right')
fig.text(.075,.018,'Snap green 42k has no original EMA.   Blue 48k uses the fixed h=0.593122 recheck.   The hollow diamond is the original search result.',color=grey,fontsize=9)
fig.savefig(here/'fid-review.png',dpi=148,facecolor='white')
