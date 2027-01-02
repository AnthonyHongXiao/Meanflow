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
fig,axes=plt.subplots(5,2,figsize=(13.6,16.9))
fig.subplots_adjust(left=.075,right=.956,top=.91,bottom=.055,wspace=.25,hspace=.67)
fig.text(.075,.968,'β-Flow    /    Measured FID',fontsize=23,weight='bold')
fig.text(.075,.945,'Lower is better.  Each dot is a measured score.  Lines join observations only within one series.',color=grey,fontsize=11)
fig.text(.956,.969,'02 JAN 2027   /   L/2 123K   ·   B/2 72K',ha='right',fontsize=10,weight='bold',color=grey)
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
s=rows('snap-xl-96k.csv')
fix=data('Snap-XL-p50/fid-0048000-h0593122.json')['selected']
assert fix['samples']==50000 and fix['grid'][1]==.593122
for k,ax in enumerate(axes[0],1):
    pane(ax,f'Snap XL/2   ·   NFE {k}', 'Added updates (thousands)')
    r=[i for i in s if i['origin']=='original' and float(i['p_equal'])==.5 and int(i['step'])<=96000]
    x=[int(i['step'])/1000 for i in r]
    y=[float(i[f'fid{k}']) for i in r]
    if k==2:
        idx=x.index(48)
        ax.scatter(48,y[idx],marker='D',color='white',edgecolors=blue,zorder=4,s=38,label='h=0.5 at 48k')
        ax.annotate(f'{y[idx]:.4f}',(48,y[idx]),xytext=(6,0),textcoords='offset points',va='center',color=blue,fontsize=9)
        y[idx]=fix['fid']
    line(ax,x,y,blue,'P=50%   fixed h at 48k' if k==2 else 'P=50%')
    ax.set(xlim=(-2,115),xticks=range(0,97,12),ylim=(3.2,5.9) if k==1 else (2.20,2.63))
    legend(ax,'lower right' if k==1 else 'upper right',2 if k==2 else 1)
l=rows('L-shared-boundary/L2-continuation.csv')
for k,ax in enumerate(axes[1],1):
    pane(ax,f'ZhuYu L/2   ·   shared boundary   ·   NFE {k}','Added updates (thousands)')
    x=[int(i['step'])/1000 for i in l if int(i['step'])<=123000]
    y=[float(i[f'fid{k}']) for i in l if int(i['step'])<=123000]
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
    else:
        at.append(data('I-XL/step-1029237-bs256.json')['scores'])
    for j,c in [(1,blue),(2,gold)]:
        rr=[next(u for u in li if u['nfe']==j) for li in at]
        line(ax,[r['epoch'] for r in rr],[r['fid'] for r in rr],c,'NFE '+str(j))
        ax.annotate(f"{rr[0]['fid']:.4f}",(rr[0]['epoch'],rr[0]['fid']),xytext=(5,-10 if j==1 and i==0 else 10),
                    textcoords='offset points',va='center',color=c,fontsize=8.6)
    ax.set(xlim=(-.2,12.1) if i==0 else (-.22,6.95),xticks=[0,1,8,10] if i==0 else [0,1,5.68])
    ax.margins(y=.27)
    legend(ax,'upper left' if i else 'upper right',2)
# Standalone native panels use the same series as the combined chart.
    figx, xx = plt.subplots(figsize=(8.6, 4.3))
    figx.subplots_adjust(left=.095, right=.95, top=.78, bottom=.2)
    size = 'XL/2' if i else 'B/2'
    figx.text(.095, .907, f'ImageNet-256    /    iMF-β {size}', size=17, weight='bold')
    figx.text(.095, .836, '50K FID   ·   seed 99   ·   batch 256   ·   LR 3e−6   ·   β = 0.1   ·   P(r=t) = 50%', color=grey, fontsize=10)
    xx.spines[:].set_visible(False)
    xx.set_axisbelow(True)
    xx.grid(axis='y', color='#DCE4EE')
    xx.set(ylabel='FID  ↓', xlabel='Post-training epochs')
    if i:
        xx.set(xlim=(-.32, 6.76), ylim=(1.455, 2.08), xticks=[0,1,2,3,4,5,at[-1][0]['epoch']],
               xticklabels=['0','1','2','3','4','5','5.68'])
    else:
        xx.set(xlim=(-.75, 11.9), ylim=(3.30, 3.85), xticks=[0,1,2,4,6,8,10])
    xx.tick_params(length=0, pad=6)
    for k, c, mark in [(1, blue, 'o'), (2, gold, 's')]:
        actual = [next(u for u in li if u['nfe']==k) for li in at]
        x = [a['epoch'] for a in actual]
        y = [a['fid'] for a in actual]
        xx.plot(x, y, color=c, lw=2.4, marker=mark, ms=6)
        for ep, v in zip(x, y):
            dy = 14 if v > next(u['fid'] for li in at for u in li if u['epoch']==ep and u['nfe']!=k) else -14
            dx = 0 if i else (-6 if ep==0 else 7 if ep==1 else 0)
            xx.annotate(f'{v:.4f}', (ep,v), xytext=(dx,dy), textcoords='offset points',
                        ha='center', va='center', color=c, weight='bold')
        xx.text(x[-1]+(.23 if i else .4), y[-1], f'NFE {k}', color=c, va='center', weight='bold')
    figx.savefig(here/('imf-xl-568.png' if i else 'imf-b-10.png'), dpi=180, facecolor='white')
    plt.close(figx)
ax=axes[3,0]
pane(ax,'IMM XL/2   ·   ImageNet-256   ·   NFE 2','Added updates')
im0,im1=[data('IN-IMM/'+f+'.json') for f in ['epoch-01','step-001500']]
line(ax,[0,312,1500],[im1['release_fid'],im0['fid'],im1['fid']],gold,'CFG 1.25')
ax.set(xlim=(-50,1780),xticks=[0,312,1500])
ax.margins(y=.18)
legend(ax,'upper left')
ax=axes[3,1]
pane(ax,'CTM ADM   ·   ImageNet-64   ·   exact','Student and discriminator updates combined')
ctm=[data('CTM-64/'+path.name)['scores'] for path in sorted((root/'CTM-64').glob('step-*.json'))]
for n,c in [(1,blue),(2,gold)]:
    pts=[next(v for v in a if v['nfe']==n) for a in ctm]
    assert all(v['generated_samples']==50000 and v['sampler']=='exact' and
               v['eval_seed']==0 and v['grid']==pts[0]['grid'] and
               v['reference_sha256']==pts[0]['reference_sha256'] for v in pts)
    xs=[v['step'] for v in pts]
    line(ax,xs,[v['fid'] for v in pts],c,'NFE '+str(n))
    ax.annotate(f"{pts[0]['fid']:.4f}",(0,pts[0]['fid']),xytext=(5,8),textcoords='offset points',
                color=c,fontsize=9)
ax.set(xticks=xs,xlim=(-.04*max(xs),1.2*max(xs)))
ax.margins(y=.22)
legend(ax,'upper right',2)
ax=axes[4,0]
pane(ax,'ZhuYu B/2   ·   shared boundary   ·   P=50%','Added updates (thousands)')
matched=[v for v in rows('beta-diagnostic/matched.csv') if v['model']=='B2_shared']
pair=data('../reconnect-20261229/B-SB-72k.json')
for n,c in [(1,blue),(2,gold)]:
    scores=[pair[f'b_imf_xt_w{w}_p50']['rows'][n-1]['fixed_B'] for w in [0,1]]
    assert all(r['grid']==([1,0] if n==1 else [1,.36,0]) and r['seed']==0 and r['samples']==50000 for r in scores)
    matched.append(dict(step=72000,nfe=n,zero=scores[0]['fid'],regularized=scores[1]['fid']))
    pts=sorted([v for v in matched if int(v['nfe'])==n],key=lambda v:int(v['step']))
    xs=[int(v['step'])/1000 for v in pts]
    for key,name,ls,marker,dy in [('zero','β=0','--','s',-8),
                                 ('regularized','β=0.1','-','o',8)]:
        ys=[float(v[key]) for v in pts]
        ax.plot(xs[:-1],ys[:-1],ls=ls,color=c,marker=marker,ms=5,lw=1.8,
                markerfacecolor='white' if key=='zero' else c,label=f'NFE {n}    {name}')
        ax.plot(xs[-1],ys[-1],color=c,marker=marker,ms=5,markerfacecolor='white' if key=='zero' else c)
        ax.annotate(f'{ys[-1]:.4f}',(xs[-1],ys[-1]),xytext=(8,dy),textcoords='offset points',
                    va='center',color=c,weight='bold',fontsize=9)
ax.set(xticks=xs,xlim=(xs[0]-2,xs[-1]+16))
ax.text(.5,.07,'β=0.1 switched to two GPUs at 54K',ha='center',fontsize=8,color=grey,transform=ax.transAxes)
ax.margins(y=.17)
legend(ax,'center',2)
ax=axes[4,1]
pane(ax,'CIFAR-10   ·   IMM and CTM','Function evaluations (NFE)')
for model,c,rc,mark in [('IMM',blue,grey,'o'),('CTM',green,gold,'s')]:
    xs=[1,2,4,6]
    ys=[data(f'C-{model}/post-nfe{k}.json')['fid'] for k in xs]
    ref=[data(f'C-{model}/release-nfe{k}.json')['fid'] for k in xs[2:]]
    ax.scatter(xs[2:],ref,marker='D',color=rc,s=60,label=model+' release',zorder=3)
    ax.plot(xs,ys,lw=1.9,ms=5,marker=mark,markerfacecolor='white',markeredgewidth=1.4,
            color=c,label=model+' E8',zorder=4)
    for x,y in zip(xs,ys):
        ax.annotate(f'{y:.4f}',(x,y),xytext=(15 if x==2 and model=='IMM' else 0,
                    10 if model=='IMM' else -15),textcoords='offset points',
                    ha='center',color=c,fontsize=9,weight='bold')
ax.set(xticks=[1,2,4,6],xlim=(.25,6.85),ylim=(1.54,3.55))
legend(ax,'upper right',2)
fig.text(.075,.018,'Snap shows P=50% only. At 48K the line uses h=0.593122 and the diamond shows the original choice of h=0.5.',color=grey,fontsize=9)
fig.canvas.draw()
from matplotlib.transforms import Bbox
extent=Bbox.union([a.get_tightbbox(fig.canvas.get_renderer()) for a in axes[2]])
bounds=extent.transformed(fig.dpi_scale_trans.inverted())
note = fig.text(.075, (bounds.y0-.27)/fig.get_figheight(), 'Epoch 0 = measured official EMA.    Paper Table 3, FID at NFE 1 / 2      B/2   3.39 / unreported      ·      XL/2   1.72 / 1.54',fontsize=10,color=grey)
fig.savefig(here/'native-imf.png',dpi=160,bbox_inches=Bbox.from_extents(bounds.x0-.17,bounds.y0-.45,bounds.x1+.17,bounds.y1+.14),facecolor='white')
note.remove()
fig.savefig(here/'fid-review.png',dpi=148,facecolor='white')
