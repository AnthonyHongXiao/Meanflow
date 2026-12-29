"""Recreate the figure PDFs and check numerical statements from archived scores."""
from pathlib import Path
from pairs import trunc
from statistics import NormalDist
import csv, json, math
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
root=Path(__file__).resolve().parents[1]
d=root/'data'
out=root/'figures'
out.mkdir(exist_ok=True)
def read(name):
    with (d/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def obj(s):
    return json.loads((d/(s+'.json')).read_text())
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
    'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold','axes.titlepad':7,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#ADB9C4','axes.axisbelow':True,
    'axes.labelcolor':'#213444','text.color':'#182937','xtick.color':'#3C5062','ytick.color':'#3C5062',
    'xtick.major.size':0,'ytick.major.size':0,'axes.grid':True,'axes.grid.axis':'y',
    'grid.color':'#DBE2E6','grid.linewidth':.6,'pdf.fonttype':42,'lines.linewidth':1.8})
navy,blue,teal,red,gray='#192D41','#264E9E','#087662','#B5421F','#536675'
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.055,metadata={'CreationDate':None})
    plt.close(fig)
data=read('imagenet')
def run(size,base='iMF',p=.5,b=.1):
    subset=[r for r in data if r['model']==size and r['base']==base and float(r['beta'])==b and float(r['p'])==p and float(r['lr'])==3e-6]
    assert len(set(int(r['step']) for r in subset))==len(subset)
    return {int(r['step'])/1000:np.array([float(r['fid1']),float(r['fixed_h036_fid2'] or r['fid2']),.36 if r['fixed_h036_fid2'] else float(r['h'])]) for r in subset}
xl=run("XL")
x=np.array(sorted(s for s in xl if s>=9))
assert all(xl[s][2]==.68 for s in x)
ys=np.array([xl[s][:2] for s in x])
assert np.all(np.diff(ys[x<=33,0])>0) and np.all(np.diff(ys[x<=33,1])<0)
fig,(a,b)=plt.subplots(1,2,figsize=(7.05,2.20),gridspec_kw={'width_ratios':[1.68,1],'wspace':.4})
a.set_title('(a)  Same weights, two inference budgets',loc='left')
a.axvspan(9,24,color='#ECEEF6',zorder=-2)
for j,c,lab in [(0,red,'One call'),(1,teal,'Two calls')]:
    a.plot(x,ys[:,j],color=c,marker=['o','s'][j],ms=2.3)
    a.text(82,[4.95,2.86][j],lab,color=c,weight='bold')
    for s in (9,24):
        v=xl[s][j]
        a.scatter(s,v,s=26,facecolor=c,edgecolor='white',linewidth=.7,zorder=5)
        a.annotate(trunc(v),(s,v),xytext={(0,9):(-6,10),(0,24):(-8,9),(1,9):(-6,-15),(1,24):(0,-14)}[j,s],textcoords="offset points",color=c,ha='center',fontsize=8.3)
a.set(xlim=(3,123),ylim=(2.12,5.45),xticks=[9,24,39,60,90,120],yticks=[2.5,3,3.5,4,4.5,5],ylabel='FID',xlabel='XL/2 post-training updates (thousands)')
a.xaxis.labelpad=5
b.set_title('(b)  Two-call FID by hop',loc='left')
b.set(xlim=(0,2),ylim=(2,0),xticks=[.5,1.5],xticklabels=['9k','24k'],yticks=[.5,1.5],yticklabels=['9k','24k'],xlabel='Second hop',ylabel='First hop')
b.xaxis.labelpad=5
b.grid(False)
b.spines['bottom'].set_visible(False)
summary=obj('A_summary')
for i,t in enumerate("AB"):
    for j,u in enumerate("AB"):
        v=summary['formal']['fid'][t+u]
        col=['#E5EAF4','#C8E0E0','#76B3AC','#066858'][2*i+j]
        b.add_patch(Rectangle((j+.013,i+.016),.974,.968,color=col,lw=0))
        b.text(j+.5,i+.5,trunc(v),va='center',ha='center',fontsize=11,weight='bold',color='white' if i+j==2 else navy)
save(fig,'split')
for stream in ('formal','screen'):
    q=summary[stream]['fid']
    w1=(q['BA']-q['AA']+q['BB']-q['AB'])/2
    w2=(q['AB']-q['AA']+q['BB']-q['BA'])/2
    assert abs(w1+w2-q['BB']+q['AA'])<1e-10
    print(stream, 'first/second, first share',w1,w2,w1/(w1+w2))
# The scalar illustration uses q=0 and p=1 with a frozen squared main term.
fig,aa=plt.subplots(1,2,figsize=(7.04,1.61),gridspec_kw={'wspace':.25})
u=np.linspace(-1.55,1.6,490)
for i,a in enumerate(aa):
    a.set_title(['(a)  Hinge ranks errors','(b)  Quadratic agreement moves the optimum'][i],loc='left',fontsize=9.4)
    a.axvspan(-1,1,color='#E9F3F1',zorder=-2)
    a.set(xticks=[-1,0,1],xticklabels=[r'$-1$',r'$0=q$',r'$1=p$'],xlim=(-1.55,1.6))
    a.axvline(0,lw=.75,color='#788692',ls='--')
aa[0].plot(u,np.maximum(np.abs(u)-1,0),color=teal,lw=2.3)
aa[0].set(ylim=(-.04,.62),yticks=[0,.25,.5],ylabel='Penalty')
aa[0].text(0,.27,'Zero penalty',ha='center',color=teal,weight='bold')
aa[0].text(0,.16,r'$|u-q|\leq |p-q|$',ha='center',color=teal)
aa[1].plot(u,u**2,color=gray,ls='--',lw=1.4)
aa[1].plot(u,u**2+(u-1)**2,color=blue)
aa[1].set(xlim=(-.75,1.65),ylim=(-.09,2.91),yticks=[0,1,2],xticks=[-.5,0,.5,1,1.5],xticklabels=['',r'$0=q$',r'$1/2$',r'$1=p$',''],ylabel='Loss')
aa[1].scatter([0,.5],[0,.5],s=21,color=[gray,blue],zorder=5)
aa[1].text(.45,2.35,r'$u^2 + (u-1)^2$',ha='center',c=blue)
aa[1].text(1.44,1.52,r'$u^2$',c=gray)
aa[1].annotate(r'$u^\star$',xy=(.5,.5),xytext=(.5,1.3),ha='center',color=blue,arrowprops={'arrowstyle':'->','color':blue,'lw':.8})
save(fig,'hinge')
# Diagonal ratio and penalty have different effects.
b2={(int(r['step'])//1000,int(r['nfe']),float(r['beta'])):float(r['fid']) for r in read('b2_72k') if float(r['p'])==.75 and float(r['lr'])==3e-6}
steps=np.arange(6,73,6)
def diff(n):return np.array([b2[k,n,.1]-b2[k,n,0] for k in steps])
assert [int((diff(n)<0).sum()) for n in [1,2,4,6]]==[4,1,0,0]
fig,aa=plt.subplots(1,2,figsize=(7.04,1.88),gridspec_kw={'wspace':.25})
for ax,n in zip(aa,[1,2]):
    delta=diff(n)
    ax.set_title(f'({chr(96+n)})  NFE = {n}     /     {(delta<0).sum()} of 12 lower',loc='left')
    ax.bar(steps,delta,width=4.1,color=[teal if v<0 else red for v in delta])
    ax.axhline(0,color=navy,lw=.85)
    ax.set_xticks(steps,steps,fontsize=7.5)
    ax.set_xlabel('Post-training updates (thousands)')
    ax.set_ylabel(r'$\Delta$FID' if n==1 else '')
    print('delta',n,delta)
save(fig,'weight')
grid=[18,24,30,36,42,48]
with (root/'tables/windows.tex').open('w') as f:
    for i,j in zip(grid,grid[1:]):
        pairs=[]
        for ms in ['B','L','XL']:
            g=run(ms)
            assert g[i][2]==g[j][2]
            pairs.extend((g[j]-g[i])[:2])
        print(i,j,pairs)
        f.write('%d--%dk & '%(i,j)+' & '.join('$%+.4f$'%v for v in pairs)+r' \\'+chr(10))
for beta in (0,.1):
    rb=run('B','MF',0,beta)
    for k in steps[:4]:
        for n in (1,2):
            assert rb[k][n-1]<b2[k,n,beta]
# Signed changes in Inception moment contributions.
v=read('fid_moments')
fig,ax=plt.subplots(figsize=(7.04,1.62))
for j,color,name in [(1,red,'One call'),(2,teal,'Two calls')]:
    r,=[k for k in v if k['seed']=='pooled' and int(k['nfe'])==j and k['arm']=='B-A']
    values=np.array([float(r[c]) for c in ['mean','scale','shape','fid']])
    assert abs(values[:3].sum()-values[3])<1e-8
    xx=np.array([0,1,2,3.25])+(.155 if j==2 else -.155)
    ax.bar(xx,values,width=.29,color=color,label=name)
    for u,y in zip(xx,values):
        ax.text(u,y+np.sign(y)*.037,f'{y:+.3f}',va='bottom' if y>0 else 'top',ha='center',fontsize=8.15,color=color)
ax.axhline(0,c=navy,lw=.8)
ax.axvline(2.63,c=gray,lw=.65,ls='--')
ax.set(ylim=(-.74,1.19),xticks=[0,1,2,3.25],xticklabels=['Feature mean','Total scale','Covariance shape','Total FID'],ylabel='Change in FID')
ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=8.7)
save(fig,'moments')


# Quadrature in the analytic Gaussian example. All times run from 1 to 0.
def coeffs(sigma,n=160):
    u,w=np.polynomial.legendre.leggauss(n)
    u=(u+1)/2
    x=np.asarray(sigma)[...,None]
    k=u+(1-u)*x/np.hypot(u,(1-u)*x)
    return k@(w*.5), k**2@(w*.5)
def threshold(which):
    lo,hi=.49,.56
    for _ in range(42):
        m=(hi+lo)/2
        if coeffs(m,48)[which]<1: lo=m
        else: hi=m
    assert abs(coeffs(m,160)[which]-1)<1e-12
    return m
r1,r2=[threshold(j) for j in [0,1]]
print('small step, full teacher', r1,r2)
fig,(a,b)=plt.subplots(1,2,figsize=(7.04,2.00),gridspec_kw={'wspace':.31})
for ax,xx in zip((a,b),[np.linspace(.15,.92,240),np.linspace(.516,.538,210)]):
    m1,m2=coeffs(xx)
    ax.axhline(0,c=navy,linewidth=.8)
    ax.plot(xx,m1-1,color=teal,label=r'$m_1-1$')
    ax.plot(xx,m2-1,color=red,linestyle='--',label=r'$m_2-1$')
    ax.set_xlabel(r'Data standard deviation $\sigma$')
xx=np.linspace(.15,.92,240)
a.plot(xx,-.5+xx/np.sqrt(1+xx**2),color=blue,linestyle=':',label='Midpoint')
a.set_title('(a)  Bias thresholds',loc='left')
a.set(xlim=(.15,.92),xticks=[.2,.4,.6,.8],ylabel='Difference from one')
a.legend(frameon=False,fontsize=8.2,loc='upper left',ncol=1)
b.set_title('(b)  Uniform split, near the crossing',loc='left')
b.axvspan(r2,r1,facecolor='#DEE7EF',zorder=-4)
for v,c,y in [(r2,red,-.0063),(r1,teal,.0075)]:
    b.plot([v,v],[0,y*.72],color=c,lw=.8)
    b.plot(v,0,'o',color=c,ms=5)
    b.text(v,y,f'{v:.5f}',ha='center',va='center',color=c,weight='bold',size=8.5)
b.set(xlim=(.516,.538),xticks=[.52,.53],yticks=[-.005,0,.005,.01])
save(fig,'threshold')
