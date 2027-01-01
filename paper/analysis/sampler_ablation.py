"""Reproduce both panels and the paired sampler tables using archived metrics."""
import csv, json, sys
from collections import defaultdict
from decimal import Decimal as D, ROUND_DOWN
from pathlib import Path
from statistics import mean
HERE = Path(__file__).resolve().parent
PAPER = HERE.name=='analysis'
ROOT = HERE.parent if PAPER else HERE
DATA = ROOT/'data' if PAPER else ROOT
def records(name):
    with (DATA/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def trunc(x,n=2):
    return str(x.quantize(D(1).scaleb(-n),rounding=ROUND_DOWN))
def midpoint():
    times,hs,models=(6,12,18,24),(.12,.20,.25,.35,.50,.68),('B/2','L/2','XL/2')
    x,a,b={},{},{}
    for r in records('midpoint_screen'):
        key=r['model'],int(r['step'])/1000,float(r['h'])
        assert key not in x and (r['seed'],r['samples'])==('19','8192')
        x[key]=D(r['fid'])
    assert len(x)==72
    for m in models:
        def delta(k,h): return x[m,k,h]-x[m,6,h]
        a[m]=[float(delta(24,h)) for h in hs]
        b[m]=[float(delta(k,.12)-delta(k,.50)) for k in times]
        assert a[m][0]>0>a[m][4] and b[m][0]==0
        assert abs(a[m][0]-a[m][4]-b[m][-1])<1e-10
        print(m,'24k vs 6k',a[m],'gap change',b[m])
    assert [round(b[m][-1],3) for m in models]==[.065,.597,1.529]
    return times,hs,models,a,b

def plot(data):
    from b2_curves import plt,frame,save,TEAL,BLUE
    times,hs,models,a,b=data
    fig,(left,right)=plt.subplots(1,2,figsize=(6.68,2.47))
    fig.subplots_adjust(left=.079,right=.991,bottom=.19,top=.791,wspace=.285)
    colors=(TEAL,BLUE,'#B84D24')
    for j,m in enumerate(models):
        opts=dict(marker=('o','s','D')[j],lw=1.47,ms=4.55,mec='white',mew=.56,
                  color=colors[j],zorder=5-j,ls=('-','--','-')[j])
        left.plot(hs,a[m],label=m,**opts)
        right.plot(times,b[m],**opts)
        right.annotate(f'+{b[m][-1]:.3f}',(24,b[m][-1]),xytext=(5,0),
                       textcoords='offset points',va='center',ha='left',color=colors[j],fontsize=8.2)
    for i,shift,align in [(0,(4,-5),'left'),(4,(0,6),'center')]:
        left.annotate('%+.3f'%a['XL/2'][i],(hs[i],a['XL/2'][i]),xytext=shift,
                      textcoords='offset points',color=colors[2],fontsize=8.2,ha=align,va='bottom')
    for ax in (left,right): frame(ax,zero=True)
    left.set(xlim=(.10,.702),ylim=(-.94,.88),yticks=[-.8,-.4,0,.4,.8],xlabel=r'Midpoint $h$ in $1\rightarrow h\rightarrow 0$',
             ylabel='Change in two-call FID')
    left.set_xticks(hs,[f'{h:.2f}'.lstrip('0') for h in hs])
    right.set(xlim=(5.2,29.65),ylim=(-.085,1.68),yticks=[0,.4,.8,1.2,1.6],
              xlabel='Post-training updates',ylabel='Change in FID gap')
    right.set_xticks(times,[f'{t}k' for t in times])
    left.set_title(r'\textbf{(a) 24k versus 6k at fixed} $h$',pad=5)
    right.set_title(r'\textbf{(b) Gap between} $h=0.12$ \textbf{and} $0.50$',pad=5)
    fig.legend(*left.get_legend_handles_labels(),frameon=False,loc='upper center',
               bbox_to_anchor=(.51,1.022),ncol=3,columnspacing=2.0,handletextpad=.55,handlelength=2.2)
    save(fig,'midpoint.pdf')

def schedules():
    group=defaultdict(dict)
    grids={}
    rows=records('b2_schedules')
    for r in rows:
        key=int(r['nfe']),r['method']
        seed=int(r['seed'])
        g=json.loads(r['grid'])
        assert len(g)==key[0]+1 and g[0]==1 and g[-1]==0 and all(s>t for s,t in zip(g,g[1:]))
        assert grids.setdefault(key,g)==g
        assert r['samples']=='50000' and seed not in group[key]
        group[key][seed]=D(r['mf']),D(r['beta01'])
    assert len(rows)==57 and len(group)==19 and all(set(seeds)=={0,1,2} for seeds in group.values())
    ref=records('b2_nfe2_screen' if PAPER else 'midpoints')
    ref={(float(r['h']),int(r['seed'])):(D(r['mf']),D(r['beta01'])) for r in ref
         if r['split']=='screen' and int(r['seed'])<3}
    assert len(ref)==27
    scores={}
    for key,seeds in group.items():
        if key[0]==2:
            for seed,data in seeds.items():
                assert ref.pop((grids[key][1],seed))==data
        scores[key]=tuple(mean(v) for v in zip(*seeds.values()))
    assert not ref and all(a<b for a,b in scores.values())
    labels={'uniform':'Uniform','geometric':'Fixed geometric','cotj':'Endpoint CoTj','cotj_geo':'Endpoint + prior',
            'marginal':'Marginal CoTj','marginal_geo':'Marginal + prior','rollout':'Paired rollout',
            'linear':'Linear tail','quadratic':'Quadratic tail','adaptive':'Adaptive tail',
            'probe_0.41':'Local probe A','probe_0.44':'Local probe B'}
    best={(k,i):min((key for key in scores if key[0]==k),key=lambda key:scores[key][i])[1]
          for k in (2,4) for i in (0,1)}
    assert list(best.values())==['geometric','probe_0.41','rollout','rollout']
    out=[]
    for method,title in labels.items():
        if method in ('linear','probe_0.41'): out.append(r'\midrule')
        fields=[title]
        for k in (2,4):
            key=k,method
            if key not in scores:
                fields+=['--']*4
                continue
            vals=scores[key]
            fields.append(', '.join(f'{t:.3f}'.lstrip('0') for t in grids[key][1:-1]))
            for i,x in enumerate(vals):
                val=trunc(x)
                fields.append(r'\textbf{'+val+'}' if best[k,i]==method else val)
            fields.append('$%+.4f$'%(vals[1]-vals[0]))
            print(key,vals,'vs uniform',tuple(round(v-u,5) for v,u in zip(vals,scores[k,'uniform'])))
        out.append(' & '.join(fields)+r' \\')
    return '\n'.join(out)+'\n'

def cifar():
    s=json.loads((DATA/'sampling.json').read_text(),parse_float=D)
    assert s['seeds']==[2237,2621] and s['samples']==50000 and len(s['rows'])==6
    assert s['screen']==[1319,4096] and s['rerank']==[1601,16384]
    vals={}
    for row in s['rows']:
        k=row['arm'],row['method']
        assert set(row['fid'])=={'2237','2621'} and k not in vals
        assert row['epoch']==(9 if k[0]=='x_t' else 8)
        p=row['sampler']
        assert len(p['times'])==7 and p['gamma']==0 and p['span_scale']==1 and p['history']==0
        vals[k]=mean(row['fid'].values())
        assert abs(vals[k]-row['mean'])<D('1e-12')
    out=[]
    for arm,tag,epoch in [('x_t','XT','9'),('velocity','VT','8')]:
        u,p,g=[vals[arm,n] for n in ('uniform','previous','compact')]
        assert (g<p)==(tag=='XT') and max(p,g)<u
        fields=[tag,epoch,trunc(u,4),trunc(p,4),trunc(g,4),'$%+.4f$'%(g-u),'$%+.4f$'%(g-p)]
        out.append(' & '.join(fields)+r' \\')
    return '\n'.join(out)+'\n'

def recalibration():
    if PAPER:
        table=[(r['base'],int(r['step']),r['h'],r['fixed_h036_fid2'],r['fid2']) for r in records('imagenet')+records('imagenet_late')
               if r['model']=='B' and D(r['beta'])==D('.1') and int(r['step'])>=114000]
    else:
        table=[(r['loss'],int(r['step']),r['h'],r['fixed'],r['selected']) for r in records('late_grids')]
    assert len(table)==32
    for t in ('MF','iMF'):
        rows=sorted((k,D(h),D(a),D(b)) for m,k,h,a,b in table if m==t)
        assert len(rows)==16 and len(set(k for k,*_ in rows))==16
        assert all((h==D('.36'))==(a==b) for k,h,a,b in rows)
        changes=[b-a for k,h,a,b in rows]
        counts=sum(x<0 for x in changes),sum(x==0 for x in changes),sum(x>0 for x in changes)
        assert counts==((5,8,3) if t=='MF' else (0,13,3))
        assert f'{mean(changes):+.5f}'==('-0.00177' if t=='MF' else '+0.00275')
        print(t,'fixed',mean(r[2] for r in rows),'selected',mean(r[3] for r in rows),'counts',counts)

if __name__=='__main__':
    data=midpoint()
    for filename,content in [('b2_schedules.tex',schedules()),('cifar_schedules.tex',cifar())]:
        print(content)
        if PAPER:
            path=ROOT/'tables'/filename
            if '--check' in sys.argv:
                assert content==path.read_text()
            else:
                path.write_text(content)
    recalibration()
    if PAPER and '--check' not in sys.argv: plot(data)
    print('All sampler checks passed.')
