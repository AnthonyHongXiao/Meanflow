"""Check local result cells, analytical identities, and signs from saved summaries.
Does not read model weights, perform training, or recompute Inception activations.
"""
import math, csv, json, re
from pathlib import Path
from statistics import NormalDist, mean
import numpy as np
from pairs import cifar_matched, trunc, mf_l2

root=Path(__file__).resolve().parents[1]
def records(name):
    with (root/'data'/f'{name}.csv').open() as f: return list(csv.DictReader(f))
def tex(name):
    return (root/'tables'/f'{name}.tex').read_text()
def numbers(t):
    return [float(x) for x in re.findall(r'(?<![\d.])[-+]?\d+\.\d{5}(?!\d)',t)]
def check(x,y,prec=5.001e-6):
    assert len(x)==len(y), (len(x),len(y))
    for a,b in zip(x,y): assert abs(float(a)-float(b))<=prec,(a,b)

starts={r['id']:r for r in records('starts')}
image=records('imagenet')+records('imagenet_late')
def pair(size,kind,p,step,b=.1):
    r,=[r for r in image if r['model']==size and r['base']==kind and
        float(r['lr'])==3e-6 and float(r['beta'])==b and float(r['p'])==p and int(r['step'])==step]
    return float(r['fid1']),float(r['fixed_h036_fid2'] or r['fid2'])
def start(size):
    return float(starts[size]['fid1']),float(starts[size]['fid2'])
# The ImageNet reference table selects one EMA per reported recipe using its original two-call protocol.
def selected(size,kind,p):
    if (size,kind)==('L','MF'):
        assert p==.5 and np.allclose(list(map(float,mf_l2(0)[:2])),start('L'),atol=1e-12,rtol=0)
        scores=[(t,*map(float,mf_l2(t)[:3])) for t in range(3000,18001,3000)]
        assert min(scores,key=lambda v:v[1])[0]==3000
        assert [trunc(v) for v in scores[-1][1:3]]==['4.77','4.79']
    else:
        scores=[]
        for r in image:
            if (r['model'],r['base'],float(r['p']),float(r['beta']),float(r['lr']))!=(size,kind,p,.1,3e-6):
                continue
            if not r['fid1'] or not r['fid2']: continue
            f2,h=(r['fixed_h036_fid2'],.36) if size=='B' else (r['fid2'],float(r['h']))
            scores.append((int(r['step']),float(r['fid1']),float(f2),h))
    assert len({r[0] for r in scores})==len(scores)
    return min(scores,key=lambda r:(r[2],r[0]))

vals=[]
for key in ('imagenet','imagenet-display'):
    local=[line.split(' & ') for line in tex(key).splitlines() if ' + ours &' in line]
    assert len(local)==7
    assert not re.search(r'\d+\+\d+\.\d+',tex(key))
    choices=set()
    for row in local:
        method,model,source,epochs,updates,p,h,first,second=row
        kind={r'\mf{}':'MF',r'\imf{}':'iMF'}[method]
        size='Snap' if source.startswith('Snap') else model.split('/')[0]
        p=int(p[:-2])/100
        assert (size,kind,p) not in choices
        choices.add((size,kind,p))
        step,a,b,midpoint=selected(size,kind,p)
        assert updates==f'{step:,}' and abs(float(h)-midpoint)<.000501
        initial={'L':140,'B':240,'XL':200,'Snap':240}[size]
        assert epochs=='$%d+%d$'%(initial,round(step/5004))
        if key=='imagenet-display':
            reference = start(size) if (size,kind)!=('L','MF') else tuple(map(float,mf_l2(0)[:2]))
            expected = ['('+trunc(q)+')' if q<baseline else r'$\circ$' for q,baseline in zip((a,b),reference)]
            assert [first,second.split()[0]]==expected, (size,kind,p,expected)
            if (size,kind,p)==('XL','MF',0):
                assert step==6000 and expected==['(3.30)','(3.28)']
                assert sorted(int(x['step']) for x in image if x['arm']=='xl_xt_w1_p0' and
                              x['base']=='MF' and float(x['lr'])==3e-6 and float(x['beta'])==.1)==[6000,12000]
        else:
            if size not in [r[0] for r in vals]: vals.append((size,*start(size)))
            vals.append((size,a,b))
    assert choices=={('B','MF',0),('L','MF',.5),('L','iMF',.5),
                     ('XL','MF',0),('XL','iMF',.5),('Snap','MF',0),('Snap','MF',.5)}
assert tex('imagenet-display').count(r'$\circ$')==4
print('Table 7 verified against the same Table 1 checkpoints. 10 improved FIDs and 4 measured non-improvements.')
vals=[v for _,a,b in vals for v in (a,b)]
check(vals,numbers(tex('imagenet')))
for k,(kind,p) in enumerate([('MF',0),('iMF',.5)]):
    for j,step in enumerate([6000,12000,18000,24000]):
        a=pair('B',kind,p,step,0)
        b=pair('B',kind,p,step)
        check([b[0]-a[0],b[1]-a[1]],numbers(tex('betadelta'))[4*j+2*k:4*j+2*k+2])
        x=6*(k*4+j)
        check([a[0],b[0],b[0]-a[0],a[1],b[1],b[1]-a[1]],numbers(tex('b2_beta'))[x:x+6])
longs=records('cifar_long')
cif=[r for r in records('cifar') if r['base']!='iMF']
def cpair(base,b,epoch):
    r,=[r for r in cif if r['base']==base and r['space']=='XT' and r['batch']=='64' and
        int(r['epoch'])==epoch and float(r['lr'])==3e-6 and float(r['beta'])==b and
        float(r['p'])==(.5 if base=='iMF' else 0)]
    return float(r['fid1']),float(r['fid2'])
matched=cifar_matched()
vs=[float(cif[0]['fid1']),float(cif[0]['fid2'])]
raw=[matched['0.1',n] for n in (1,2,4,6)]
vs.extend(map(float,raw))
assert ' & '.join('('+trunc(x)+')' for x in raw) in tex('cifar-display')
for values in ['3.47 (3.60) & 2.46 (2.58)', '1.72 (1.70) & 1.54 (1.52)', '3.39 (3.38) & (3.75)']:
    assert tex('imagenet-display').count(values)==1
assert '2.92 & --- & --- & ---' in tex('cifar-display')
vs.extend(cpair('MF',.1,17))
for kind,k in [('xt',0),('xt',8),('vt',8)]:
    r,=[r for r in records(kind) if int(r['epoch'])==k]
    vs.extend(float(r[f'fid_nfe{n}'])for n in [1,2,4,6])
data=json.loads((root/'data/four_seeds.json').read_text())
assert len(data['seed_rank'])==14
for key in ('XT','VT'):
    for n in [1,2,4,6]:
        f=[float(r['fid']) for r in longs if r['space']==key and int(r['nfe'])==n and
           r['route']=='geometric' and r['eval_seed'] in {'2237','2621'}]
        assert len(f)==2
        vs.append(mean(f))
for key in ('x_t','velocity'):
    rows=sorted([r for r in data['rows'] if r['arm']==key],key=lambda z:z['nfe'])
    winners=[]
    for r in rows:
        f=r['fid']
        winners.append(int(min(f,key=f.get)))
        vs.append(min(f.values()))
    assert winners==([59,67,59,67] if key=='x_t' else [59,67,67,67])
check(vs,numbers(tex('cifar')))
runs={r['run']for r in cif if r['batch']=='64'}
assert len(runs)==22
for row in tex('cifar_grid').splitlines():
    if '&' not in row: continue
    kind='MF'
    aux,lr,p,b=row.split(' & ')[:4]
    sub=[r for r in cif if r['batch']=='64' and r['base']==kind and r['space']==aux and
         abs(float(r['lr'])*1e6-float(lr))<1e-8 and abs(float(r['beta'])-float(b))<1e-9
         and float(r['p'])*100==float(p) and int(r['epoch'])<=10]
    assert len(sub)==10
    last,=[r for r in sub if r['epoch']=='10']
    check([last['fid1'],last['fid2'],*(min(float(r[k]) for r in sub)for k in ['fid1','fid2'])],numbers(row))
print(f'Verified all {len(vals)+len(vs)} locally measured cells in the appendix benchmark tables, plus the B/2 controls and 22 CIFAR ablations.')
for e in [15,20]:
    for q in ['fid1','fid2']:
        wins=[min(float(r[q]) for r in cif if r['base']=='MF' and r['space']=='XT' and r['batch']==str(b)
            and r['lr']=='3e-06' and float(r['p'])==0 and float(r['beta'])==.1 and int(r['epoch'])<=e)for b in (64,256,1024)]
        assert wins[0]==min(wins)
        print(e,q,wins)
def first(sigma):
    a=1+sigma*sigma
    return .5+sigma*((sigma-1)/a+(math.asinh(sigma)+math.asinh(1/sigma))/a**1.5)
s,w=np.polynomial.legendre.leggauss(128)
s,w=(s+1)/2,w/2
for sig in [.1,.25,.525,.55,.7,1.,2.]:
    k=s+sig*(1-s)/np.hypot(s,(1-s)*sig)
    assert abs(k@w-first(sig))<1e-12
    if sig==.525: assert k@w<1<(k**2)@w
    if sig==.55: assert .5+sig/math.sqrt(1+sig**2)<1<k@w
# Shared-parameter Gaussian example in Appendix C, with a detached composition.
def travel(w,t):
    return (3-3*w)*t+(4*w-2)*t*t
ws=np.linspace(0,.49,50)
direct=travel(ws,1.)
composed=2*travel(ws,.5)
assert np.allclose(direct,1+ws) and np.allclose(composed,2-ws)
assert np.all(np.diff(direct**2)>0) and np.all(np.diff(composed**2)<0)
assert np.all(np.diff((direct-composed)**2)<0)
residual=travel(0,1)-travel(0,s)-travel(0,1-s)
assert np.allclose(residual,-4*s*(1-s)) and np.isclose(residual@w,-2/3)
def velocity(w,t):
    return -travel(w,t)/t
u0=velocity(0,1)
dtheta=velocity(1,1)-u0
expect_target=-(velocity(0,1)-velocity(0,.5))/.5  # E g=0, u is affine in time
assert u0==-1 and expect_target==-2 and (u0-expect_target)*dtheta==-1
cdf=lambda x:NormalDist(-.4,1).cdf(math.log(x/(1-x)))
print('Boundary mass, draws:',cdf(.05)*(1-cdf(.95)),23250*256*cdf(.05)*(1-cdf(.95)))
print('Gaussian sign test, counterexample and derivatives verified.')

from cifar_ablation import run as cifar_short
cifar_short(True)

def spec(r):
    return tuple(r[k] for k in ['base','space','lr','p','h','sigma','eval_seed'])
short=[r for r in cif if r['epoch']=='10' and r['batch']=='64']
base={spec(r):r for r in short if float(r['beta'])==0}
changes=np.array([[float(r[k])-float(base[spec(r)][k]) for k in ('fid1','fid2')]
                  for r in short if spec(r) in base and float(r['beta'])==.1])
assert changes.shape==(6,2) and (changes<0).sum(axis=0).tolist()==[0,3]
check([min(changes[:,0]),max(changes[:,0])],[.00012,.00082])
print('Matched CIFAR epoch-10 beta wins at NFE 1/2:', (changes<0).sum(axis=0))

# Compare both losses on the same seed and midpoint. Held-out rows never enter selection.
rows=records('b2_nfe2_screen')
assert len(rows)==31 and all(r['p']=='0.75' and r['step']=='72000' and r['samples']=='50000' for r in rows)
assert len({r['train_seed'] for r in rows})==1
assert all(abs(float(r['beta01'])-float(r['mf'])-float(r['delta']))<1e-12 for r in rows)
screen={(float(r['h']),int(r['seed'])):float(r['delta']) for r in rows if r['split']=='screen'}
hold={(float(r['h']),int(r['seed'])):float(r['delta']) for r in rows if r['split']=='holdout'}
heads={h for h,s in screen}
assert len(heads)==9 and set(screen)=={(h,s) for h in heads for s in range(3)}|{(.42,3),(.42,4)}
assert {k for k,v in screen.items() if v<0}=={(.42,1),(.44,1)}
assert min(screen,key=screen.get)==(.44,1) and set(hold)=={(.44,41001),(.44,41002)}
check([min(screen.values()),hold[.44,41001],hold[.44,41002]],[-.00441,.02314,.02981])
print('B/2 verified 29 paired scores and two held-out evaluations at the frozen midpoint.')

# Check the common-seed analysis before adding the two extra evaluations at h=.42.
grouped={h:[r for r in rows if float(r["h"])==h and int(r["seed"])<3] for h in heads}
avgs={k:{h:mean(float(r[k]) for r in g) for h,g in grouped.items()} for k in ("mf","beta01")}
assert all(avgs['mf'][h]<avgs['beta01'][h] for h in heads)
assert min(avgs["mf"],key=avgs["mf"].get)==.36 and min(avgs["beta01"],key=avgs["beta01"].get)==.41
for model,kind,p,t,u,h,delta in [
    ('L','iMF',.5,30000,120000,.297585,[-.26476,-.16701]),
    ('L','iMF',.5,51000,120000,.297585,[-.19042,-.09877]),
    ('L','iMF',.5,51000,87000,.297585,[-.12752,-.05308]),
    ('Snap','MF',.5,24000,42000,.593122,[.21170,-.02922]),
    ('Snap','MF',0,30000,36000,.423232,[-.20789,-.09950])]:
    assert [float(r['h']) for r in image if r['model']==model and r['base']==kind and
            float(r['p'])==p and int(r['step']) in (t,u)]==[h,h]
    check(np.subtract(pair(model,kind,p,u),pair(model,kind,p,t)),delta)
for n,expected in [(1,(.35180,.60354)),(2,(-.22032,-.25704))]:
    row,=[r for r in records("fid_moments") if r["arm"]=="B-A" and r["seed"]=="pooled" and int(r["nfe"])==n]
    check([float(row["mean"]),float(row["shape"])+float(row["scale"])],expected)
for model,expected in [('L',(8.05,8.35,6.91,7.02)),('XL',(8.40,8.21,11.72,11.27))]:
    medians={r['term']:r for r in records('je_summary') if r['model']==model and r['samples']=='1024' and r['probes']=='8'}
    check([float(medians[t][key]) for key in ['je_one_median','je_two_median'] for t in ('AA','BB')],expected,.005)
print('Common seeds, fixed-midpoint windows, feature moments and JE medians verified.')
# Match every common-window comparison to its fixed evaluation grid.
for j,t in enumerate(range(18000,48000,6000)):
    line=tex('windows').splitlines()[j]
    delta=[]
    for model,h in [('B',.36),('L',.297585),('XL',.68)]:
        steps=[r for r in image if r['model']==model and r['base']=='iMF' and float(r['beta'])==.1
               and float(r['p'])==.5 and int(r['step']) in (t,t+6000)]
        assert len(steps)==2 and all((.36 if r['fixed_h036_fid2'] else float(r['h']))==h for r in steps)
        delta.extend(np.subtract(pair(model,'iMF',.5,t+6000),pair(model,'iMF',.5,t)))
    check(delta,[float(v) for v in re.findall(r'[+-]\d+\.\d{4}',line)],.00005001)
print('All 30 within-run FID changes verified.')

# Reconcile the late checkpoints with both the trajectory and the table.
l2=records('l2_120k')
assert len(l2)==42 and [int(r['step']) for r in l2]==sorted({50040,*range(0,120001,3000)})
for row in l2:
    step=int(row['step'])
    assert row['samples_per_nfe']=='50176'
    if step:
        x,=[r for r in image if r['arm']=='l_imf_xt_w1_p50' and int(r['step'])==step]
    else:
        x=starts['L']
    assert all(x[k]==row[k] for k in ('fid1','fid2','h'))
assert all(min(l2,key=lambda r:float(r[k]))['step']=='120000' for k in ('fid1','fid2'))
assert max(l2,key=lambda r:float(r['fid1']))['step']=='30000'
assert next(r['step'] for r in l2 if float(r['fid1'])<float(starts['L']['fid1']))=='108000'
for r in records('snap_48k'):
    p,t=float(r['p_equal']),int(r['step'])
    x=starts['Snap']
    if t:
        x,=[s for s in image if s['arm']==f'snap_xt_p{int(p*100)}' and int(s['step'])==t]
    assert x['samples']==r['images_per_nfe']=='50000'
    assert x['h']==r['midpoint'] and all(x[key]==r[key] for key in ('fid1','fid2'))
posttrain=root/'data/posttrain'
for p,h in [(0,.593122),(50,.5)]:
    snap=json.loads((posttrain/f'Snap-XL-p{p}/fid-0048000.json').read_text())
    assert snap['step']==48000 and snap['arm']==f'snap_xt_p{p}'
    one,two=snap['rows']
    assert [one['nfe'],two['nfe']]==[1,2] and one['selected']['grid']==[1,0]
    assert all(r['samples']==8192 and r['seed_start']==950000 for r in two['screen'])
    assert min(two['screen'],key=lambda r:r['fid'])['grid']==two['selected']['grid']==[1,h,0]
    for r in (one,two):
        assert r['selected']['samples']==50000 and r['selected']['seed_start']==0
    assert tuple(r['selected']['fid'] for r in (one,two))==pair('Snap','MF',p/100,48000)
replay=json.loads((posttrain/'Snap-XL-p50/fid-0048000-h0593122.json').read_text())
assert replay['arm']==snap['arm'] and replay['source']==snap['sha'] and replay['step']==48000
assert replay['adaptive_48']==two['selected']
assert replay['prior_42']['fid']==pair('Snap','MF',.5,42000)[1]
for r in (replay['prior_42'],replay['selected']):
    assert (r['samples'],r['seed_start'],r['grid'])==(50000,0,[1,.593122,0])
a,b,c=(replay[k]['fid'] for k in ('prior_42','selected','adaptive_48'))
check([c-a,b-a,c-b],[.04927,-.00695,.05622])
check([b-a,c-b],[replay['step_delta_fixed_h'],replay['grid_delta_at_48']],1e-12)
assert [trunc(x) for x in (a,b,c)]==['2.31','2.30','2.35']
short_sb=[np.subtract(pair('B','iMF',.5,t),pair('B','iMF',.5,t,0)) for t in range(6000,24001,6000)]
check(short_sb[-1],[-.02872,.00344])
assert all(row[1]<0 for row in short_sb[:3])
check([.9999**5004,.9999**1251],[.61,.88],.005)
print('Verified 42 L/2 points, Snap 48k grid selection and replay, and the native iMF EMA comparison.')

# Every main-table entry must be a release or its own positive-beta continuation.
before_after=records("paired")
assert len(before_after)==22
im=[r for r in before_after if r["dataset"]=="ImageNet-256"]
ci=[r for r in before_after if r["dataset"]=="CIFAR-10"]
assert len(im)==16 and len(ci)==6
picked=im[1::2]
assert len(set((r['method'],r['backbone'],r['p_percent']) for r in picked))==len(picked)
assert [(r['p_percent'],r['added_updates']) for r in picked if 'B/2' in r['backbone']]==[('0','200160')]
for r in picked:
    if r['method']=='IMM':
        assert (r['added_updates'],r['shown2'])==('312','7.28')
        continue
    size='Snap' if r['backbone'].startswith('DiT') else r['backbone'][4:].split('/')[0]
    kind='MF' if r['method']=='MeanFlow' else 'iMF'
    t,a,b,h=selected(size,kind,int(r['p_percent'])/100)
    assert (t,a,b,h)==(int(r['added_updates']),float(r['fid1']),float(r['fid2']),float(r['h']))
abl=records("ablations")
assert len(abl)==16
for t in ('24000','72000'):
    pairrows=[a for a in abl if a['model']=='B' and a['step']==t and a['base']=='MF']
    assert [a['p_percent'] for a in pairrows]==['0','75']
    for r in pairrows:
        ref=[a for a in records('b2_72k') if a['step']==t and float(a['p'])*100==int(r['p_percent']) and float(a['beta'])==.1]
        assert len(ref)==4
        assert all(r['fid'+a['nfe']]==a['fid'] and r['eval_seed']==a['eval_seed'] and r['samples']==a['samples'] for a in ref)
for r in abl:
    if r['model']=='Snap':
        z,=[z for z in records('snap_48k') if z['step']==r['step'] and float(z['p_equal'])*100==int(r['p_percent'])]
        assert (z['fid1'],z['fid2'],z['midpoint'])==(r['fid1'],r['fid2'],r['h'])
print('Verified per-configuration NFE-2 selection and all 16 ablation entries.')
assert [(r['method'],r['added_updates']) for r in before_after
        if r['backbone']=='SiT-L/2' and r['side']=='post']==[('MeanFlow','3000'),('iMF_sb','120000')]
for x,y in zip(before_after[::2],before_after[1::2]):
    assert (x["side"],y["side"])==("start","post")
    for field in ("dataset","method","backbone","p_percent","aux","post_beta","added_updates","eval_seed","samples"):
        assert x[field]==y[field]
    assert float(x["post_beta"])>0 and int(x["added_updates"])>0
    for z in (x,y):
        assert (root/'data'/z['file']).is_file()
        for n in ('1','2','4','6'):
            fid=z["fid"+n]
            assert z["shown"+n]==(trunc(fid) if fid else "")
    if x['dataset']=='ImageNet-256':
        assert x['file'] in ('starts.csv','l2_mf.csv') or x['run'] in ('release','release_fid')
        if x['file']=='l2_mf.csv':
            for r,t in ((x,0),(y,3000)):
                assert tuple(r[k] for k in ['fid1','fid2','h','samples','file','run'])==mf_l2(t)
        if x['file']=='starts.csv':
            assert (x['fid1'],x['fid2'])==(starts[x['run']]['fid1'],starts[x['run']]['fid2'])
        if x['method']=='MeanFlow' and x['backbone']=='SiT-B/2':
            assert x['h']=='0.4' and y['h']=='0.36'
    else:
        assert x['run'] in ('official','epoch 0') and y['added_updates']=='6248'
for name, subset in [('paired-imagenet',im),('paired-cifar',ci)]:
    lines=[r for r in tex(name).splitlines() if r.count(' & ')==13 and 'nfehead' not in r]
    assert len(lines)==len(subset)//2
    for j,line in enumerate(lines):
        cells=line[:-2].strip().split(' & ')[5:]
        a,b=subset[2*j:2*j+2]
        from pairs import percent
        assert cells[-1]==percent(a['fid2'],b['fid2'])+(r'\rlap{\textsuperscript{*}}' if name=='paired-imagenet' and a['h'] and float(a['h'])!=float(b['h']) else '')
        for k,n in enumerate([1,2,4,6]):
            x,y=a['shown'+str(n)],b['shown'+str(n)]
            assert cells[k]==(x or r'\missfid{}')
            want=(r'\textbf{'+y+'}') if x and y and float(y)<float(x) else y
            assert cells[4+k]==(want or r'\missfid{}')
assert sum(bool(r['fid4']) for r in im[::2])==5
assert sum(bool(r['fid6']) for r in im[1::2])==1
deltas=[float(matched["0.1",n])-float(matched["0",n]) for n in (1,2,4,6)]
assert max(map(abs,deltas)) < .0002 and min(deltas)==deltas[0] and round(deltas[0],6)==-.000066
print('Verified 8 ImageNet and 3 CIFAR release/post-training pairs. No beta-zero or published entries in either main table.')
