"""Check local result cells, analytical identities, and signs from saved summaries.
Does not read model weights, perform training, or recompute Inception activations.
"""
import math, csv, json, re
from pathlib import Path
from statistics import NormalDist, mean
import numpy as np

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
image=records('imagenet')
def pair(size,kind,p,step,b=.1):
    r,=[r for r in image if r['model']==size and r['base']==kind and
        float(r['lr'])==3e-6 and float(r['beta'])==b and float(r['p'])==p and int(r['step'])==step]
    return float(r['fid1']),float(r['fixed_h036_fid2'] or r['fid2'])
def start(size):
    return float(starts[size]['fid1']),float(starts[size]['fid2'])
vals=(*start('B'),*pair('B','MF',0,200160),*pair('B','iMF',.5,200160),
      *start('L'),*pair('L','iMF',.5,51000),*start('XL'),*pair('XL','MF',0,6000),
      *pair('XL','iMF',.5,39000),*start('Snap'),*pair('Snap','MF',0,6000),*pair('Snap','MF',.5,12000))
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
vs=[float(cif[0]['fid1']),float(cif[0]['fid2']),*cpair('MF',0,8),*cpair('MF',.1,8),*cpair('MF',.1,17)]
for kind,k in [('xt',0),('xt',8),('vt',8)]:
    r,=[r for r in records(kind) if int(r['epoch'])==k]
    vs.extend(float(r[f'fid_nfe{n}'])for n in [1,2,4,6])
data=json.loads((root/'data/four_seeds.json').read_text())
assert len(data['seed_rank'])==14
for key in ('x_t','velocity'):
    rows=sorted([r for r in data['rows'] if r['arm']==key],key=lambda z:z['nfe'])
    winners=[]
    for r in rows:
        f=r['fid']
        winners.append(int(min(f,key=f.get)))
        vs.append(min(f.values()))
    assert winners==([59,67,59,67] if key=='x_t' else [59,67,67,67])
for key in ('XT','VT'):
    for n in [1,2,4,6]:
        f=[float(r['fid']) for r in longs if r['space']==key and int(r['nfe'])==n and
           r['route']=='geometric' and r['eval_seed'] in {'2237','2621'}]
        assert len(f)==2
        vs.append(mean(f))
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
# Verify the signs and the actual two translations, including the derivative at w=0.
def vec(z): return np.array([-5*z,2-4*z]),2*np.array([1+3*z,-1+4*z])
def travel(z,t):
    a,b=vec(z)
    return t*a+t*t*b
w0s=np.linspace(0,.039,40)
f1=[];f2=[];defects=[]
for z in w0s:
    x=travel(z,1)
    y=2*travel(z,.5)
    f1.append(x@x);f2.append(y@y);defects.append((x-y)@(x-y))
    assert abs(x@x-(4+4*z+17*z*z))<1e-12 and abs(y@y-(2-4*z+4*z*z))<1e-12
assert all(np.diff(f1)>0) and all(np.diff(f2)<0) and all(np.diff(defects)<0)
a,b=vec(0)
da,db=vec(1)
for t in np.linspace(.0001,1,1001):
    direction=da-a+t*(db-b)
    assert abs((a+2*t*b)@direction-(-8+12*t-8*t*t))<1e-12
    assert abs(.5*b@direction-(-1-2*t))<1e-12
cdf=lambda x:NormalDist(-.4,1).cdf(math.log(x/(1-x)))
print('Boundary mass, draws:',cdf(.05)*(1-cdf(.95)),23250*256*cdf(.05)*(1-cdf(.95)))
print('Gaussian sign test, counterexample and derivatives verified.')

def spec(r):
    return tuple(r[k] for k in ['base','space','lr','p','h','sigma','eval_seed'])
short=[r for r in cif if r['epoch']=='10' and r['batch']=='64']
base={spec(r):r for r in short if float(r['beta'])==0}
changes=np.array([[float(r[k])-float(base[spec(r)][k]) for k in ('fid1','fid2')]
                  for r in short if spec(r) in base and float(r['beta'])==.1])
assert changes.shape==(6,2) and (changes<0).sum(axis=0).tolist()==[0,3]
check([min(changes[:,0]),max(changes[:,0])],[.00012,.00082])
print('Matched CIFAR epoch-10 beta wins at NFE 1/2:', (changes<0).sum(axis=0))
