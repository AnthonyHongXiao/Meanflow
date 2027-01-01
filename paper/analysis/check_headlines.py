"""Offline checks for abstract, Figure 8 and learning rate comparison."""
from pathlib import Path
import csv, json
here=Path(__file__).resolve().parent
anon=(here/'tables.csv').is_file()
root=here if anon else here.parent/'data'
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))
def pct(a,b):return 100*(1-float(b)/float(a))
pairs={}
for r in read('tables' if anon else 'paired'):
    if r['dataset']!='ImageNet-256': continue
    k=(r['method'],r['backbone'],r['p_percent'],r['aux'],r['added_updates'])
    assert r['side'] not in pairs.setdefault(k,{})
    pairs[k][r['side']]=r
assert len(pairs)==8
gains={k:pct(v['start']['fid2'],v['post']['fid2']) for k,v in pairs.items()}
best=max(gains,key=gains.get)
assert best[:3]==('iMF_sb','SiT-XL/2','50') and round(gains[best],1)==25.6
assert [float(pairs[best][s]['h']) for s in ('start','post')]==[.25,.68]
if anon:
    series=[r for r in read('xl_series') if r['backbone']=='DiT-XL/2' and r['p_percent']=='50']
else:
    series=[dict(r,h=r['midpoint']) for r in read('snap_48k') if float(r['p_equal'])==.5]
seq={int(r['step']):r for r in series}
src=next(x['start'] for k,x in pairs.items() if k[:3]==('MeanFlow','DiT-XL/2','50'))
assert all(float(seq[t]['h'])==float(src['h'])==.5 for t in (6000,12000,18000))
snap=pct(src['fid2'],seq[18000]['fid2'])
assert round(snap,1)==9.2 and float(seq[18000]['fid1'])>float(src['fid1'])
print('Snap at h=0.5',snap)
if anon:
    a,=[x for x in read('transfer') if x['model']=='iMF-B/2' and x['batch']=='256' and x['nfe']=='2']
    assert json.loads(a['grid'])==[1,.5,0]
    native=pct(a['start'],a['post'])
else:
    scores=json.loads((root/'posttrain/I-B/epoch-01-bs256.json').read_text())['scores']
    a,b=[next(r for r in scores[k] if r['nfe']==2) for k in ('release','batch256')]
    assert a['grid']==b['grid']==[1,.5,0] and a['seed']==b['seed']
    native=pct(a['fid'],b['fid'])
    tex=(here.parent/'sections/abstract-results.tex').read_text()
    assert all(val in tex for val in [r'25.6\%',r'9.2\%'])
assert round(native,1)==1.6
print('ImageNet table max NFE2 reduction (training + grid)',gains[best], 'Native iMF B/2', native)
d={}
for r in read('b_series' if anon else 'b2_72k'):
    if anon and r['loss']!='MF': continue
    p=int(r['p_percent']) if anon else int(float(r['p'])*100)
    b=float(r['beta'])
    if (p,b) not in [(0,.1),(75,0),(75,.1),(75,.3)] or int(r['step'])>72000: continue
    k=p,b,int(r['step']),int(r['nfe'])
    assert k not in d and int(r['samples'])==50000
    d[k]=float(r['fid'])
assert len(d)==192
for label,start,post,expected in [
    ('joint',(75,0),(0,.1),[12]*4),('weight',(75,.3),(75,.1),[9,12,12,12]),
    ('interval',(75,.1),(0,.1),[12]*4),('penalty alone',(75,0),(75,.1),[4,1,0,0])]:
    differences=[[d[(*post,t,n)]-d[(*start,t,n)] for t in range(6000,72001,6000)] for n in (1,2,4,6)]
    wins=[sum(x<0 for x in v) for v in differences]
    assert wins==expected
    print(label,wins,'mean changes',[round(sum(v)/12,6) for v in differences])
q={(float(r['lr']),int(r['step']),int(r['nfe'])):float(r['fid']) for r in read('b2_lr' if anon else 'b2_fixed')
   if float(r['beta'])==.1 and float(r['p'])==0 and float(r['lr']) in [2.1e-6,3e-6]}
assert len(q)==32
assert [(t,n) for t in range(6000,24001,6000) for n in (1,2,4,6) if q[3e-6,t,n]>=q[2.1e-6,t,n]]==[(18000,1)]
print('Learning rate: 15/16 lower with 3e-6. All checks passed.')

def truncated(x):
    from decimal import Decimal, ROUND_DOWN
    return str(Decimal(x).quantize(Decimal('.01'),rounding=ROUND_DOWN))
assert [truncated(r['fid2']) for r in [src]+[seq[t] for t in (6000,12000,18000)]]==['2.58','2.43','2.36','2.34']
if anon: first=next(r for r in read('xl_series') if r['backbone']=='DiT-XL/2' and r['p_percent']=='0' and r['step']=='6000')
else: first=next(r for r in read('snap_48k') if float(r['p_equal'])==0 and r['step']=='6000')
assert [round(pct(src[k],first[k]),1) for k in ('fid1','fid2')]==[3.5,5.2]
print('Snap at 6k and all four common-grid scores verified.')
