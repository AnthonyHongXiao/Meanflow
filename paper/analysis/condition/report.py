"""Recompute the two follow-up comparisons from the frozen per-seed records."""
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parent
def read(name):
    return np.genfromtxt(root/(name+'.csv'),names=True,delimiter=',')
f=read('followup')
x=read('calibration')
t=read('trials_4001_4065')
assert list(f['seed'])==list(t['seed'])==list(range(4001,4065))
assert list(x['seed'])==list(range(5001,5033))+list(range(4001,4065))
assert np.max(abs(x['mu']**2+x['sd']**2-1.765))<1e-12
assert np.allclose(x[32:]['direct'],t['direct'],atol=1e-12,rtol=0)
a=np.clip(x['c']/2,0.,1.)
assert np.max(abs(x['alpha']-a))<1e-12
assert np.max(abs(x['chosen']-(1-a)*x['direct']-a*x['replace']+a*(1-a)*x['d2']))<1e-11
assert np.max(abs(x['partial']-.9*x['direct']-.1*x['replace']+.09*x['d2']))<1e-11
out=[]
def dump(z):
    return f'{np.mean(z):.5f}'
for s in (x[32:],x[:32]):
    base=s['direct']; n=len(s)
    print('mixture',s['mu'][0], 'n',n,'c quantiles',np.quantile(s['c'],[0,.25,.5,.75,1]))
    row=[f"{s['mu'][0]:.2f}",str(n),dump(base)]
    for field,y in [('partial',.1),('replace',1.),('chosen',None)]:
        d=s[field]-base
        # Direct equality when the fitted fraction is zero, up to roundoff.
        win=d< -1e-12
        tie=abs(d)<=1e-12
        print(field,dump(s[field]),'wins',sum(win),'ties',sum(tie),'vs full',np.mean(s[field]-s['replace']))
        if y is not None:
            pred=s['c']>y
            print('predicted',sum(pred),'realized among predictions',sum(pred&win),'total correct',sum(pred==win))
        row.extend([dump(s[field]),str(sum(win))+'/'+str(n)])
    print('margin+',sum(s['cal_margin']>0),'delta<0',sum(s['delta']<0))
    out.append(' & '.join(row)+r'\\')
rng=np.random.default_rng(81173)
idx=rng.integers(len(f),size=(20000,len(f)))
for k,lab in [('mse1','One jump'),('mse2','Two jumps'),('defect','Composition defect')]:
    x0=f['mf_'+k]; x1=f['beta_'+k]; d=x1-x0
    low,high=np.quantile(d[idx].mean(1),[.025,.975])*1e6
    print(k,x0.mean(),x1.mean(),sum(d<0),d.mean()*1e6,low,high)
    row=[lab,dump(x0),dump(x1),'$%+.1f$'%(d.mean()*1e6),'$[%+.1f,%+.1f]$'%(low,high),str(sum(d<0))+'/64']
    out.append(' & '.join(row)+r'\\')
for name,rows in [('mix_rows',out[:2]),('adam_rows',out[2:])]:
    p=root/(name+'.tex')
    text='\n'.join(rows)+'\n'
    if '--write' in sys.argv:p.write_text(text)
    else:assert p.read_text()==text

# Paired percentile intervals for the held-out effect of the fitted fraction.
frozen=x[32:]
print("Min calibration-test disagreement (test draws)",np.min(x['d2']))
for ref in ['direct','replace']:
    diff=frozen['chosen']-frozen[ref]
    est=np.r_[diff.mean(),np.quantile(diff[idx].mean(axis=1),[.025,.975])]
    print('fitted minus',ref,est)
    expected={'direct':[-.01676,-.02060,-.01313], 'replace':[-.00312,-.00433,-.00208]}[ref]
    assert np.array_equal(np.round(est,5),expected)
assert np.all(x[:32]['c']<0) and np.all(x[:32]['partial']>x[:32]['direct'])
assert np.all(x[:32]['replace']>x[:32]['direct'])
assert sum(frozen['c']>1)==50 and sum((frozen['c']>1)&(frozen['replace']<frozen['direct']))==48
assert abs(100*(1-frozen['chosen'].mean()/frozen['direct'].mean())-8.84)<.005
assert list(f['seed'])==list(frozen['seed'])
assert [sum(f['beta_'+k]<f['mf_'+k]) for k in ('mse1','mse2','defect')]==[22,15,52]
