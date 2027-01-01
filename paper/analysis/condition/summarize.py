"""Aggregate by independent training seed. Run with --write to create TeX macros."""
from pathlib import Path
import csv,sys
import numpy as np
from scipy.stats import binomtest
root=Path(__file__).resolve().parent
with (root/'trials_4001_4065.csv').open() as fp:
    a=list(csv.DictReader(fp))
def col(k):return np.array([float(r[k]) for r in a])
assert list(col('seed'))==list(range(4001,4065))
pred=col('calibration_margin')>0
assert np.array_equal(pred,col('pred'))
change=col('delta')
assert abs(change-(col('updated')-col('base'))).max()<5e-15
assert abs(change+1.e-5*col('margin')).max()<1e-14
got=change<0
rho=col('partial')-col('direct')
rep=col('replace')-col('direct')
assert np.allclose(rho,.1*rep-.09*col('d2'),rtol=1e-9,atol=1e-14)
def count(z):return int(z.sum())
def ci(z):
    lo,hi=binomtest(count(z),len(z)).proportion_ci(.95,method='wilson')
    return f'{100*lo:.1f}',f'{100*hi:.1f}'
lo,hi=ci(got)
mac=dict(probePred=count(pred),probeHit=count(pred & got),probeBetter=count(got),probeAgree=count(pred==got),
         probeMuch=count(col('frac')>.5),probeAvg=f"{100*col('frac').mean():.1f}",
         probeMild=count(rho<0),probeHard=count(rep<0),probeRescue=count((rep>=0)&(rho<0)),
         probeRisk=f"{col('direct').mean():.5f}",probePartial=f"{col('partial').mean():.5f}",
         probeFull=f"{col('replace').mean():.5f}",probeBase=f"{col('base').mean():.5f}",
         probeDelta=f'{change.mean()*1e7:.3f}',probeCond=f'{change[pred].mean()*1e7:.3f}',
         probeLow=lo,probeHigh=hi,probeOpp=count(~pred & got),probeOther=count(~pred),
         probeRel=f"{100*(1-col('partial').mean()/col('direct').mean()):.2f}")
print(mac)
for name,sel in (('all',np.ones_like(pred)),('positive',pred),('negative',~pred)):
    print(name, count(sel),count(got&sel),ci(got[sel]),change[sel].mean(),np.median(change[sel]))
print('rep_worse',count(rep>=0),'mild_only',count((rep>=0)&(rho<0)),'rep_only',count((rep<0)&(rho>=0)))
s=''.join('\\newcommand{\\'+k+'}{'+str(v)+'}\n' for k,v in mac.items())
p=root/'numbers.tex'
if '--write' in sys.argv:p.write_text(s)
else: assert p.read_text()==s
