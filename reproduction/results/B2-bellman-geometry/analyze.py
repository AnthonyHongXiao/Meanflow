"""Local, CPU-only audit. Run with the matching files in output/ and the historical VT paired data."""
import statistics as st, json, math
from pathlib import Path
P=Path(__file__).resolve().parent
D=P/'output'
def read(name):return json.loads((D/(name+'.json')).read_text(encoding='utf-8'))
def paired(a):
 return dict(n=len(a),mean=st.mean(a),sd=st.stdev(a) if len(a)>1 else None,negative=sum(x<0 for x in a),values=a)
def boundary():
 # Illustrative neighborhoods, not selected with FID. t and r are ordered logistic-normal samples.
 import math
 from statistics import NormalDist
 cdf=NormalDist(-.4,1.).cdf
 out={}
 for radius in (.025,.05,.1):
  logit=math.log((1-radius)/radius)
  p=.25*2*(1-cdf(logit))*cdf(-logit)
  expected=p*(72000-750)*256
  out[str(radius)]=dict(probability=p,expected=expected,
    expected_split_bounds=[expected*.04,expected*.04/(1-2*radius)])
 return out
def summarize():
 hist=json.loads((P.parent/'B2-vt-sampler-results.json').read_text(encoding='utf8'))
 end=read('endpoint');plan=read('plan');data=read('paired')
 tasks={t['id']:t for t in plan['tasks']};assert len(tasks)==120
 records={}
 for row in data:
  id=row['id'];t=tasks[id]
  assert id not in records and all(row[k]==v for k,v in t.items())
  assert row['samples']==50000 and math.isfinite(row['fid']) and row['fid']>0
  g=row['grid'];assert len(g)==t['nfe']+1 and g[0]==1. and g[-1]==0 and all(a>b for a,b in zip(g,g[1:]))
  assert g==end['grids'][str(t['nfe'])+'_'+t['kind']]
  records[id]=row['fid']
 result=dict(boundary=boundary(),verified=len(records),reused=sum(x['reused'] for x in data),historical={},mechanism={},fid={})
 assert result['reused']==16
 for n in [2,4,6]:
  for j,tag in enumerate(['mf','bellman']):
   res={}
   for method,kind in [('fixed','geometric'),('calibrated','legacy_'+tag)]:
    k=str(n)+'_'+kind
    vals={r['seed']:r[tag] for r in hist['paired'] if r['nfe']==n and r['method']==method}
    assert set(vals)==set(plan['seeds']['vt'])
    for s,v in vals.items():
     assert v['samples']==50000 and v['seed']==s and v['grid']==end['grids'][k]
     if n>2 and method=='fixed': assert records[f'vt{j}-{n}-geometric-{s}']==v['fid']
    res[method]=dict(direct=end['models']['vt'][k][str(j)]['direct'],fid=[vals[s]['fid'] for s in plan['seeds']['vt']])
   old,new=res['fixed'],res['calibrated']
   res.update(percent=100*(new['direct']/old['direct']-1),diff=paired([b-a for a,b in zip(old['fid'],new['fid'])]))
   result['historical'][f'{n}_{tag}']=res
 for mode,suffix in [('xt',''),('vt',''),('xt','_60')]:
  z=[read(mode+str(i)+suffix+'-probe') for i in [0,1]]
  typ='state' if mode=='xt' else 'velocity'
  vals=[x['train'][typ] for x in z]
  assert all(x['train']['eligible']==1939 and len(x['scale'])==96 for x in z)
  summary=dict(train=vals,train_percent=100*(vals[1]/vals[0]-1))
  for n in ['4','6']:
   b=n+'_geometric';profiles=[x['profile'][b] for x in z]
   key='loss_x' if typ=='state' else 'loss_v'
   first=[x['edge'][0]/(1 if typ=='state' else .64**2) for x in profiles]
   summary[n]=dict(head_percent=100*(first[1]/first[0]-1),
      tail_state_ratios=[x['profile'][b]['tail_mse']/x['profile'][n+'_linear']['tail_mse'] for x in z],
      end_percent=100*(profiles[1]['direct_mse']/profiles[0]['direct_mse']-1))
   if not suffix:
    p=end['models'][mode][b]
    summary[n]['signed_first_percent']=[100*p[j]['signed'][0]/p[j]['direct'] for j in ['0','1']]
  result['mechanism'][mode+suffix]=summary
 for mode,seeds in plan['seeds'].items():
  for n in (4,6):
   out={};key=f'{mode}-{n}'
   def fid(j,k,s):return records[f'{mode}{j}-{n}-{k}-{s}']
   for kind in ['uniform','linear','geometric','quadratic','adaptive']:
    try:
     x,y=[[fid(j,kind,s) for s in seeds] for j in (0,1)]
     out[kind]=dict(mf=st.mean(x),bellman=st.mean(y),delta=paired([b-a for a,b in zip(x,y)]))
    except KeyError:pass
   for a,b in [('geometric','linear'),('linear','uniform'),('quadratic','linear'),('adaptive','linear')]:
    if a not in out or b not in out:continue
    x,y=[[fid(j,a,s)-fid(j,b,s) for s in seeds] for j in (0,1)]
    out[a+'-'+b]=dict(mf=paired(x),bellman=paired(y),interaction=paired([v-u for u,v in zip(x,y)]))
   result['fid'][key]=out
 return result
if __name__=='__main__':
 x=summarize()
 (D/'summary.json').write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
 print('Verified',x['verified'],'of 120 scores. Only complete three-seed contrasts included.')
 for k,v in x['historical'].items():print(k,round(v['percent'],3),v['diff'])
 print(x['mechanism'])
