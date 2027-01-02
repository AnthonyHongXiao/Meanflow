"""Recompute full FID and matched class-balanced 10k diagnostics on saved features."""
import os,json,hashlib,time
from pathlib import Path as P
import numpy as np
D=P(os.environ["D"]);N=P(os.environ["N"]);X=P(os.environ["X"])
roots=[D/'I-XL/native-fid/epoch-00', N/'I-XL/native-fid/epoch-01',X/'I-XL/native-fid/step-1029237']
ref=D/'eval_inputs/imagenet_256_fid_stats.npz'
assert hashlib.sha256(ref.read_bytes()).hexdigest()=='f2c1c454077b28860203bd783ee5291913964355a6e70e0d0d7ad051fe0f4004'
with np.load(ref,allow_pickle=False) as z:mu=z['ref_mu'].astype('float64');sig=z['ref_sigma'].astype('float64')
v,u=np.linalg.eigh(sig)
assert v.min()>-1e-8
rot=u*np.sqrt(np.maximum(v,0))
def fid(a):
 m=a.mean(0)
 dm=float(np.sum((m-mu)**2))
 y=a-m
 y=y@rot
 r=y.T@y/(len(y)-1)
 tr=np.linalg.eigvalsh(r)
 ds=float(a.var(0,ddof=1).sum()+np.trace(sig)-2*np.sqrt(np.maximum(tr,0)).sum())
 return dict(fid=dm+ds,mean=dm,cov=ds)
out=[]
for n in (1,2):
 for root in roots:
  f=root/f'nfe-{n}'
  info=json.loads((f/'score.json').read_bytes())
  assert info['seed']==99 and info['samples']==50000 and info['grid']==([1,0] if n==1 else [1,.5,0])
  assert info['nfe']==n and info['model']=='iMF-XL/2'
  with np.load(f/'paired-first-batch.npz',allow_pickle=False) as p:
   assert int(p['seed'])==99 and np.array_equal(p['classes'],np.arange(80)) and p['images'].shape==(80,256,256,3)
  feats=np.empty((50000,2048),'float64')
  for i in range(625):
   feats[i*80:(i+1)*80]=np.load(f/f'feat-{i:04d}.npy',allow_pickle=False)
  assert np.isfinite(feats).all()
  full=fid(feats);print('full',n,info['epoch'],full,info['fid'],flush=True)
  assert abs(full['fid']-info['fid'])<1e-5
  # 125 batches = 10,000 images. Each class occurs exactly ten times per group.
  group=[fid(w)['fid'] for w in np.split(feats,5)]
  row=dict(nfe=n,step=info['step'],epoch=info['epoch'],seed=99,official_fid=info['fid'],recomputed=full,blocks_10k=group)
  out.append(row)
  print(row,flush=True)
  tmp=X/'matched.tmp';tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(X/'matched.json')
  del feats
print('done',time.time(),flush=True)
