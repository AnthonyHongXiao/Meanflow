"""Measure the Bellman defects that telescope exactly to the final latent shift."""
import json,time,torch,numpy as np
import mechanism as m
from mechanism import OUT,load,F,mse,init,dump
def probe(tag,grids):
 m.net,_=load(tag)
 rows={k:[] for k in grids}
 err=0.
 for seed in range(33281,33285):
  init_z=init(seed,64)
  direct=F(init_z,1.,0.)
  # Cache by prefix, never share a state from a different prefix.
  seen={(1.,):(init_z,direct)}
  for name,grid in grids.items():
   z=init_z;old=direct;terms=[]
   for j,(t,r) in enumerate(zip(grid[:-2],grid[1:-1])):
    key=tuple(grid[:j+2])
    if key not in seen:
     new=F(z,t,r);seen[key]=(new,F(new,r,0.))
    z,y=seen[key]
    terms.append(y-old);old=y
   full=old-direct
   err=max(err,(torch.stack(terms).sum(0)-full).abs().max().item())
   self_d=torch.stack([mse(x) for x in terms],1)
   # Signed contribution of each term to squared final discrepancy. Can be negative.
   signed=torch.stack([(x*full).flatten(1).mean(1) for x in terms],1)
   norm=mse(full)
   assert torch.allclose(signed.sum(1),norm,rtol=1e-4,atol=1e-7)
   rows[name].append(torch.cat([norm[:,None],self_d,signed],1).cpu().double().numpy())
 assert err<1e-5
 print(tag,'telescope max error',err,flush=True)
 return {k:np.concatenate(v) for k,v in rows.items()}
def compare(a,b):
 d=b-a
 return dict(mean0=a.mean().item(),mean1=b.mean().item(),delta=d.mean().item(),paired_se=float(d.std(ddof=1)/np.sqrt(len(d))),decrease_count=int((d<0).sum()))
@torch.inference_mode()
def main():
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 cfg=json.loads((OUT/'grids.json').read_text())['grids']
 grids={'2_geometric':[1.,.36,0.],'2_uniform':[1.,.5,0.]}
 for n in ('4','6'):
  for k in ('linear','geometric','uniform','adaptive','quadratic'):
   grids[n+'_'+k]=cfg[n][k]
 # Post-hoc projection of previous independently calibrated VT schedules (not new FID tests).
 historic=json.loads((m.R/'imagenet-b2-vt-sampler-20261216'/'confirmation.json').read_text())
 for rec in historic:
  if rec['method']=='calibrated' and rec['seed']==251:
   for label in ('mf','bellman'):
    grids[str(rec['nfe'])+'_legacy_'+label]=rec[label]['grid']
 out=dict(seeds=list(range(33281,33285)),count=256,grids=grids,models={})
 with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
  for mode in ('xt','vt'):
   pair=[probe(mode+s,grids) for s in ('0','1')]
   res={}
   for k,g in grids.items():
    l=len(g)-2
    info={}
    for i,a in enumerate(pair):
     raw=a[k];v=raw.mean(0)
     info[str(i)]=dict(direct=v[0],squared=v[1:l+1].tolist(),signed=v[l+1:].tolist(),
       cross=v[0]-v[1:l+1].sum(),local_total=v[1:l+1].sum(),vt_total=float((v[1:l+1]/np.square(g[:-2])).sum()))
     if k[0]!='2' and 'legacy' not in k:
      old=json.loads((OUT/(mode+str(i)+'-probe.json')).read_text())['profile'][k]['direct_mse']
      assert abs(v[0]-old)<1e-6,(k,old,v[0])
    info['terminal_delta']=compare(*[a[k][:,0] for a in pair])
    info['first_delta']=compare(*[a[k][:,1] for a in pair])
    res[k]=info
   out['models'][mode]=res;dump(OUT/'endpoint.json',out)
if __name__=='__main__':main()
