from pathlib import Path
import json, math, os, sys, time
import numpy as np
import torch
from sit import SiT_models
from evaluate_paired_multinfe import extract_state_dict
P=Path(__file__).resolve().parent
R=P.parent
OUT=P/'output'
XP=R/'imagenet-b2-ablation-72k-20261216'
pilot=R/'imagenet-b2-bellman-sampler-20261216'
vt=R/'imagenet-b2-vt-sampler-20261216'/'weights'
CFG=json.loads((XP/'protocol.json').read_text())
CK={'xt0':pilot/'mf72.pt','xt1':pilot/'bf72.pt','vt0':vt/'m48.pt','vt1':vt/'v48.pt',
    'xt0_60':pilot/'mf60.pt','xt1_60':pilot/'bf60.pt','official':R.parent/'source/checkpoints/official/sit_b_2_meanflow_ema.pt'}
def dump(path,d):
 tmp=path.with_suffix('.'+str(os.getpid())+'.part')
 tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def load(tag):
 model=SiT_models['SiT-B/2'](input_size=32,num_classes=1000,use_cfg=True,fused_attn=False,qk_norm=False)
 f=CK[tag]
 x=torch.load(f,map_location='cpu',mmap=True,weights_only=False)
 if tag=='official':
  weights=x.get('ema',x.get('net_ema1',x))
  weights={k.removeprefix('module.'):v for k,v in weights.items()}
  a={}
 else:
  a=x['args'];weights,kind=extract_state_dict(x)
  assert x['steps']==(60000 if '_' in tag else 72000 if tag.startswith('xt') else 48000)
  assert kind=='ema' and a['parameterization']==('state' if tag[0]=='x' else 'velocity')
  assert a['learning_rate']==3e-6 and a['seed']==137 and a['bellman_weight']==(0 if tag[2]=='0' else .1)
  assert x['source_checkpoint_sha256']==CFG['source_sha256'] and a['relax_min_span']==.02
 model.load_state_dict(weights,strict=True)
 return model.cuda().eval(),a
def F(z,t,r):
 a=z.new_full((len(z),),t) if isinstance(t,(int,float)) else t
 b=z.new_full((len(z),),r) if isinstance(r,(int,float)) else r
 return z-(a-b)[:,None,None,None]*net(z,b,a,y=labels).float()
def mse(x): return x.float().square().flatten(1).mean(1)
def D(z,t,r,s):
 return mse(F(z,t,r)-F(F(z,t,s),s,r))
def init(seed,count):
 global labels
 gen=torch.Generator(device='cuda').manual_seed(seed)
 z=torch.randn(count,4,32,32,generator=gen,device='cuda')
 labels=torch.randint(0,1000,(count,),generator=gen,device='cuda')
 return z
def geo(n):
 return [1.,*(.36*.55**i for i in range(n-1)),0.]
def calib():
 global net
 net,a=load('official')
 bins=16
 path=np.linspace(.36,0,bins+1).tolist();all_d=[]
 for seed in range(22031,22035):
  z=F(init(seed,64),1.,.36);ds=[]
  for t,r in zip(path,path[1:]):
   s=(t+r)/2
   one=F(z,t,r);z=F(F(z,t,s),s,r);ds.append(mse(one-z))
  all_d.append(torch.stack(ds,1))
 d=torch.cat(all_d).double().mean(0).cpu().numpy()
 w=d**.25;cdf=np.r_[0.,np.cumsum(w)/sum(w)]
 grids={}
 for n in (4,6):
  grids[str(n)]={'uniform':[1-i/n for i in range(n+1)],'linear':[1.]+[.36*(1-i/(n-1)) for i in range(n)],
   'geometric':geo(n),'quadratic':[1.]+[.36*(1-i/(n-1))**2 for i in range(n)],
   'adaptive':[1.,.36,*np.interp(np.arange(1,n-1)/(n-1),cdf,path).tolist(),0.]}
  for k,g in grids[str(n)].items():
   assert len(g)==n+1 and g[0]==1 and g[-1]==0 and all(t>r for t,r in zip(g,g[1:]))
   if k!='uniform':assert g[1]==.36
 out=dict(reference='ZhuYu B/2 official EMA',sha=CFG['source_sha256'],seeds=list(range(22031,22035)),count=256,bin_times=path,bin_state_mse=d.tolist(),density='state MSE ** 0.25',grids=grids)
 dump(OUT/'grids.json',out);print('grids',grids,flush=True)
def trainprobe(a):
 global labels
 from dataset import LMDBLatentsDataset
 from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
 ds=LMDBLatentsDataset(a['data_dir'],flip_prob=.5)
 torch.manual_seed(28039)
 ids=torch.randperm(len(ds))[:2048].tolist()
 # Independent map-consistency evaluation on training-distribution latents. No gradients.
 raw=[]
 for j in range(0,2048,64):
  items=[ds[i] for i in ids[j:j+64]]
  mom=torch.stack([item[0] for item in items]).cuda()
  clean=DiagonalGaussianDistribution(mom).sample()*.18215
  labels=torch.tensor([int(item[1]) for item in items],device='cuda',dtype=torch.long).reshape(-1)
  labels[torch.rand(64,device='cuda')<a['cfg_prob']]=1000
  tpair=torch.sigmoid(torch.randn(64,2,device='cuda')*a['time_sigma']+a['time_mu']).sort(dim=1).values
  r,t=tpair.unbind(dim=1);s=r+(t-r)*torch.rand_like(r)
  z=(1-t[:,None,None,None])*clean+t[:,None,None,None]*torch.randn_like(clean)
  val=D(z,t,r,s)
  raw.append(torch.stack([t-r,val],1))
 x=torch.cat(raw).double();count=len(x);x=x[x[:,0]>a['relax_min_span']]
 return dict(seed=28039,count=count,eligible=len(x),state=x[:,1].mean().item(),velocity=(x[:,1]/x[:,0].square()).mean().item(),interpretation='non-diagonal draws conditional on gap>0.02; EMA, not the logged online objective')
def paths(grids):
 # Measurements along actual trajectories with independent calibration noise.
 out={}
 for n,gs in grids.items():
  for name,g in gs.items():
   draws=[]
   for seed in [33281,33282,33283,33284]:
    z=init(seed,64);direct=F(z,1.,0.);ls=[];seams=[];u=torch.Generator(device='cuda').manual_seed(seed+400)
    for i,(t,r) in enumerate(zip(g,g[1:])):
     s=r+(t-r)*torch.rand(len(z),device='cuda',generator=u);edge=F(z,t,r)
     ls.append(mse(edge-F(F(z,t,s),s,r)))
     if i+2<len(g):
      b=g[i+2];seams.append(mse(F(z,t,b)-F(edge,r,b)))
     z=edge
    draws.append(torch.stack([*ls,*seams,mse(direct-z)],1))
   rows=torch.cat(draws).double().cpu().numpy();avg=rows.mean(0);l=int(n)
   gaps=-np.diff(g);sw=gaps>.02
   out[n+'_'+name]=dict(edge=avg[:l].tolist(),adjacent=avg[l:-1].tolist(),direct_mse=float(avg[-1]),tail_mse=float(avg[1:l].sum()),loss_x=float(avg[:l][sw].sum()),loss_v=float((avg[:l]/gaps**2)[sw].sum()))
 return out
def scaling():
 out=[]
 for t in (.04,.06,.09,.12,.18,.24,.30,.36,.48,.60,.80,1.):
  fractions=[.125,.25,.375,.50,.625,.75,.875,1.]
  ds=[]
  for seed in [41811,41812]:
   z=init(seed,64)
   if t<1.:z=F(z,1.,t)
   u=torch.rand(64,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed+100))
   ds.append(torch.stack([D(z,t,t*(1-w),t*(1-w)+t*w*u) for w in fractions],1))
  avg=torch.cat(ds).double().mean(0).cpu().tolist()
  out.extend([dict(t=t,gap=t*w,relative=w,state=e,velocity=e/(t*w)**2) for w,e in zip(fractions,avg)])
 return out
def fits(rows):
 results={}
 for region in ['all','tail','tail_active']:
  for score in ['state','velocity']:
   valid=[x for x in rows if (region=='all' or x['t']<=.36) and (region!='tail_active' or x['gap']>.02)]
   y=np.log([r[score] for r in valid]);ts=np.array([r['t'] for r in valid])
   for cols in [('relative',),('gap',),('relative','t')]:
    X=np.column_stack([np.ones(len(y)),*[np.log([r[c] for r in valid]) for c in cols]])
    pred=np.empty_like(y)
    for t in np.unique(ts):
     mask=ts!=t;pred[~mask]=X[~mask]@np.linalg.lstsq(X[mask],y[mask],rcond=None)[0]
    b=np.linalg.lstsq(X,y,rcond=None)[0]
    results[region+'_'+score+'_'+'_'.join(cols)]=dict(n=len(y),heldout_log_r2=float(1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2)),coeff=b.tolist())
 return results
@torch.inference_mode()
def driver(tags):
 global net
 torch.backends.cuda.matmul.allow_tf32=True
 torch.backends.cudnn.allow_tf32=True
 with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
  if 'calibrate' in tags:
   if not (OUT/'grids.json').exists():calib()
   tags=[tag for tag in tags if tag!='calibrate']
  for tag in tags:
   path=OUT/(tag+'-probe.json')
   if path.exists():continue
   t0=time.time();net,a=load(tag);print('start',tag,flush=True)
   train=trainprobe(a);print(tag,'train-like',train,flush=True)
   scale=scaling();fit=fits(scale);print(tag,'tail',fit['tail_active_state_relative'],fit['tail_active_state_gap'],flush=True)
   grid=json.loads((OUT/'grids.json').read_text())['grids'];profile=paths(grid)
   dump(path,dict(tag=tag,file=str(CK[tag]),grid=grid,train=train,scale=scale,fit=fit,profile=profile,elapsed=time.time()-t0))
   print('complete',tag,time.time()-t0,flush=True)
if __name__=='__main__':driver(sys.argv[1:])
