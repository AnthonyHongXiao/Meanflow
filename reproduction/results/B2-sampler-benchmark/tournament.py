"""Frozen-grid FID-50K. Paired random stream and scorer match the B/2 ablation."""
import os,json,time,math,sys,fcntl,traceback
from pathlib import Path
import torch,numpy as np
from mechanism import load,P,R,OUT,XP,CK,CFG,geo,dump
from torch_fidelity.metric_fid import fid_featuresdict_to_statistics,fid_statistics_to_metric
from torch_fidelity.utils import create_feature_extractor
from evaluate_paired_multinfe import load_fid_statistics
from diffusers.models import AutoencoderKL

from readout_plan import read,save
from statistics import mean,stdev
from hashlib import sha256
from itertools import product
from functools import lru_cache
legacy=R/'imagenet-b2-bellman-geometry-20261217'/'output'
table=P/'tables'
tags=('xt0','xt1')
profile='B2-72K-EMA-bf16-64-tf32-v1'
def candidates(n):
    if n==2:return [[1.,h,0.] for h in (.24,.30,.36,.42,.48,.54,.60)]
    return [[1.,*(h*r**j for j in range(n-1)),0.] for h,r in product([.26,.36,.46],[.40,.55,.72])]
def fixed(n):
    q=read(legacy/'grids.json')['grids'].get(str(n),{'uniform':[1.,.5,0.],'geometric':geo(2)})
    assert q['geometric']==geo(n)
    return {**q,**read(P/'plans/frozen.json')[str(n)]}
def checkgrid(g,n):
    assert len(g)==n+1 and g[0]==1 and g[-1]==0 and all(x>y for x,y in zip(g,g[1:]))
def record(tag,grid,seed,count):
    c=CK[tag];s=c.stat()
    return dict(tag=tag,grid=grid,seed=seed,samples=count,step=72000,ckpt=str(c),bytes=s.st_size,mtime=s.st_mtime_ns,profile=profile)
def prior(t):
    n=len(t['grid'])-1;tag=t['tag']
    if t['samples']!=50000:return
    if t['grid']==geo(n) and t['seed']==0:
        arm='lr3e-6_w0_state' if tag=='xt0' else 'lr3e-6_w0p1_official_state'
        file=XP/'arms'/arm/'eval'/'step-0072000.json'
        old=read(file);assert old['arm']==arm and old['step']==72000
        z=next(r['selected'] for r in old['rows'] if r['nfe']==n)
        assert all(z[k]==t[k] for k in ('seed','grid','samples'))
        return z['fid'],str(file)
    for file in (legacy/'fid').glob(f'{tag}-{n}-*-{t["seed"]}.json'):
        z=read(file)
        if all(z[k]==t[k] for k in ('seed','grid','samples','tag','ckpt','step')):return z['fid'],str(file)
@lru_cache(None)
def assets():
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    return (AutoencoderKL.from_pretrained(CFG['vae'],local_files_only=True).cuda().eval(),
        create_feature_extractor('inception-v3-compat',['2048'],cuda=True,verbose=False).eval(),
        load_fid_statistics(CFG['fid_stats']),{tag:load(tag)[0] for tag in tags})
@torch.inference_mode()
def score(tag,grid,seed,count):
   t=record(tag,grid,seed,count)
   key=sha256(json.dumps(t,sort_keys=True).encode()).hexdigest()
   file=P/'scores'/(key+'.json')
   if file.exists():
    old=read(file);assert all(old[k]==t[k] for k in t) and 0<old['fid']<math.inf
    return old['fid']
   reuse=prior(t)
   if reuse:
    fid,src=reuse
    assert 0<fid<math.inf
    save(file,dict(**t,fid=fid,source=src));return fid
   startwall=time.time()
   def progress(phase,done):
    save(P/'progress.json',dict(**t,phase=phase,done=done,pid=os.getpid(),updated=time.time()))
   progress('loading',0)
   vae,inc,ref,nets=assets()
   model=nets[tag];rng=torch.Generator(device='cuda').manual_seed(t['seed']*1_000_003);features=[]
   for start in range(0,count,64):
    width=min(64,count-start)
    z=torch.randn(width,model.in_channels,32,32,device='cuda',generator=rng)
    y=torch.randint(0,1000,(width,),device='cuda',generator=rng)
    with torch.autocast('cuda',dtype=torch.bfloat16):
     for a,b in zip(grid,grid[1:]):
      src=z.new_full((width,),a);dst=z.new_full((width,),b)
      z=z-(a-b)*model(z,dst,src,y=y)
    pixels=(((vae.decode(z.float()/0.18125).sample+1.)/2.).clamp(0.,1.)*255.).to(torch.uint8)
    features.append(inc(pixels)[0].cpu())
    if start%3200==0:progress('running',start+width)
   generated=fid_featuresdict_to_statistics({'2048':torch.cat(features)},'2048')
   generated={k:np.asarray(v,dtype=np.float64) for k,v in generated.items()}
   fid=float(fid_statistics_to_metric(generated,ref,False)['frechet_inception_distance'])
   assert 0<fid<math.inf

   save(file,dict(**t,fid=fid,source='computed',seconds=time.time()-startwall))
   print('score',tag,grid,seed,count,fid,round(time.time()-startwall,2),flush=True)
   progress('scored',count)
   return fid
def pair(grid,seed,count):
    a,b=[score(tag,grid,seed,count) for tag in tags]
    return dict(grid=grid,mf=a,bf=b,delta=b-a,joint=(a+b)/2,seed=seed,samples=count)
def search(n):
    path=P/'plans'/f'search-{n}.json'
    if path.exists():return read(path)['winner']
    # Equal budget, same candidate and same draw for both checkpoints. No test-seed tuning.
    first=[pair(g,19,4096) for g in candidates(n)]
    second=[pair(v['grid'],97,8192) for v in sorted(first,key=lambda q:q['joint'])[:3]]
    g=min(second,key=lambda q:q['joint'])['grid']
    save(path,dict(nfe=n,first=first,second=second,winner=g,criterion='minimum paired mean on seed 97 among top 3 from seed 19'))
    return g
def stats(v):
    return dict(mean=mean(v),sd=stdev(v) if len(v)>1 else None,wins=sum(x<0 for x in v),values=v)
def summarize(n):
    data=[read(table/f'{n}-{s}.json') for s in [0,1,2] if (table/f'{n}-{s}.json').exists()]
    assert data
    for a in data:assert a['samples']==50000 and a['complete'] and list(a['methods'])==list(data[0]['methods'])
    rows={}
    for kind in data[0]['methods']:
        r=[a['methods'][kind] for a in data];base=[a['methods']['geometric'] for a in data]
        assert all(z['grid']==r[0]['grid'] for z in r)
        rows[kind]=dict(grid=r[0]['grid'],mf=stats([z['mf'] for z in r]),bf=stats([z['bf'] for z in r]),
            bf_minus_mf=stats([z['delta'] for z in r]),**{k+'_vs_geo':stats([z[k]-b[k] for z,b in zip(r,base)]) for k in ('mf','bf','delta')})
    def contrast(x,y):
        return {k:stats([a['methods'][x][k]-a['methods'][y][k] for a in data]) for k in ('mf','bf','delta')}
    contrasts={'geometric_minus_uniform':contrast('geometric','uniform')}
    if n>2:contrasts.update(linear_minus_uniform=contrast('linear','uniform'),geometric_minus_linear=contrast('geometric','linear'))
    best=min(rows,key=lambda k:rows[k]['bf']['mean'])
    candidates_ok=[k for k,v in rows.items() if len(data)==3 and v['bf_vs_geo']['wins']==3 and v['bf_vs_geo']['mean']<=-.01]
    winner=min(candidates_ok,key=lambda k:rows[k]['bf']['mean']) if candidates_ok else None
    save(table/f'summary-{n}.json',dict(seeds=[a['seed'] for a in data],rows=rows,contrasts=contrasts,
        lowest_bf=best,transfer=winner,complete=len(data)==3))
def run(n,seed):
    assert n in [2,4,6] and seed in (0,1,2)
    dest=table/f'{n}-{seed}.json'
    methods=fixed(n)
    methods['rollout']=search(n)
    rows={}
    for name,g in methods.items():
        checkgrid(g,n)
        rows[name]=pair(g,seed,50000)
        save(table/f'partial-{n}-{seed}.json',dict(methods=rows,complete=False))
    save(dest,dict(nfe=n,step=72000,lr=3e-6,seed=seed,samples=50000,methods=rows,complete=True))
    summarize(n)
def check():
    for n in [2,4,6]:
        for g in list(fixed(n).values())+candidates(n):checkgrid(g,n)
        for tag in tags:assert prior(record(tag,geo(n),0,50000))
        print(n,len(fixed(n)),len(candidates(n)),geo(n))
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:run(int(sys.argv[1]),int(sys.argv[2]))
