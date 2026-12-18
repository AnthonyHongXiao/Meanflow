"""Frozen-grid FID-50K. Paired random stream and scorer match the B/2 ablation."""
import os,json,time,math,sys,fcntl,traceback
from pathlib import Path
import torch,numpy as np
from mechanism import load,P,R,OUT,XP,CK,CFG,geo,dump
from torch_fidelity.metric_fid import fid_featuresdict_to_statistics,fid_statistics_to_metric
from torch_fidelity.utils import create_feature_extractor
from evaluate_paired_multinfe import load_fid_statistics
from diffusers.models import AutoencoderKL
RESULT=OUT/'fid'
RESULT.mkdir(exist_ok=True)
grids=json.loads((OUT/'grids.json').read_text())['grids']
modes={'xt':(0,1,2),'vt':(251,757,1597)}
def plan():
 for si in range(3):
  for mode in ['xt','vt']:
   seed=modes[mode][si]
   for n in [6,4]:
    for kind in ['geometric','linear','quadratic','adaptive','uniform']:
     for suf in ['0','1']:
      tag=mode+suf
      yield dict(id=f'{tag}-{n}-{kind}-{seed}',tag=tag,mode=mode,step=(72000 if mode=='xt' else 48000),
        ckpt=str(CK[tag]),lr=3e-6,weight=(0 if suf=='0' else .1),grid=grids[str(n)][kind],
        nfe=n,kind=kind,seed=seed,samples=50000)
def reuse(t):
 if t['kind']!='geometric':return None
 assert t['grid']==geo(t['nfe'])
 if t['mode']=='xt' and t['seed']==0:
  arm='lr3e-6_w0_state' if t['tag']=='xt0' else 'lr3e-6_w0p1_official_state'
  src=XP/'arms'/arm/'eval'/'step-0072000.json'
  rec=json.loads(src.read_text());assert rec['step']==72000 and rec['arm']==arm
  z=next(x['selected'] for x in rec['rows'] if x['nfe']==t['nfe'])
 elif t['mode']=='vt':
  src=R/'imagenet-b2-vt-sampler-20261216'/'confirmation.json'
  z=next(x for x in json.loads(src.read_text()) if x['nfe']==t['nfe'] and x['seed']==t['seed'] and x['method']=='fixed')['mf' if t['tag']=='vt0' else 'bellman']
 else:return None
 assert all(z[k]==t[k] for k in ['grid','seed','samples']) and 0<z['fid']<math.inf
 return dict(**t,fid=z['fid'],source=str(src),reused=True)
def prepare():
 tasks=list(plan());assert len(tasks)==len({t['id'] for t in tasks})==120
 for t in tasks:
  old=reuse(t)
  if old:dump(RESULT/(t['id']+'.json'),old)
 dump(P/'plan.json',dict(seeds=modes,nfe=[4,6],count=50000,batch=64,calibration='official EMA, no FID selection',tasks=tasks))
 print('FROZEN',len(tasks),'reuse',len(list(RESULT.glob('*.json'))))
@torch.inference_mode()
def run(label):
 status=P/('worker-'+label+'.json')
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 vae=AutoencoderKL.from_pretrained(CFG['vae'],local_files_only=True).cuda().eval()
 inc=create_feature_extractor('inception-v3-compat',['2048'],cuda=True,verbose=False).eval()
 ref=load_fid_statistics(CFG['fid_stats'])
 nets={}
 tasks=json.loads((P/'plan.json').read_text())['tasks']
 for t in tasks:
  save=RESULT/(t['id']+'.json')
  if save.exists():continue
  with (RESULT/(t['id']+'.lock')).open('a') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if save.exists():continue
   tag=t['tag'];grid=t['grid'];startwall=time.time()
   def progress(state,at):
    dump(status,dict(phase=state,task=t['id'],done=at,started=startwall,updated=time.time(),pid=os.getpid()))
   progress('running',0);print('start',t['id'],flush=True)
   if tag not in nets:nets[tag]=load(tag)[0]
   model=nets[tag];rng=torch.Generator(device='cuda').manual_seed(t['seed']*1_000_003);features=[]
   for start in range(0,50000,64):
    width=min(64,50000-start)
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
   dump(save,dict(**t,fid=fid,source='fixed-grid B/2 exact 50K',seconds=time.time()-startwall,reused=False))
   progress('scored',50000);print('scored',t['id'],fid,round(time.time()-startwall,2),flush=True)
 dump(status,dict(phase='queue_drained',pid=os.getpid(),updated=time.time()))
if __name__=='__main__':
 label=sys.argv[1]
 if label=='prepare':prepare()
 else:
  try:run(label)
  except Exception as e:
   dump(P/('worker-'+label+'.json'),dict(phase='failed',error=str(e)[:400],pid=os.getpid(),updated=time.time()))
   traceback.print_exc();raise
