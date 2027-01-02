"""Snap MF alpha=0 objective with detached online Bellman consistency in state space."""
from sncommon import *
import src.training.loss as lossmod
from torch.utils.data import DataLoader,Sampler
import signal,random,datetime
import torch.distributed as dist
rank=int(os.environ.get('LOCAL_RANK','0'))
world=int(os.environ.get('WORLD_SIZE','1'))
def reduce_gradients(live):
 # Each microbatch was scaled by 1/8, including on unequal-size ranks.
 # Sum BEFORE clipping. Avoid additional model-sized allocations.
 bucket=[];count=0
 def sync(parts):
  flat=torch._utils._flatten_dense_tensors(parts)
  dist.all_reduce(flat,op=dist.ReduceOp.SUM)
  for g,t in zip(parts,torch._utils._unflatten_dense_tensors(flat,parts)):g.copy_(t)
 for p in live:
  if p.grad is None:continue
  if count>=16000000 or (bucket and p.grad.dtype!=bucket[-1].dtype):
   sync(bucket);bucket=[];count=0
  bucket.append(p.grad);count+=p.numel()
 if bucket:sync(bucket)
def save_rng():
 return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),np=np.random.get_state(),py=random.getstate())
def restore_rng(q,step):
 states=q.get('rank_rng',[])
 if rank<len(states):
  z=states[rank]
  torch.set_rng_state(z['cpu']);torch.cuda.set_rng_state(z['cuda'])
  np.random.set_state(z['np']);random.setstate(z['py'])
 elif rank==0:
  torch.set_rng_state(q['cpu']);torch.cuda.set_rng_state(q['cuda'])
 else:
  seed=137+step*8+rank
  torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
stop=False
def pause(*a):
 global stop
 stop=True
class BatchOrder(Sampler):
 def __init__(self,n,start):
  self.n=n;self.start=start
 def __iter__(self):
  epoch,skip=divmod(self.start,self.n//256)
  perm=torch.randperm(self.n,generator=torch.Generator().manual_seed(137+epoch))
  return iter(perm[skip*256:self.n//256*256].view(-1,8,32)[:,rank::world,:].reshape(-1).tolist())
def calc(net,criterion,images,y,step):
 x=net.normalize_latents(images[:,None])
 c=cond(net,y)
 t,r,dt,alpha=criterion.sample_traj_params(len(x),step,x.device)
 assert alpha==0 and dt.abs().max()==0
 e=torch.randn_like(x)
 z=criterion.apply_noise(x,t*e,t,net)
 v=criterion._compute_velocity_cfg(e-x,z,t,c,None,net,len(x))
 norms=[]
 raw=lossmod.jvp
 def catch(*a,**kw):
  result=raw(*a,**kw)
  norms.append(result[1].detach().float().square().mean().sqrt())
  return result
 lossmod.jvp=catch
 try:tgt=criterion._compute_mean_velocity_c(z,r,t,v,c,None,net)
 finally:lossmod.jvp=raw
 assert len(norms)==1 and not tgt.requires_grad
 h=t-r
 with torch.no_grad():
  b=r+h*torch.rand_like(t)
  u1=net(z,sigma=t,sigma_next=b,cond=c).float()
  z1=z-(t-b)*u1
  u2=net(z1,sigma=b,sigma_next=r,cond=c).float()
  teacher=(t-b)*u1+(b-r)*u2
 u,_=net(z,sigma=t,sigma_next=r,cond=c,return_extra_output=True)
 u=u.float()
 err=(u-tgt).square().flatten(1).mean(1)
 main=(err/(err.detach()+criterion.cfg.adaptive_loss_weight_eps)).mean()
 active=(h.flatten()>.02)
 bell=((h*u-teacher).square().flatten(1).mean(1)*active).mean()
 aux=bell if step>750 else 0*bell
 total=main+.1*aux
 return total,torch.stack([total.detach(),main.detach(),aux.detach(),.1*aux.detach(),bell.detach(),norms[0],err.detach().mean(),(t==r).float().mean(),active.float().mean(),x.std()])
def train(name,begin,target):
 global stop
 signal.signal(signal.SIGTERM,pause);signal.signal(signal.SIGINT,pause)
 cfg=read(R/'blue-60-20270102/protocol60.json');a=cfg['arms'][name];root=R/name
 assert begin<target<=cfg['end'] and target in cfg['targets']
 assert world==1 and torch.cuda.device_count()==world
 torch.cuda.set_device(rank)
 dist.init_process_group(backend="nccl",timeout=datetime.timedelta(minutes=10))
 assert dist.get_rank()==rank and dist.get_world_size()==world
 local_acc=len(range(rank,8,world))
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 torch.manual_seed(137);random.seed(137);np.random.seed(137)
 net,exp=loadnet()
 assert net.cfg.sampling.sigma_noise==1 and net.cfg.label_dropout==.1 and exp.loss.adaptive_loss_weight_eps==.001
 criterion=loadloss(net,exp,a['p'])
 for b in net.model.blocks:b.attn.fused_attn=False
 net.train();net.autoencoder.eval()
 net.model.requires_grad_(True)
 live=[p for p in net.model.parameters() if p.requires_grad]
 assert sum(p.numel() for p in live)==676735504
 ema=copy.deepcopy(net.model).eval().requires_grad_(False)
 ep=list(ema.parameters())
 optimizer=torch.optim.Adam(live,lr=a['lr'],betas=(.9,.95),eps=1e-8,weight_decay=0)
 cp=root/'latest.pt'
 if begin:
  q=torch.load(cp,weights_only=False,mmap=True,map_location='cpu')
  assert q['step']==begin and q['arm']==name and q['source']==cfg['sha256'] and q['spec']==a
  net.model.load_state_dict(q['model']);ema.load_state_dict(q['ema']);optimizer.load_state_dict(q['opt'])
  assert {int(v['step']) for v in optimizer.state.values()}=={begin}
  saved_window=q.get('training_window',[])
  restore_rng(q,begin)
  del q
 else:raise RuntimeError('resume only')
 data=LMDBLatentsDataset(BASE['data'],flip_prob=.5)
 assert len(data)==1281167 and len(data)//256==5004
 step=last=begin;before=time.monotonic();window=saved_window;reason=''
 def snapshot():
  if shutil.disk_usage(R).free<100*2**30:raise RuntimeError('disk guard')
  states=[None]*world
  dist.all_gather_object(states,save_rng())
  if rank!=0:return
  tmp=root/'latest.part'
  obj=dict(arm=name,step=step,spec=a,source=cfg['sha256'],cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),opt=optimizer.state_dict(),model=net.model.state_dict(),ema=ema.state_dict())
  obj.update(rank_rng=states,world_size=world,training_window=window)
  torch.save(obj,tmp);os.replace(tmp,cp)
  if step==target:
   q=root/('ema-%07d.pt'%step)
   assert not q.exists()
   torch.save({k:obj[k] for k in ['arm','step','spec','source','ema']},tmp);os.replace(tmp,q)
  save(root/'saved.json',dict(step=step,time=time.time(),size=cp.stat().st_size))
  print('saved',name,step,flush=True)
 print('train',name,begin,target,a,'alpha=0',flush=True)
 optimizer.zero_grad(set_to_none=True)
 while step<target and not stop:
  # Restart latents in the same order within an epoch after an evaluation.
  loader=DataLoader(data,sampler=BatchOrder(len(data),step),batch_size=32,num_workers=0,drop_last=True,generator=torch.Generator().manual_seed(137))
  acc=0;stats=None
  for m,y in loader:
   with torch.no_grad():
    x=DiagonalGaussianDistribution(m.cuda()).sample()
    labels=y.cuda().long()
   loss,d=calc(net,criterion,x,labels,step+1)
   (loss/8.).backward()
   stats=d if stats is None else stats+d
   acc+=1
   if acc<local_acc:continue
   reduce_gradients(live)
   dist.all_reduce(stats,op=dist.ReduceOp.SUM)
   flag=torch.tensor([int(stop or (root/'pause.request').exists())],device='cuda')
   dist.all_reduce(flag,op=dist.ReduceOp.MAX)
   stop=bool(flag.item())
   grad=torch.nn.utils.clip_grad_norm_(live,1.,error_if_nonfinite=True).item()
   v=dict(zip(('loss','main_loss','bellman_loss','weighted_bellman_loss','ungated_bellman','jvp_norm','raw_mse','p_observed','eligible','latent_std'),(stats/8).tolist()))
   v['grad_norm']=grad
   assert abs(v['p_observed']-a['p'])<.02 and .5<v['latent_std']<1.6
   assert abs(v['loss']-v['main_loss']-v['weighted_bellman_loss'])<1e-5 and v['ungated_bellman']>0
   if not all(map(math.isfinite,v.values())) or not math.isfinite(grad):
    print('rejected',step+1,v,flush=True);raise FloatingPointError('invalid or extreme before update')
   window=(window+[v])[-10:]
   if len(window)>=5 and sum(t['grad_norm']>=15 and t['jvp_norm']>=15 for t in window[-5:])>=4:print('finite joint_spike',step+1,grad,v['jvp_norm'],flush=True)
   if len(window)>=10 and sum(t['grad_norm']>=30 or t['jvp_norm']>=50 or t['loss']>1.8 for t in window)>=8:print('finite persistent_instability',step+1,grad,v['jvp_norm'],flush=True)
   optimizer.step();optimizer.zero_grad(set_to_none=True)
   with torch.no_grad():torch._foreach_lerp_(ep,live,.0001)
   step+=1;acc=0;stats=None
   if stop:reason=reason or 'request'
   if rank==0 and (step%10==0 or step in (begin+1,751,target) or reason or grad>=15 or v['jvp_norm']>=50):
    now=time.monotonic();speed=(now-before)/(step-last);before=now;last=step
    v.update(step=step,world_size=world,gpus=os.environ['SNAP_GPU_INDICES'],epoch=step/5004,arm=name,time=time.time(),lr=a['lr'],weight=.1,p=a['p'],sec_per_update=speed,eta_training_seconds=(cfg['end']-step)*speed,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    print(json.dumps(v),flush=True)
    with (root/'train_metrics.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    save(root/'train_status.json',v)
   if step%5004==0 or step==target or reason or step==1:
    snapshot()
    dist.barrier()
   if reason:raise RuntimeError(reason)
   if step==target:break
 dist.destroy_process_group()
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
