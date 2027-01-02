"""Continue the verified CIFAR-10 IMM or CTM optimizer state, or score its EMA.
The launcher sets the working directory to the original asset directory.
All new artifacts are isolated under the controller's directory.
"""
from pathlib import Path as P
from types import SimpleNamespace as NS
import torch, numpy as np, json,os,time,sys,math,hashlib,yaml,pickle,copy,random,ast,contextlib,io,shutil
from torch import nn
kind,job=sys.argv[1:3]
assert __debug__ and kind in ('ctm','imm') and job in ('verify','train','post','verify_fid')
end=int(sys.argv[3])
assert end in (1500,3000,4500,6000)
dev='cpu' if job.startswith('verify') else 'cuda'
if dev=='cpu':assert not torch.cuda.is_available()
else:assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==P('../gpu.ids').read_text().splitlines()[0]
def sha(p):
 h=hashlib.sha256()
 with P(p).open('rb') as f:
    for data in iter(lambda:f.read(8<<20),b''):h.update(data)
 return h.hexdigest()
def write(p,data):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(data,allow_nan=False,indent=2));t.replace(p)
def get(x):
 return {k:v for k,v in x.items() if k!='class_name'}
root=P(os.environ['D']);u=P(os.environ['U'])
imm=kind=='imm';src=u/'cifar10.pt' if imm else P('model095000.pt')
expected='18eadd856c78d114caa863d2fac65640a8ca4e8168201234cbf9e7d8e94c9316' if imm else '17943d16469e90e94e9df9dc9e28d9a700e7f9d15c7bc90706058dd92d9a0ee1'
assert sha(src)==expected
seed=11;torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
bs,mb=(4096,64) if imm else (528,11)
per_epoch=50000//bs
initial=8*per_epoch
assert initial==(96 if imm else 752)
spec=dict(source=expected,model=kind,train_seed=seed,lr=3e-6,ema=.9999,beta=.1,mask=.02,batch=bs,micro=mb,epochs=8,steps=initial)
run=P(__file__).resolve().parent
folder=run/kind
out=folder/f'step-{end:06d}'
latest=folder/'latest.pt'
start_ckpt=folder/'initial.pt'
assert folder.is_dir() and start_ckpt.is_file()
if job=='post':out.mkdir(exist_ok=True)
if imm:
 from training.preconds import IMMPrecond
 from training.loss import IMMLoss
 from training.augment import AugmentPipe
 from torch_utils import misc
 cfg,ev=[yaml.safe_load((u/'code/configs'/('cifar10'+v+'.yaml')).read_text()) for v in ('','_generate_images')]
 assert cfg['network']==ev['network'] and cfg['training']['batch_size']==bs and cfg['loss']['matrix_size']==4
 m=IMMPrecond(img_resolution=32,img_channels=3,label_dim=0,**get(cfg['network']))
 class CPUReader(pickle.Unpickler):
    def find_class(self,mod,name):
        if mod=='torch.storage' and name=='_load_from_bytes':
            return lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
        return super().find_class(mod,name)
 with src.open('rb') as fp:pk=CPUReader(fp).load()
 print('IMM release keys',list(pk))
 misc.copy_params_and_buffers(pk['ema'],m,require_all=True);del pk
 m=m.to(dev); aug=AugmentPipe(**get(cfg['augment']));native=IMMLoss(**get(cfg['loss']))
 assert (m.T,m.eps,m.temb_type,m.f_type)==(.994,.006,'identity','simple_edm')
 fn=next(t for t in ast.parse((u/'code/generate_images.py').read_text()).body if isinstance(t,ast.FunctionDef) and t.name=='pushforward_generator_fn')
 ns={'torch':torch};exec(compile(ast.Module([fn],[]),'generator','exec'),ns)
 class Capture:
    module=m
    def __call__(self,x,t,s,c,**kw):
        y=m(x,t,s,c,**kw)
        if torch.is_grad_enabled():self.args=x,t,s,c,y,kw
        return y
 capture=Capture()
 def penalty():
    x,t,s,c,y,kw=capture.args;capture.args=None
    assert y.requires_grad and (t>=s).all()
    with torch.no_grad():
        mid=s+torch.rand_like(s)*(t-s)
        kw=dict(kw,force_fp32=True)
        z=m(x,t,mid,c,**kw);z=m(z,mid,s,c,**kw)
    return residual(y,z,t,s)
else:
 import cm.script_util as su,cm.enc_dec_lib as enc,timm
 from cm.sample_util import karras_sample,get_sigmas_karras
 config={}
 for fn in (su.train_defaults,su.model_and_diffusion_defaults,su.cm_train_defaults,su.ctm_train_defaults,su.ctm_eval_defaults,su.ctm_loss_defaults,su.ctm_data_defaults):
    config.update(fn('cifar10'))
 assert sha('config-ctm.txt')=='a0bbcdbfdc8e501234275ac63de2dffa9d5aed31f9d674f6692a81d47af736ca'
 for row in P('config-ctm.txt').read_text().splitlines():
    key,sep,val=row.partition(': ')
    if key in config and sep and val and '/' not in val:
        config[key]=val if isinstance(config[key],str) else yaml.safe_load(val)
 config.update(data_name='cifar10',teacher_model_path='edm-cifar10-32x32-uncond-vp.pkl',use_fp16=False,use_d_fp16=False,save_png=False,large_log=False,use_MPI=False,lr=3e-6)
 a=NS(**config)
 assert a.global_batch_size==bs and not a.class_cond and a.start_ema==.9999 and a.num_heun_step==17 and a.start_scales==18 and a.d_lr==.002
 assert a.gan_training and a.ctm_training and a.diffusion_training and a.loss_norm=='lpips' and a.g_learning_period==2 and a.image_size==32
 m,df=su.create_model_and_diffusion(a)
 data=torch.load(src,map_location='cpu',weights_only=True)
 print('CTM release keys',len(data),list(data)[:3])
 m.load_state_dict(data,strict=True);del data;m=m.to(dev)
 spec.update(teacher='4d5dcc1f1d0d41c8934ad21626eeddbdc0460182becf9fc059a0631b1eedb4da',d_lr=.002,reset_disc=True)
original_spec=spec.copy()
spec.update(epochs=None,steps=6000,continued_from=initial,unit='optimizer_updates')

def load_state(cp, required_step=None):
 q=torch.load(cp,map_location='cpu',weights_only=False)
 step=q['step']
 assert initial<=step<=end and (required_step is None or step==required_step)
 assert q['spec']==(original_spec if step==initial else spec)
 for key in ('model','ema','G','cpu','cuda','numpy','random'):
    assert key in q
 assert q['cpu'].numel()>0 and q['cuda'].numel()>0
 assert set(q['model'])==set(q['ema'])
 for key in (['model','ema'] if imm else ['model','ema','disc']):
    assert all(torch.isfinite(v).all() for v in q[key].values())
 def validate(opt,expected_count,lr):
    assert opt['state'] and opt['param_groups'][0]['lr']==lr
    assert all(int(st['step'])==expected_count and torch.isfinite(st['exp_avg']).all()
               and torch.isfinite(st['exp_avg_sq']).all() for st in opt['state'].values())
 validate(q['G'],step if imm else 72500+(step+1)//2,3e-6)
 if not imm:validate(q['D'],step//2,.002)
 return q

def residual(y,z,t,s):
 assert not z.requires_grad and y.requires_grad and y.shape==z.shape
 mask=(t-s).flatten()>.02
 return ((y-z).float().square().flatten(1).mean(1)*mask.float()).mean(),mask.float().mean()
def sample(n,nfe):
 calls=[];hook=m.register_forward_pre_hook(lambda _,inp:calls.append(len(inp[0])))
 if imm:
    hook.remove();hook=m.model.register_forward_pre_hook(lambda _,inp:calls.append(len(inp[0])))
    z=m.get_init_noise([n,3,32,32],dev)
    opts=({'mid_nt':None} if nfe==1 else {'mid_nt':[1.4]}) if nfe<=2 else dict(discretization='edm',num_steps=nfe)
    x=ns['pushforward_generator_fn'](m,z,None,**opts).float()
 else:
    z=torch.randn(n,3,32,32,device=dev)*a.sigma_max
    with contextlib.redirect_stdout(io.StringIO()):
        x=karras_sample(df,m,z.shape,nfe,clip_denoised=False,model_kwargs={},device=dev,sampler='exact',x_T=z,ctm=True,teacher=False,clip_output=True)
 hook.remove()
 assert calls==[n]*nfe and torch.isfinite(x).all() and x.std()>.01,(calls,nfe,float(x.std()))
 return x
def ctm_train():
 assert sha(a.teacher_model_path)==spec['teacher'] and sha('opt095000.pt')=='1ab9d38f96a1864e18a5136ddb4071309054edcbd7e0472c78635a87b66d8893'
 # Use exactly the verified local feature backbones of the ImageNet CTM port.
 txt=(root/'ctm_native.py').read_text()
 import textwrap
 hook=textwrap.dedent(txt[txt.index('    orig=timm.create_model'):txt.index('    lp=enc.load_feature_extractor')])
 ns=dict(timm=timm,torch=torch,hashlib=hashlib,Path=P,nn=nn,enc=enc,args=a,root=root)
 exec(hook.replace("Path('bb')","(root/'bb')"),ns)
 disc,feat=ns['disc'],ns['feat']
 lp=enc.load_feature_extractor(a,eval=True).requires_grad_(False).eval().to(dev)
 df.feature_extractor=lp;df.discriminator_feature_extractor=feat
 teacher,_=su.create_model_and_diffusion(a,teacher=True)
 df.teacher_model=teacher.to(dev).requires_grad_(False).eval()
 raw=torch.load('opt095000.pt',map_location='cpu',weights_only=True)
 assert raw['param_groups'][0]['betas']==(.9,.999)
 # The original fp16 trainer packs scalar/vector parameters then matrices.
 for index in [0,1]:
    group=[p for p in m.parameters() if p.requires_grad and int(p.ndim>1)==index]
    item=raw['state'][index];assert int(item['step'])==72500
    for key in ['exp_avg','exp_avg_sq']:
        v=item[key].flatten();assert v.numel()==sum(p.numel() for p in group) and torch.isfinite(v).all()
        for p,s in zip(group,v.split([p.numel() for p in group])):
            G.state[p][key]=s.view_as(p).clone().to(dev)
            G.state[p]['step']=item['step'].clone().float()
 assert len(G.state)==sum(p.requires_grad for p in m.parameters())
 print('CTM module initialization complete. Loading continuation states next.')
 class Wrapper(nn.Module):
    def __init__(self,m):super().__init__();self.module=m
    def forward(self,*args,**kw):return self.module(*args,**kw)
 model=Wrapper(m)
 original=df.get_denoised_and_G
 def direct(net,x,t,s=None,**kw):
    out=original(net,x,t,s=s,**kw)
    if net is model and s is not None and torch.is_grad_enabled() and df.pair is None:
        assert kw['ctm'] and (t>=s).all()
        df.pair=x,t,s,out[1],kw
    return out
 df.get_denoised_and_G=direct
 def bell():
    x,t,s,y,kw=df.pair;df.pair=None
    with torch.no_grad():
        mid=s+(t-s)*torch.rand_like(t)
        z=original(model,x,t,s=mid,**kw)[1]
        z=original(model,z,mid,s=s,**kw)[1]
    return residual(y,z,t,s)
 return model,NS(module=disc),torch.optim.RAdam(disc.parameters(),lr=.002,betas=(.5,.9)),bell
def cifar():
 import torchvision
 data=torchvision.datasets.CIFAR10(root=str(P(os.environ['R']).parent/'data/cifar'),train=True,download=False)
 assert data.data.shape==(50000,32,32,3)
 return torch.from_numpy(data.data).permute(0,3,1,2).contiguous()
if job in ('verify','train'):
 m.train()
 G=torch.optim.RAdam(m.parameters(),lr=3e-6,betas=(.9,.999),eps=1e-8,weight_decay=0)
 ema=copy.deepcopy(m).eval().requires_grad_(False)
 if not imm:
    model,D,optD,penalty=ctm_train()
 data=cifar()
 cp=latest if latest.exists() else start_ckpt
 q=load_state(cp)
 start=q['step']
 assert start<end and (imm or start%2==0 or cp==latest)
 for module,key in [(m,'model'),(ema,'ema'),(G,'G')]+([] if imm else [(D.module,'disc'),(optD,'D')]):
    module.load_state_dict(q[key])
    if key in ('model','ema','disc'):
        assert all(torch.equal(v.detach().cpu(),q[key][k]) for k,v in module.state_dict().items())
 assert len(G.state)==len(q['G']['state']) and (imm or len(optD.state)==len(q['D']['state']))
 assert not (run/'hold.request').exists()
 if job=='verify':
    print('CPU restore verified',kind,start,'next',start+1, 'batch',bs,'accumulation',bs//mb)
    sys.exit()
 state_file=folder/'metrics.jsonl'
 history=[] if not state_file.exists() else [json.loads(l)['step'] for l in state_file.read_bytes().splitlines()]
 assert history==list(range(initial+1,start+1)), 'Review history before resuming'
 torch.set_rng_state(q['cpu'])
 torch.cuda.set_rng_state(q['cuda'])
 np.random.set_state(q['numpy'])
 random.setstate(q['random'])
 assert torch.equal(torch.cuda.get_rng_state(),q['cuda']) and torch.equal(torch.get_rng_state(),q['cpu'])
 del q
 print('Restored',kind,'step',start,'target',end,'batch',bs,'accumulation',bs//mb,flush=True)
 for i in range(start,end):
    now=time.time();student=imm or i%2==0
    ep,offset=divmod(i,per_epoch)
    g=torch.Generator().manual_seed(seed+ep)
    ids=torch.randperm(len(data),generator=g)[offset*bs:(offset+1)*bs]
    flip=torch.rand(len(data),generator=g)[offset*bs:(offset+1)*bs]<.5
    xx=data[ids];xx[flip]=xx[flip].flip(-1)
    if not imm:
        D.module.requires_grad_(not student);m.requires_grad_(student)
        h=int(df.get_num_heun_step(num_heun_step=a.num_heun_step))
        hg=int(df.get_num_heun_step(num_heun_step=a.gan_num_heun_step,heun_step_strategy=a.gan_heun_step_strategy)) if a.gan_specific_time else -1
        optD.zero_grad(set_to_none=True)
    G.zero_grad(set_to_none=True);opt=G if student else optD
    n=bs
    sums=torch.zeros(6,device=dev)
    for j in range(0,n,mb):
        x=xx[j:min(j+mb,n)].to(dev,dtype=torch.float32)/127.5-1
        if imm:
            main,info=native(capture,x,None,augment_pipe=aug,device=x.device)
            main=main.mean();b,frac=penalty();gan=dsm=x.new_zeros(())
        else:
            df.pair=None
            vals=df.ctm_losses(95000+i,model,x,model_kwargs={},target_model=ema,discriminator=D,
                         init_step=95000,num_heun_step=h,gan_num_heun_step=hg,diffusion_training_=True,gan_training_=True)
            gan=vals['d_loss'].mean()
            if student:
                main=vals['consistency_loss'].mean();dsm=vals['denoising_loss'].mean()
                b,frac=penalty()
            else:main=dsm=b=frac=x.new_zeros(())
        loss=main+dsm+gan+.1*b
        (loss*(len(x)/n)).backward()
        sums+=torch.stack([loss,main,b,frac,dsm,gan]).detach()*(len(x)/n)
    params=[p for group in opt.param_groups for p in group['params'] if p.grad is not None]
    gn=torch.nn.utils.clip_grad_norm_(params,float('inf'),error_if_nonfinite=True).item()
    assert math.isfinite(gn) and gn>0 and torch.isfinite(sums).all()
    if student:assert sums[2]>0 and 0<sums[3]<=1
    p=max((p for p in params if p.numel()<=1000000),key=lambda p:p.grad.abs().max().item());before=p.detach().clone()
    opt.step();delta=(p.detach()-before).abs().max().item()
    assert delta>0 and math.isfinite(delta)
    if student:
        with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(m.parameters()),.0001)
    rec=dict(step=i+1,seconds=time.time()-now,time=time.time(),grad=gn,delta=delta,student=student,**spec)
    rec.update(dict(zip(['loss','main','bellman','active','dsm','gan'],sums.tolist())))
    rec.update(gpu=0,accumulation=bs//mb,students=i+1 if imm else (i+2)//2,
               discriminators=0 if imm else (i+1)//2)
    print('update',json.dumps(rec,allow_nan=False))
    with state_file.open('a') as f:print(json.dumps(rec,allow_nan=False),file=f)
    stop=(folder/'pause.request').exists() or (run/'hold.request').exists()
    if stop or (i+1)%750==0 or i+1==end:
        assert shutil.disk_usage(folder).free>24*2**30
        q=dict(step=i+1,model=m.state_dict(),ema=ema.state_dict(),G=G.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),random=random.getstate(),spec=spec)
        if not imm:q.update(disc=D.module.state_dict(),D=optD.state_dict())
        tmp=latest.with_suffix('.tmp')
        torch.save(q,tmp)
        tmp.replace(latest)
        del q
        write(folder/'last-save.json',dict(step=i+1,size=latest.stat().st_size,time=time.time()))
        if i+1==end:
            out.mkdir(exist_ok=True)
            assert not (out/'full.pt').exists()
            os.link(latest,out/'full.pt')
    if stop:break
 print('saved',kind,i+1,'paused' if stop else 'milestone')
 sys.exit()

assert job in ('verify_fid','post')
from torch_fidelity.metric_fid import fid_featuresdict_to_statistics,fid_statistics_to_metric
from torch_fidelity.utils import create_feature_extractor
ref=P('cifar10-32x32.npz');refsha=sha(ref)
assert refsha=='4ada108cdfd8e43409ed427f5f76631beac9b9617cdcaf416d41b1e161d85969'
with np.load(ref) as z:stats={k:z[k].astype('float64') for k in ('mu','sigma')}
assert stats['mu'].shape==(2048,) and stats['sigma'].shape==(2048,2048) and np.isfinite(stats['sigma']).all()
step=end if job=='post' else initial
cp=out/'full.pt' if job=='post' else start_ckpt
q=load_state(cp,step)
m.load_state_dict(q['ema'],strict=True)
del q
if job=='post':
    e=out/'end-ema.pt'
    if not e.exists():
        tmp=e.with_suffix('.part');torch.save(dict(step=end,spec=spec,ema=m.state_dict()),tmp);tmp.replace(e)
    old=torch.load(e,map_location='cpu',weights_only=True)
    assert old['step']==step and old['spec']==spec and all(torch.equal(old['ema'][k],v.detach().cpu()) for k,v in m.state_dict().items())
    del old;digest=sha(e)
m.eval().requires_grad_(False)
inc=create_feature_extractor('inception-v3-compat',['2048'],cuda=dev=='cuda',verbose=False).eval()
def grid(n):
 if not imm:return get_sigmas_karras(n+1,.002,80.,7,device='cpu')[:-1].tolist()
 if n<=2:return [m.T]+([float(m.nt_to_t(torch.tensor(1.4)))] if n==2 else [])+[m.eps]
 nt=torch.tensor([m.eps,m.T],dtype=torch.float64)
 lo,hi=m.get_log_nt(nt).exp().tolist()
 return m.nt_to_t((hi**(1/7)+torch.arange(n+1,dtype=torch.float64)/n*(lo**(1/7)-hi**(1/7)))**7).tolist()
@torch.no_grad()
def score(n,count):
 t0=time.time();features=[];torch.manual_seed(67);g=grid(n)
 assert len(g)==n+1 and all(a>b for a,b in zip(g,g[1:]))
 for i in range(0,count,128):
    batch=min(count-i,128)
    x=sample(batch,n)
    pix=((x*127.5+128) if imm else ((x+1)*127.5)).clamp(0,255).to(torch.uint8)
    v=inc(pix)[0].cpu()
    assert v.shape==(batch,2048) and torch.isfinite(v).all()
    features.append(v)
    if i==0 and job!='verify_fid':
        np.savez_compressed(out/f'{job}-nfe{n}-first.npz',images=pix[:16].cpu().numpy())
    if i%6400==0:print(kind,job,n,i+batch,g,flush=True)
 if job=='verify_fid':
    refrow=json.loads((P(kind)/f'post-nfe{n}.json').read_bytes())
    assert refrow['grid']==g and refrow['reference_sha256']==refsha and refrow['seed']==67
    return
 f=fid_featuresdict_to_statistics({'2048':torch.cat(features)},'2048')
 f={k:np.asarray(v,dtype=np.float64) for k,v in f.items()}
 fid=float(fid_statistics_to_metric(f,stats,False)['frechet_inception_distance'])
 assert math.isfinite(fid) and fid>0
 rec=dict(method=kind,step=step,source_sha256=expected,ema_sha256=digest,seed=67,nfe=n,grid=g,samples=count,reference_sha256=refsha,fid=fid,seconds=time.time()-t0,time=time.time(),spec=spec)
 write(out/f'{job}-nfe{n}.json',rec);print(json.dumps(rec))
 if fid>30:raise RuntimeError('review high FID before continuing')
if job=='verify_fid':
 for n in (1,2,4,6):score(n,2)
 print('PASS FID interface, no formal score');sys.exit()
for n in (1,2,4,6):
 p=out/f'{job}-nfe{n}.json'
 if not p.exists():score(n,50000)
 r=json.loads(p.read_text())
 assert (r['nfe'],r['seed'],r['step'],r['samples'],r['reference_sha256'],r['ema_sha256'])==(n,67,step,50000,refsha,digest) and 0<r['fid']<=30
print('complete',kind,job)
