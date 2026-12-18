"""One fixed checkpoint and one paired seed. Never overwrite any original FID."""
import sys, os, time, math, json
from pathlib import Path
from readout_plan import P, B, X, A, read, save, safe112, baseline
import torch
import numpy as np
from sit import SiT_models
from evaluate_paired_multinfe import extract_state_dict,load_fid_statistics
from diffusers.models import AutoencoderKL
from torch_fidelity.metric_fid import fid_featuresdict_to_statistics,fid_statistics_to_metric
from torch_fidelity.utils import create_feature_extractor
from bellman_sampler import sample
import bellman_readout as br

plan=read(P/'plan.json')
case,seed=sys.argv[1],int(sys.argv[2])
cfg=next(c for c in plan['cases'] if c['name']==case)
assert seed in plan['seeds']
grid=cfg['grid']
site=plan['site']
is_b=cfg['size']=='b'
count=cfg['samples']
status=P/'logs'/f'{case}-status.json'
folder=P/'results'/case
protocol=read((B if site==112 else A if is_b else X)/'protocol.json')

def progress(stage,done=0):
    save(status,dict(case=case,seed=seed,pid=os.getpid(),phase=stage,done=done,updated=time.time()))
    if site==112 and not safe112(115):
        print('yielding to training evaluation')
        sys.exit(75)

def build():
    checkpoint=Path(cfg['checkpoint'])
    payload=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
    a=payload['args']
    source=protocol if is_b else protocol[cfg['size']]
    assert payload['source_checkpoint_sha256']==source['source_sha256' if is_b else 'sha256']
    assert a['parameterization']==('velocity' if '_vt' in case else 'state')
    assert a['seed']==137 and a['learning_rate']==3e-6 and a['bellman_weight']==cfg['lam']
    assert cfg['step']==payload['steps']
    weights,kind=extract_state_dict(payload)
    assert kind=='ema'
    name='SiT-B/2' if is_b else source['name']
    assert a['model']==name
    kwargs={} if is_b else dict(learn_sigma=cfg['size']=='xl')
    net=SiT_models[name](input_size=32,num_classes=1000,use_cfg=True,fused_attn=False,qk_norm=False,**kwargs)
    net.load_state_dict(weights,strict=True)
    return net.eval().requires_grad_(False).cuda()

def bound(net,y,calls=None):
    def F(z,t,r):
        if calls is not None:calls.append((t,r))
        a=z.new_full((len(z),),t)
        b=z.new_full((len(z),),r)
        h=t-r if is_b else float(np.float32(t)-np.float32(r))
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=is_b):
            return z-h*net(z,b,a,y=y)
    return F

def draw(net):
    rng=torch.Generator(device='cuda').manual_seed(plan['fit_seed'])
    for i in range(0,plan['fit_samples'],32):
        if i%256==0:progress('calibrating',i)
        z=torch.randn(32,4,32,32,device='cuda',generator=rng)
        y=torch.randint(0,1000,(32,),device='cuda',generator=rng)
        yield z,bound(net,y)

def check(net,q):
    rng=torch.Generator(device='cuda').manual_seed(417727)
    z=torch.randn(16,4,32,32,device='cuda',generator=rng)
    y=torch.randint(0,1000,(16,),device='cuda',generator=rng)
    if is_b:
        expected=z
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for t,r in zip(grid,grid[1:]):
                expected=expected-(t-r)*net(expected,z.new_full((16,),r),z.new_full((16,),t),y=y)
    elif grid in ([1.,0.],[1.,.5,0.]):
        from meanflow_sampler import meanflow_sampler
        expected=meanflow_sampler(model=net,latents=z,y=y,cfg_scale=1.,num_steps=len(grid)-1)
    else:
        expected=z
        times=torch.tensor(grid,device=z.device,dtype=torch.float32)
        for t,r in zip(times,times[1:]):
            expected=expected-(t-r)*net(expected,r.expand(len(z)).contiguous(),t.expand(len(z)).contiguous(),y=y)
    calls=[]
    orig=sample(bound(net,y,calls),z,grid)
    assert torch.equal(expected,orig) and calls==list(zip(grid,grid[1:]))
    calls.clear()
    changed=sample(bound(net,y,calls),z,grid,readout=q)
    assert torch.isfinite(changed).all() and calls==list(zip(grid,grid[1:]))
    print('PASS exact off and NFE',len(calls),'MSE change',float((orig-changed).square().mean()))

def score(net,vae,inc,ref,q):
    phase='corrected' if q else 'base'
    progress(phase)
    start=time.time()
    if is_b:
        features=[]
        rng=torch.Generator(device='cuda').manual_seed(seed*1_000_003)
        for i in range(0,count,64):
            if i%1600==0:progress(phase,i)
            w=min(64,count-i)
            z=torch.randn(w,4,32,32,device='cuda',generator=rng)
            y=torch.randint(0,1000,(w,),device='cuda',generator=rng)
            out=sample(bound(net,y),z,grid,readout=q)
            img=(((vae.decode(out.float()/.18125).sample+1)/2).clamp(0,1)*255).to(torch.uint8)
            features.append(inc(img)[0].cpu())
        feats=torch.cat(features)
    else:
        scale=torch.tensor([.18125]*4,device='cuda').view(1,4,1,1)
        feats=torch.empty(49,128,8,2048)
        for rank in range(8):
            torch.manual_seed(seed*8+rank)
            for group in range(49):
                if group%8==0:progress(phase,(rank*49+group)*128)
                z=torch.randn(128,4,32,32,device='cuda')
                y=torch.randint(0,1000,(128,),device='cuda')
                out=sample(bound(net,y),z,grid,readout=q)
                img=vae.decode(out.float()/scale).sample
                pix=torch.clamp(255.*((img+1)/2.),0,255).permute(0,2,3,1).to('cpu',dtype=torch.uint8).contiguous()
                chunks=pix.permute(0,3,1,2).contiguous().split(64)
                feats[group,:,rank].copy_(torch.cat([inc(c.cuda())[0].cpu() for c in chunks]))
                del img,out,pix
        feats=feats.reshape(count,2048)
    assert feats.shape==(count,2048)
    generated=fid_featuresdict_to_statistics({'2048':feats},'2048')
    generated={k:np.asarray(v,dtype=np.float64) for k,v in generated.items()}
    value=float(fid_statistics_to_metric(generated,ref,False)['frechet_inception_distance'])
    assert math.isfinite(value) and value>0
    print(phase,seed,count,value,'seconds',round(time.time()-start,1))
    return value

@torch.inference_mode()
def run():
    progress('loading')
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    digest=br.digest(cfg['checkpoint'])
    context=digest,grid,cfg['protocol']
    folder.mkdir(parents=True,exist_ok=True)
    net=build()
    fitpath=P/'fits'/(case+'.json')
    if not fitpath.exists():
        fitted=br.fit(draw(net),*context,ridge=plan['ridge'],alpha=plan['alpha'])
        assert fitted['samples']==plan['fit_samples']
        save(fitpath,fitted)
    fitted=read(fitpath)
    q=br.trial(fitted,*context,'cuda')
    check(net,q)
    vae=AutoencoderKL.from_pretrained(protocol['vae'],local_files_only=True).cuda().eval()
    inc=create_feature_extractor('inception-v3-compat',['2048'],cuda=True,verbose=False).eval()
    ref=load_fid_statistics(protocol['fid_stats'])
    rec=dict(case=case,seed=seed,grid=grid,samples=count,fit_hash=br.fingerprint(fitted),
             nfe=len(grid)-1,step=cfg['step'],checkpoint_sha256=digest,protocol=cfg['protocol'])
    partial=folder/f'base-{seed}.json'
    if seed==0:
        base=baseline(cfg)
    elif partial.exists():
        cached=read(partial)
        assert all(cached[k]==v for k,v in rec.items())
        base=cached['base']
    else:
        base=score(net,vae,inc,ref,None)
        save(partial,dict(**rec,base=base))
    corrected=score(net,vae,inc,ref,q)
    save(folder/f'pair-{seed}.json',dict(**rec,base=base,corrected=corrected,
          delta=corrected-base,base_reused=seed==0,updated=time.time()))
    print('PAIRED',case,seed,base,corrected,corrected-base)
    progress('paired',count)
if __name__=='__main__':run()
