"""Streaming ImageNet FID for a fixed paired path search at one checkpoint."""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch
from diffusers.models import AutoencoderKL
from torch_fidelity.metric_fid import fid_featuresdict_to_statistics, fid_statistics_to_metric
from torch_fidelity.utils import create_feature_extractor

from evaluate_paired_multinfe import extract_state_dict, load_fid_statistics
from sit import SiT_models

ROOT = Path(__file__).resolve().parent
SCREEN_SEED, SCREEN_N = 19, 8192
FINAL_SEED, FINAL_N = 0, 50176
BATCH = 64
ARM, CKPT, STEP = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])


def dump(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True)+"\n")
    os.replace(temporary,path)


def paths(nfe):
    uniform = tuple(1 - i/nfe for i in range(nfe+1))
    if nfe==1:
        return [uniform]
    if nfe==2:
        return [(1.,h,0.) for h in (.15,.20,.25,.30,.36,.40,.45,.50,.55,.60)]
    return [uniform, *((1., *(h*r**i for i in range(nfe-1)), 0.)
                      for h,r in ((.25,.45),(.36,.55),(.60,.62)))]


from meanflow_sampler import meanflow_sampler
from PIL import Image
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from torch_fidelity.datasets import ImagesPathDataset
from torch_fidelity.utils import get_featuresdict_from_dataset
RANKS,PER_RANK,ROUNDS=8,128,49
COUNT=RANKS*PER_RANK*ROUNDS
assert COUNT==50176
def official_grid(n):
    return tuple(torch.linspace(1,0,n+1,dtype=torch.float32).tolist())
def sample(net,z,y,grid):
    n=len(grid)-1
    if all(abs(a-b)<1e-6 for a,b in zip(grid,official_grid(n))):
        return meanflow_sampler(model=net,latents=z,y=y,cfg_scale=1.0,num_steps=n).to(torch.float32)
    times=torch.tensor(grid,dtype=torch.float32,device=z.device)
    for a,b in zip(times,times[1:]):
        t=a.expand(z.size(0)).contiguous()
        r=b.expand(z.size(0)).contiguous()
        z=z-(a-b)*net(z,r,t,y=y)
    return z.float()
def generate_fid(net,vae,inc,reference,grid,seed,count,scratch):
    assert count in (8192,COUNT)
    assert count%(RANKS*PER_RANK)==0
    rounds=count//(RANKS*PER_RANK)
    device=torch.device("cuda:0")
    scale=torch.tensor([.18125]*4).view(1,4,1,1).to(device)
    bias=torch.zeros_like(scale)
    use_png=(not STEP and count==COUNT and len(grid)<=3)
    feats=torch.empty((rounds,PER_RANK,RANKS,2048))
    before=time.monotonic()
    with TemporaryDirectory(prefix='sample-'+ARM+'-',dir=scratch) as tmp, ThreadPoolExecutor(max_workers=6) as writers:
        def save_img(pair):
            i,x=pair
            Image.fromarray(x).save(Path(tmp)/f'{i:06d}.png',compress_level=1)
        futures=[]
        for rank in range(RANKS):
            torch.manual_seed(seed*RANKS+rank)
            for group in range(rounds):
                z=torch.randn(PER_RANK,net.in_channels,32,32,device=device)
                y=torch.randint(0,1000,(PER_RANK,),device=device)
                samples=sample(net,z,y,grid)
                samples=vae.decode((samples-bias)/scale).sample
                pix=torch.clamp(255.*((samples+1)/2.),0,255).permute(0,2,3,1).to("cpu",dtype=torch.uint8).contiguous()
                if use_png:
                    for f in futures:f.result()
                    futures=[writers.submit(save_img,(group*RANKS*PER_RANK+i*RANKS+rank,x)) for i,x in enumerate(pix.numpy())]
                else:
                    chunks=pix.permute(0,3,1,2).contiguous().split(64)
                    feats[group,:,rank].copy_(torch.cat([inc(c.cuda())[0].cpu() for c in chunks]))
                del samples,z,pix
            if count==COUNT:print('rank',rank,'done',ARM,STEP,grid,round(time.monotonic()-before,1),flush=True)
        for f in futures:f.result()
        if use_png:
            images=sorted(Path(tmp).glob('*.png'))
            assert len(images)==COUNT and all(p.name==f'{i:06d}.png' for i,p in enumerate(images))
            features=get_featuresdict_from_dataset(ImagesPathDataset(images),inc,64,True,False,False)['2048']
        else:features=feats.reshape(count,2048)
        assert features.shape==(count,2048)
        stats=fid_featuresdict_to_statistics({"2048":features},"2048")
        stats={k:np.asarray(v,dtype=np.float64) for k,v in stats.items()}
        return float(fid_statistics_to_metric(stats,reference,False)["frechet_inception_distance"])


@torch.inference_mode()
def main():
    protocol=json.loads((ROOT/"protocol.json").read_text())
    device=torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    size=ARM.split("_")[0]
    source=protocol[size]
    model=SiT_models[source["name"]](input_size=32,learn_sigma=(size=="xl"),num_classes=1000,use_cfg=True,
                                fused_attn=False,qk_norm=False).to(device).eval()
    payload=torch.load(CKPT,map_location="cpu",mmap=True,weights_only=False)
    weights,kind=extract_state_dict(payload)
    if STEP:
        assert kind=="ema" and payload["steps"]==STEP and payload["source_checkpoint_sha256"]==source["sha256"]
        assert payload["args"]["model"]==source["name"]
        assert payload["args"]["parameterization"]==("state" if ARM.split("_")[1]=="xt" else "velocity")
    else:
        assert CKPT==Path(source["weights"]) and ARM==size+"_source"
    model.load_state_dict(weights,strict=True)
    del weights,payload
    vae=AutoencoderKL.from_pretrained(protocol["vae"],local_files_only=True).to(device).eval()
    inc=create_feature_extractor("inception-v3-compat",["2048"],cuda=True,verbose=False).eval()
    reference=load_fid_statistics(protocol["fid_stats"])
    out=ROOT/"arms"/ARM/"eval"
    out.mkdir(parents=True,exist_ok=True)
    result=out/f"step-{STEP:07d}.json"
    partial=out/f"progress-{STEP:07d}.json"
    transfer=len(sys.argv)>4 and sys.argv[4]=='confirm-grid'
    if transfer:
        from promotion import BENCH
        assert STEP in (3000,6000) and ARM in [f'{size}_{m}_lr1e-5_w0p3' for m in ('xt','vt')]
        spec=Path(sys.argv[5]).resolve()
        assert spec.parent==BENCH/'transfer' and spec.suffix=='.json'
        req=json.loads(spec.read_text())
        assert req['arm']==ARM and req['step']==STEP
        partial=spec.with_suffix('.pending')
    measured=json.loads(partial.read_text()) if partial.exists() else {}
    started=time.monotonic()

    def score(grid,seed,count):
        key=json.dumps([count,seed,grid])
        if key in measured:
            return measured[key]
        before = time.monotonic()
        fid=generate_fid(model,vae,inc,reference,grid,seed,count,protocol["scratch"])
        assert np.isfinite(fid) and fid>0
        vals={"grid":grid,"seed":seed,"samples":count,"fid":fid,"seconds":time.monotonic()-before}
        measured[key]=vals
        dump(partial, measured)
        print(ARM,STEP,len(grid)-1,seed,count,round(fid,6),round(vals["seconds"],1),grid,flush=True)
        return vals

    if transfer:
        g=req['grid']
        assert len(g)-1==req['nfe'] and g[0]==1 and g[-1]==0 and all(a>b for a,b in zip(g,g[1:]))
        v=score(g,FINAL_SEED,FINAL_N)
        dump(spec.with_suffix('.result.json'),dict(**v,arm=ARM,step=STEP,sha256=source['sha256']))
        partial.unlink(missing_ok=True)
        return
    rows=[]
    if len(sys.argv)>4:
        task=sys.argv[4]
        assert not STEP
        dto=out/f"reference-{task}.json"
        partial=out/f"ref-pending-{task}.json"
        measured=json.loads(partial.read_text()) if partial.exists() else {}
        if task in ("1","2"):
            grid=official_grid(int(task))
            screen=[]
        elif task=="opt":
            screen=[score(g,SCREEN_SEED,SCREEN_N) for g in paths(2)]
            grid=min(screen,key=lambda x:x['fid'])['grid']
            if list(grid)==list(official_grid(2)):
                while not (out/'reference-2.json').exists():time.sleep(10)
                prev=json.loads((out/'reference-2.json').read_text())['selected']
                measured[json.dumps([FINAL_N,FINAL_SEED,grid])]=prev
        else:raise ValueError(task)
        result=score(grid,FINAL_SEED,FINAL_N)
        dump(dto,dict(arm=ARM,task=task,selected=result,screen=screen,sha256=source['sha256'],ranks=8,batch=128,rounds=49,precision='fp32'))
        return
    if STEP:
        ref=json.loads((ROOT/"arms"/(size+"_source")/"eval"/"step-0000000.json").read_text())
        assert ref["sha256"]==source["sha256"]
        frozen={x["nfe"]:x["selected"]["grid"] for x in ref["rows"]}
    for n in (1,2,4,6):
        routes=paths(n)
        screen=[score(g,SCREEN_SEED,SCREEN_N) for g in routes] if n>1 and not STEP else []
        g=frozen[n] if STEP else (min(screen,key=lambda r:r["fid"])["grid"] if screen else routes[0])
        assert len(g)==n+1 and g[0]==1 and g[-1]==0 and all(x>y for x,y in zip(g,g[1:]))
        confirmed=score(g,FINAL_SEED,FINAL_N)
        row={"nfe":n,"screen":screen,"selected":confirmed}
        if n==2:
            row["uniform"]=score(official_grid(2),FINAL_SEED,FINAL_N)
        if STEP and n>1:
            from promotion import approved
            q=approved(size,n,source['sha256'])
            if q:
                row['preferred_method']=q['method']
                row['preferred']=score(q['grid'],FINAL_SEED,FINAL_N)
            else:
                row['preferred_method']='geometric_rollout'
                row['preferred']=confirmed
        rows.append(row)
    dump(result,{"arm":ARM,"step":STEP,"checkpoint":str(CKPT),"rows":rows,"sha256":source["sha256"],
                 "elapsed_seconds":time.monotonic()-started,"scorer":"zhuyu-8x128x49-fp32-adm","policy":"fixed-on-source"})
    partial.unlink(missing_ok=True)

if __name__=="__main__":
    main()
