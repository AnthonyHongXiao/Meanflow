"""Independent XL/2 FID decomposition on matched seeds. Only score summaries survive."""
from pathlib import Path
import argparse, hashlib, sys, subprocess, time, os, json
from queue_je import load

def log(*args):
    print(time.strftime("%FT%TZ",time.gmtime()),*args,flush=True)

def compute(features,ref):
    from torch_fidelity.metric_fid import fid_featuresdict_to_statistics, fid_statistics_to_metric
    stats = fid_featuresdict_to_statistics({"2048":features},"2048")
    stats = {k:np.asarray(stats[k],dtype=np.float64) for k in ("mu","sigma")}
    f = float(fid_statistics_to_metric(stats,ref,False)["frechet_inception_distance"])
    trace = float(np.trace(stats["sigma"]))
    ref_trace = float(np.trace(ref["sigma"]))
    mean = float(np.sum((stats["mu"]-ref["mu"])**2))
    scale = float((trace**.5-ref_trace**.5)**2)
    orientation = f-mean-scale
    assert f>0 and orientation>=-1e-7
    return dict(fid=f,mean=mean,scale=scale,shape=orientation,
                trace=trace,reference_trace=ref_trace)

def evaluate(args,root):
    from torch_fidelity.utils import create_feature_extractor
    from diffusers import AutoencoderKL
    import run_pair
    with args.ref.open("rb") as f:
        ref_sha=hashlib.file_digest(f,"sha256").hexdigest()
    assert ref_sha.startswith("374aa549982adbfd")
    with np.load(args.ref) as d:
        ref = {k:np.asarray(d[k],dtype=np.float64) for k in ("mu","sigma")}
    vae=AutoencoderKL.from_pretrained(args.vae,local_files_only=True).float().eval().cuda()
    inc=create_feature_extractor("inception-v3-compat",["2048"],cuda=True,verbose=False).eval()
    target=load(root/"measurements"/"xl-9-24-h068.json")
    nets={}
    for arm,step in zip("AB",target["steps"]):
        nets[arm],sha=run_pair._load(root/f"xl-{step}-ema.pt","XL","cuda")
        assert sha==target["sha256"][arm]
    h=target["h"]
    seeds=[800127,800128]
    size=4096
    batch=64
    if args.cross:
        seeds=seeds[:1]
    result=dict(model="XL",cross=args.cross,steps=target["steps"],h=h,sha256=target["sha256"],seeds=seeds,
                n_per_seed=size,batch=batch,precision="FP32 TF32 disabled",scale=.18125,
                eval="inception-v3-compat 2048 ADM, uint8",reference=ref_sha,rows=[])
    start=time.monotonic()
    with torch.inference_mode():
        for key,net in nets.items():
            all_f={2:[]} if args.cross else {1:[],2:[]}
            for seed in seeds:
                rng=torch.Generator("cuda").manual_seed(seed)
                f={n:[] for n in all_f}
                for _ in range(size//batch):
                    z=torch.randn(batch,4,32,32,device="cuda",generator=rng)
                    y=torch.randint(1000,(batch,),device="cuda",generator=rng)
                    edge=run_pair.native_edge(lambda a,b,c:net(a,b,c,y=y))
                    if args.cross:
                        other=nets["B" if key=="A" else "A"]
                        second=run_pair.native_edge(lambda a,b,c:other(a,b,c,y=y))
                        endpoints=[(2,second(edge(z,1.,h),h,0.))]
                    else:
                        endpoints=[(1,edge(z,1.,0.)),(2,edge(edge(z,1.,h),h,0.))]
                    for n,end in endpoints:
                        px=(255*((vae.decode(end/.18125).sample+1)/2)).clamp(0,255).to(torch.uint8)
                        feats=inc(px)[0].cpu()
                        assert torch.isfinite(feats).all()
                        f[n].append(feats)
                for n in f:
                    feat=torch.cat(f[n])
                    all_f[n].append(feat)
                    row=compute(feat,ref)
                    log(key,seed,n,row)
                    result["rows"].append(dict(arm=({"A":"AB","B":"BA"}[key] if args.cross else key),seed=seed,nfe=n,n=size,**row))
            if args.cross:
                continue
            for n,feats in all_f.items():
                row=compute(torch.cat(feats),ref)
                log(key,"pooled",n,row)
                result["rows"].append(dict(arm=key,seed="pooled",nfe=n,n=size*len(seeds),**row))
    result.update(seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    name="xl-moments-cross.json" if args.cross else "xl-moments.json"
    with (root/"checks"/name).open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("root","vae","ref"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--cross",action="store_true",help="Mixed hops on the first prespecified stream")
    args=parser.parse_args()
    root=args.root.resolve()
    sys.path.insert(0,str(root/"reproduction"/"je_followup"))
    def smi(query):
        return subprocess.check_output(["nvidia-smi","-i",str(args.gpu),query,
                                       "--format=csv,noheader,nounits"],text=True).strip()
    os.environ["CUDA_VISIBLE_DEVICES"]=smi("--query-gpu=uuid")
    import torch,numpy as np
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    log("waiting")
    until=time.monotonic()+3600
    while time.monotonic()<until:
        if (root/"cancel").exists():
            sys.exit()
        if int(smi("--query-gpu=memory.used"))<140 and not smi("--query-compute-apps=pid"):
            torch.cuda.init()
            torch.zeros(1,device="cuda")
            if any(int(k)!=os.getpid() for k in smi("--query-compute-apps=pid").splitlines()):
                log("concurrent allocation, yielding")
                sys.exit()
            break
        time.sleep(1.9)
    else:
        raise TimeoutError("No free slot")
    evaluate(args,root)
    log("finished")
