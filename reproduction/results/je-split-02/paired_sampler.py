"""Frozen schedule checks on the earlier velocity 6K EMA and L release.
Requires a trusted original B checkpoint matching the pilot SHA. No latent dumps.
One process per GPU. Run --mode fit, review the locked schedule, then --mode score.
"""
import argparse, hashlib, time, json, os, sys, subprocess
from pathlib import Path
from queue_je import claim,load
from types import SimpleNamespace

def log(*args):
    print(time.strftime("%FT%TZ",time.gmtime()),*args,flush=True)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def save(path,data):
    assert not path.exists()
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    partial.replace(path)

def model(size):
    net = run_pair._make_sit(size).eval().requires_grad_(False)
    if size=="B":
        assert digest(args.old)==plan["B"]["sha256"]
        raw = torch.load(args.old,map_location="cpu",mmap=True,weights_only=False)
        assert raw["steps"]==6000 and raw["source_checkpoint_sha256"]==plan["B"]["release"]
    else:
        f = root/"l-0-ema.pt"
        meta = load(f.with_suffix(".json"))
        assert meta["source_sha256"]==plan["L"]["sha256"] and digest(f)==meta["ema_sha256"]
        raw = torch.load(f,map_location="cpu",mmap=True,weights_only=True)
    net.load_state_dict(raw["ema"],strict=True)
    return net.float().cuda()

def fit(vae,net):
    from diffusers.models.attention_processor import AttnProcessor
    from imagenet.dataset import LMDBLatentsDataset
    from pilot.feature_step import distribution_step
    from pilot.propagation import two_step
    vae.set_attn_processor(AttnProcessor())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = plan["development"]
    g = torch.Generator().manual_seed(cfg["seed"])
    dataset = LMDBLatentsDataset(str(args.data),flip_prob=0.)
    ids = torch.randperm(len(dataset),generator=g)[:cfg["count"]].tolist()
    z = torch.randn(len(ids),4,32,32,generator=g)
    y = torch.randint(1000,(len(ids),),generator=g)
    def feats(latent):
        rgb = vae.decode(latent/.18125).sample
        return torch.nn.functional.avg_pool2d(rgb,32,32).flatten(1)
    real,generated,deriv = [],[],[]
    h = z.new_tensor(.5).cuda()
    batch = cfg["batch"]
    t0 = time.monotonic()
    for i in range(0,len(ids),batch):
        # Posterior means in the unscaled training VAE coordinates.
        code = torch.stack([dataset[idx][0] for idx in ids[i:i+batch]])
        assert code.shape[1:]==(8,32,32)
        real.append(feats(code[:,:4].cuda()*.18125).cpu().double())
        a,b = z[i:i+batch].cuda(),y[i:i+batch].cuda()
        def pipeline(t):
            return feats(two_step(net,a,b,t))
        f,tan = torch.func.jvp(pipeline,(h,),(torch.ones_like(h),))
        if i==0:
            errors = {}
            for eps in cfg["fd_eps"]:
                diff = (pipeline(h+eps)-pipeline(h-eps))/(2*eps)
                errors[str(eps)] = dict(relative=float((diff-tan).norm()/tan.norm()),
                                        cosine=float(torch.nn.functional.cosine_similarity(
                                          diff.flatten(),tan.flatten(),dim=0)))
            log("JVP checks",errors)
        generated.append(f.cpu().double())
        deriv.append(tan.cpu().double())
    data = torch.cat(real).numpy()
    locked = distribution_step(torch.cat(generated).numpy(),torch.cat(deriv).numpy(),
                               data.mean(0),np.cov(data,rowvar=False))
    assert locked["denominator"]>1.e-10 and .05<locked["h"]<.95
    check = min(u["relative"] for u in errors.values())<.12
    return dict(**locked,finite_difference=errors,passed_fd=check,seconds=time.monotonic()-t0,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,reference="training LMDB posterior means",
                generated_jvps=len(ids),reference_decodes=len(ids),fd_extra_samples=batch*2*len(errors),
                utc=time.strftime("%FT%TZ",time.gmtime()))

def score(net,vae,inc,ref,h,seed):
    from torch_fidelity.metric_fid import fid_featuresdict_to_statistics, fid_statistics_to_metric
    batch = plan["eval"]["batch"]
    rng = torch.Generator(device="cuda").manual_seed(seed*1_000_003)
    features = []
    grid = torch.tensor([1.,h,0.],device="cuda")
    begin = time.monotonic()
    with torch.inference_mode():
        for i in range(0,plan["eval"]["count"],batch):
            z = torch.randn(batch,4,32,32,device="cuda",generator=rng)
            y = torch.randint(1000,(batch,),device="cuda",generator=rng)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                for t,r in zip(grid,grid[1:]):
                    z = z-(t-r)*net(z,r.expand(batch),t.expand(batch),y=y).float()
            pixels = (((vae.decode(z/.18125).sample+1)/2).clamp_(0,1)*255).to(torch.uint8)
            features.append(inc(pixels)[0].cpu())
        stats = fid_featuresdict_to_statistics({"2048":torch.cat(features)},"2048")
        stats = {k:np.asarray(stats[k],dtype=np.float64) for k in ("mu","sigma")}
        fid = float(fid_statistics_to_metric(stats,ref,False)["frechet_inception_distance"])
        assert 0<fid<np.inf
    return dict(fid=fid,seconds=time.monotonic()-begin,peak_mib=torch.cuda.max_memory_allocated()/2**20)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for key in ("root","old","vae","data","ref"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--mode",choices=["fit","score","legacy"],required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    def smi(query):
        return subprocess.check_output(["nvidia-smi","-i",str(args.gpu),query,
                                       "--format=csv,noheader,nounits"],text=True).strip()
    os.environ["CUDA_VISIBLE_DEVICES"] = smi("--query-gpu=uuid")
    sys.path[:0] = [str(root/"reproduction"/"je_followup"),str(root/"reproduction")]
    import torch,numpy as np,run_pair
    from diffusers import AutoencoderKL
    from torch_fidelity.utils import create_feature_extractor
    plan = load(root/"pilot_plan.json")
    dest = root/"sampler"
    dest.mkdir(exist_ok=True)
    log("waiting",args.mode)
    until = time.monotonic()+7200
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
    vae = AutoencoderKL.from_pretrained(args.vae,local_files_only=True).float().cuda().eval().requires_grad_(False)
    if args.mode=="fit":
        with torch.no_grad():
            result = fit(vae,model("B"))
            log("frozen",result)
            save(dest/"schedule.json",dict(plan=plan,development=result))
        sys.exit()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    inc = create_feature_extractor("inception-v3-compat",["2048"],cuda=True,verbose=False).eval()
    assert digest(args.ref).startswith("374aa549982adbfd")
    with np.load(args.ref) as d:
        ref = {k:np.asarray(d[k],dtype=np.float64) for k in ("mu","sigma")}
    jobs = []
    if args.mode=="legacy":
        for sz in ("B","L"):
            for name,h in plan[sz]["test"].items():
                jobs.append((sz,name,h))
    else:
        locked = load(dest/"schedule.json")
        assert locked["plan"]==plan and locked["development"]["passed_fd"]
        jobs.append(("B","feature_step",locked["development"]["h"]))
    nets = {}
    for sz,method,h in jobs:
        for seed in plan["eval"]["seeds"]:
            path = dest/f"{sz}-{method}-{seed}.json"
            with claim(root/(path.stem+".lock")) as ok:
                if not ok or path.exists():
                    continue
                if (root/"cancel").exists():
                    sys.exit()
                if sz not in nets:
                    nets[sz] = model(sz)
                log("START",path.stem)
                torch.cuda.reset_peak_memory_stats()
                row = score(nets[sz],vae,inc,ref,h,seed)
                save(path,dict(model=sz,method=method,h=h,seed=seed,sha256=plan[sz]["sha256"],
                               **row,**plan["eval"]))
                log("DONE",path.stem,row)
    log("finished")
