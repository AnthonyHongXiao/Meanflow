"""Additional paired diagnostics for JE-SPLIT-02. Run from the exported EMA staging tree.
Requires queue_je.py and the reproduction sources. One worker per assigned device.
Only aggregates are written. Set --vae to a local sd-vae-ft-ema snapshot for readouts.
"""
import argparse, gc, json, os, sys, time, subprocess
from pathlib import Path
from types import SimpleNamespace
from queue_je import claim, load

WINDOWS = {"xl": (9, 24, .68), "l": (6, 12, .25), "b": (6, 24, .36)}

def log(*x):
    print(time.strftime("%FT%TZ",time.gmtime()), *x, flush=True)

def summary(x):
    x = x.detach().cpu().double()
    assert x.isfinite().all()
    return dict(mean=x.mean().item(), se=(x.std()/len(x)**.5).item(), median=x.quantile(.5).item(),
                p90=x.quantile(.9).item())

def combine(parts):
    return {key:torch.cat([part[key] for part in parts]) for key in parts[0]}

def inputs(count, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(count,4,32,32,generator=rng)
    y = torch.randint(1000,(count,),generator=rng)
    v = torch.empty_like(z).bernoulli_(.5,generator=rng).mul_(2).sub_(1)
    return z.cuda(), y.cuda(), v.cuda()

def directions(net, z, y, v, h):
    """One common noise direction. Preserve the tangent of the first state in the second hop."""
    fwd = torch.autograd.forward_ad
    records = {}
    edge = run_pair.native_edge(lambda a,b,c:net(a,b,c,y=y))
    def norm(x):
        _, tangent = fwd.unpack_dual(x)
        return tangent.flatten(1).norm(dim=1)/x[0].numel()**.5
    def capture(module, args, result):
        path.append(norm(result))
    hooks = [m.register_forward_hook(capture) for m in (net.x_embedder,*net.blocks)]
    try:
        with torch.no_grad(), fwd.dual_level():
            noise = fwd.make_dual(z,v)
            middle = None
            for label,t,r in (("direct",1.,0.),("first",1.,h),("second",h,0.)):
                state = middle if label=="second" else noise
                path = [norm(state)]
                out = edge(state,t,r)
                path.append(norm(out))
                if label=="first":
                    middle = out
                assert len(path)==len(net.blocks)+3
                for i,n in enumerate(path):
                    tag = ["input","embed"][i] if i<2 else ("output" if i==len(path)-1 else str(i-1))
                    depth = max(0,min(i-1,len(net.blocks)))/len(net.blocks)
                    records[label,tag,depth,"rms"] = n.cpu().double()
                    if i>0:
                        records[label,tag,depth,"gain"] = (n/path[i-1]).cpu().double()
    finally:
        for hook in hooks:
            hook.remove()
    return records

def propagation(net,z,y,h,n):
    """Two exact subgrids, joined at h. Compare with n native hops from the same EMA."""
    edge = run_pair.native_edge(lambda a,b,c:net(a,b,c,y=y))
    def dot(x,y):
        return (x.double()*y.double()).flatten(1).mean(1).cpu()
    with torch.no_grad():
        first = edge(z,1.,h)
        second = edge(first,h,0.)
        direct = edge(z,1.,0.)
        k = max(1,min(n-1,round(n*(1-h))))
        grid = [1-i*(1-h)/k for i in range(k)]+[h*(n-i)/(n-k) for i in range(k,n+1)]
        grid[k] = h
        ref = z
        for i in range(n):
            ref = edge(ref,grid[i],grid[i+1])
            if i+1==k:
                mid = ref
        ideal = edge(mid,h,0.)
        e,p,b = first-mid, second-ideal, ideal-ref
        d,q = direct-ref, second-ref
        result = dict(local=dot(e,e),p2=dot(p,p),b2=dot(b,b),cross=2*dot(p,b),
                      total=dot(q,q),direct=dot(d,d),delta=dot(q,q)-dot(d,d),
                      mid_rms=dot(first,first).sqrt())
        torch.testing.assert_close(result["total"],result["p2"]+result["b2"]+result["cross"],
                                   rtol=1.e-6,atol=1.e-8)
        return {(h,n,k,m):v for m,v in result.items()}

def geometry(nets,h):
    z,y,v = inputs(32,800124)
    result = dict(samples=32,seed=800124,direction="one Rademacher input direction per sample",
                  precision="fp32",h=h)
    for mode in ["direction","propagation"]:
        arms = {}
        for key,net in nets.items():
            if mode=="direction":
                parts = [directions(net,a,b,c,h) for a,b,c in zip(z.split(4),y.split(4),v.split(4))]
            else:
                parts = []
                for a,b in zip(z.split(8),y.split(8)):
                    rows = {}
                    for split in (.5,h):
                        for n in (16,32):
                            rows.update(propagation(net,a,b,split,n))
                    parts.append(rows)
            arms[key] = combine(parts)
        arms["B-A"] = {k:b-arms["A"][k] for k,b in arms["B"].items()}
        names = ["path","layer","depth","stat"] if mode=="direction" else ["split","grid","first_steps","stat"]
        result[mode] = [dict(arm=a,**dict(zip(names,k)),**summary(x)) for a,part in arms.items()
                        for k,x in part.items()]
    return result

def readouts(nets,h,vae_path):
    from diffusers import AutoencoderKL
    from torch_fidelity.utils import create_feature_extractor
    from torch_fidelity.feature_extractor_inceptionv3 import interpolate_bilinear_2d_like_tensorflow1x
    vae = AutoencoderKL.from_pretrained(vae_path,local_files_only=True).cuda().float().eval().requires_grad_(False)
    inc = create_feature_extractor("inception-v3-compat",["2048"],cuda=True,verbose=False).eval().requires_grad_(False)
    layers = ("Conv2d_1a_3x3 Conv2d_2a_3x3 Conv2d_2b_3x3 MaxPool_1 Conv2d_3b_1x1 Conv2d_4a_3x3 "
              "MaxPool_2 Mixed_5b Mixed_5c Mixed_5d Mixed_6a Mixed_6b Mixed_6c Mixed_6d Mixed_6e "
              "Mixed_7a Mixed_7b Mixed_7c AvgPool").split()
    def feature(x):
        a = interpolate_bilinear_2d_like_tensorflow1x(x,size=(299,299),align_corners=False)
        a = (a-128)/128
        for name in layers:
            a = getattr(inc,name)(a)
        return a.flatten(1)
    with torch.no_grad():
        test = torch.arange(3*256*256,device="cuda").view(1,3,256,256).to(torch.uint8)
        err = (feature(test.float())-inc(test)[0]).abs().max().item()
        assert err < 1.e-5
    z,y,_ = inputs(32,800125)
    result = dict(samples=32,seed=800125,h=h,probe_seed=800075,probes=8,precision="fp32",
                  vae="sd-vae-ft-ema",scale=.18125,dimensions={"pixel":196608,"feature":2048},
                  pixel="clamp decoded RGB to [-1,1]",feature="continuous inception-v3-compat 2048, no rounding",
                  integer_input_parity_max_abs=err)
    for kind in ("pixel","feature"):
        scores = {}
        for key,net in nets.items():
            parts = []
            for start in range(0,len(z),2):
                labels = y[start:start+2]
                edge = run_pair.native_edge(lambda a,b,c:net(a,b,c,y=labels))
                moments = []
                def decode(x):
                    raw = vae.decode(x/.18125).sample
                    xi = raw.clamp(-1,1)
                    out = xi if kind=="pixel" else feature((xi+1)*127.5)
                    moments.append(dict(saturated=(raw.detach().abs()>=1).float().flatten(1).mean(1).cpu(),
                                        level=out.detach().flatten(1).mean(1).cpu(),
                                        variance=out.detach().flatten(1).var(1).cpu()))
                    return out
                obs = run_pair.observe(edge,z[start:start+2],h,sample_ids=range(start,start+2),
                                       seed=800075,probes=8,readout=decode)
                obs["gap"] = obs["je_two"]-obs["je_one"]
                torch.testing.assert_close(obs["gap"],obs["je_residual"]+obs["cross"],rtol=1e-8,atol=1e-8)
                for label,m in zip(["one","two"],moments):
                    obs.update({label+"_"+k:x.double() for k,x in m.items()})
                parts.append(obs)
            scores[key] = combine(parts)
        scores["B-A"] = {k:v-scores["A"][k] for k,v in scores["B"].items()}
        result[kind+"_stats"] = {arm:{k:summary(v) for k,v in item.items()} for arm,item in scores.items()}
    return result

def execute(args, mode, model):
    root = args.root
    a,b,h = WINDOWS[model]
    target = root/"checks"/f"{model}-{mode}.json"
    if target.exists():
        return
    with claim(root/(target.stem+".lock")) as ok:
        if not ok or target.exists():
            return
        log("START",target.stem)
        t0 = time.monotonic()
        files = [root/f"{model}-{k*1000}-ema.pt" for k in (a,b)]
        raw = load(root/"measurements"/f"{model}-{a}-{b}-h{round(100*h):03d}.json")
        torch.cuda.reset_peak_memory_stats()
        if mode=="confirm":
            p = SimpleNamespace(model=model.upper(),early=files[0],late=files[1],h=h,
                samples=1024,probes=8,batch=args.batch,seed=800123,probe_seed=800076,
                device="cuda",cross_hop=False)
            for n in (args.batch,8,4):
                p.batch = n
                try:
                    result = run_pair.run(p)
                    break
                except torch.cuda.OutOfMemoryError:
                    if n==4:
                        raise
                gc.collect()
                torch.cuda.empty_cache()
            assert result["sha256"]==raw["sha256"]
            result["phase"] = "confirmation"
        else:
            nets = {}
            for key,f in zip("AB",files):
                nets[key],digest = run_pair._load(f,model.upper(),"cuda")
                assert digest==raw["sha256"][key]
            result = geometry(nets,h) if mode=="geometry" else readouts(nets,h,args.vae)
        result.update({k:raw[k] for k in ("model","steps","sha256","recipe")})
        result.update(seconds=time.monotonic()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        tmp=target.with_suffix(".partial")
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        tmp.replace(target)
        log("DONE",target.stem,round(result["seconds"],2))

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--vae",type=Path)
    parser.add_argument("--only",choices=["geometry","confirm","readout"])
    args = parser.parse_args()
    root = args.root.resolve()
    args.root = root
    (root/"checks").mkdir(exist_ok=True)
    sys.path.insert(0,str(root/"reproduction"/"je_followup"))
    def smi(query):
        return subprocess.check_output(["nvidia-smi","-i",str(args.gpu),query,
                                        "--format=csv,noheader,nounits"],text=True).strip()
    os.environ["CUDA_VISIBLE_DEVICES"] = smi("--query-gpu=uuid")
    import torch, run_pair
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    log("waiting for previous jobs")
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
        time.sleep(1.8)
    else:
        raise TimeoutError("No free slot")
    queue = [("geometry","xl"),("confirm","xl"),("geometry","l"),("geometry","b"),
             ("readout","xl"),("confirm","l"),("confirm","b")]
    for mode,sz in queue:
        if (root/"cancel").exists():
            break
        if (args.only and mode!=args.only) or (mode=="readout" and not args.vae):
            continue
        try:
            execute(args,mode,sz)
        except Exception:
            import traceback
            traceback.print_exc()
            log("FAILED",mode,sz)
        gc.collect()
        torch.cuda.empty_cache()
    log("finished")
