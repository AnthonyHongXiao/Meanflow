"""Paired nonlinear noise responses, approximate top singular value and stable rank.
Match the 32 input samples and first directions of diagnostics.py. No state is saved.
"""
from pathlib import Path
import sys,os,time,json,subprocess,argparse
from queue_je import load

def log(*items):
    print(time.strftime("%FT%TZ",time.gmtime()),*items,flush=True)

def dot(a,b):
    return (a.double()*b.double()).flatten(1).sum(1)

def normalize(x):
    return x/dot(x,x).sqrt().to(x.dtype)[:,None,None,None]

def power(f,x,v):
    leaf=x.detach().requires_grad_(True)
    y=f(leaf)
    prev=None
    for i in range(10):
        v=normalize(v)
        with torch.no_grad():
            _,out=torch.func.jvp(f,(x,),(v,))
        jt=torch.autograd.grad(y,leaf,out,retain_graph=(i!=9))[0]
        gain2=dot(out,out)
        torch.testing.assert_close(dot(v,jt),gain2,rtol=3e-4,atol=.0001)
        if i==7:
            prev=gain2.sqrt()
        v=jt
    sigma=gain2.sqrt()
    return dict(sigma=sigma.cpu(),relative_gain=(sigma/prev-1).cpu())

def measure(key,folder,device):
    a,b,h=diag.WINDOWS[key]
    out=folder/"checks"/f"{key}-spectrum.json"
    if out.exists():
        return
    src=load(folder/"checks"/f"{key}-geometry.json")
    assert src["samples"]==32 and src["seed"]==800124
    z,y,v=diag.inputs(32,800124)
    store={}
    t=time.monotonic()
    for arm,step in zip("AB",[a,b]):
        net,sha=run_pair._load(folder/f"{key}-{step*1000}-ema.pt",key.upper(),device)
        assert sha==src["sha256"][arm]
        chunks=[]
        for i in range(0,len(z),4):
            labels=y[i:i+4]
            edge=run_pair.native_edge(lambda x,r,t:net(x,r,t,y=labels))
            jet=run_pair.observe(edge,z[i:i+4],h,sample_ids=range(i,i+4),seed=800077,probes=8)
            obs={}
            for mode,f in [("one",lambda x:edge(x,1.,0.)),("two",lambda x:edge(edge(x,1.,h),h,0.))]:
                d=power(f,z[i:i+4],v[i:i+4])
                d["stable_rank"]=jet["je_"+mode]*4096/d["sigma"].square()
                d["je"]=jet["je_"+mode]
                obs.update({mode+"_"+k:val for k,val in d.items()})
            chunks.append(obs)
        store[arm]=diag.combine(chunks)
        log("DONE",key,arm)
        del net
    store["B-A"]={k:val-store["A"][k] for k,val in store["B"].items()}
    result={k:src[k] for k in ("model","steps","seed","samples","sha256","h","precision")}
    result.update(power_iters=10,probes=8,probe_seed=800077,seconds=time.monotonic()-t,
                  d=4096,batch=4,relative_gain="norm at iteration 10 divided by iteration 8 minus 1",
                  results={a:{k:diag.summary(x) for k,x in rows.items()} for a,rows in store.items()})
    with out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    sys.path.insert(0,str(root/"reproduction"/"je_followup"))
    def smi(query):
        return subprocess.check_output(["nvidia-smi","-i",str(args.gpu),query,
                                       "--format=csv,noheader,nounits"],text=True).strip()
    os.environ["CUDA_VISIBLE_DEVICES"]=smi("--query-gpu=uuid")
    import torch,run_pair,diagnostics as diag
    diag.torch=torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    log("waiting")
    until=time.monotonic()+1500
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
        time.sleep(2)
    else:
        raise TimeoutError("No free slot")
    for key in ("xl","l","b"):
        if (root/"cancel").exists():
            break
        log("START",key)
        measure(key,root,"cuda")
    log("finished")
