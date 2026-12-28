"""Run one paired latent JE job at a time per assigned GPU. No training state is changed."""
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
import argparse, fcntl, json, os, sys, time, traceback, subprocess, gc

def load(p):
    return json.loads(p.read_bytes())

@contextmanager
def claim(lock):
    with lock.open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True
        fcntl.flock(f,fcntl.LOCK_UN)

def jobs():
    for size,a,b,h,ctrl in [
        ("xl",9,24,68,False),("l",6,12,25,False),("b",6,24,36,False),
        ("xl",9,24,50,False),("l",6,12,50,False),("b",6,24,50,False),
        ("b",6,24,36,True),("b",6,24,50,True)]:
        yield size,a,b,h,ctrl,size=="xl",0
    for size,a,b,h in [("xl",9,24,68),("l",6,12,25),("b",6,24,36)]:
        yield size,a,b,h,False,False,1
    for size,a,b,h in [("b",0,6,36),("l",0,6,25),("xl",0,9,68),("xl",6,24,68),("l",6,24,25)]:
        yield size,a,b,h,False,False,0

def main(args):
    gpu=args.gpu
    root=Path(args.root).resolve()
    jdir=root/"reproduction"/"je_followup"
    out=root/"measurements"
    out.mkdir(exist_ok=True)
    sys.path.insert(0,str(jdir))
    def smi(options):
        return subprocess.check_output(["nvidia-smi","-i",str(gpu),*options,"--format=csv,noheader,nounits"],text=True).strip()
    os.environ["CUDA_VISIBLE_DEVICES"]=smi(["--query-gpu=uuid"])
    import torch,run_pair
    assert torch.cuda.device_count()==1
    def log(*items):
        print(time.strftime("%FT%TZ",time.gmtime()),gpu,*items,flush=True)
    def execute(spec,smoke=False):
        sz,a,b,h,ctrl,cross,rep=spec
        label=sz+("-control" if ctrl else "")
        stem=("smoke-"+sz) if smoke else (f"{label}-{a}-{b}-h{h:03d}"+("-repeat" if rep else ""))
        target=out/(stem+".json")
        files=[root/f"{label}-{t*1000}-ema.pt" for t in (a,b)]
        info=[load(f.with_suffix(".json")) for f in files]
        for t,m in zip((a,b),info):
            assert m["strict"] and m["step"]==1000*t and m["model"]==sz.upper() and m["one_step_max_error"]<2.e-5
        assert info[0]["source_sha256"]==info[1]["source_sha256"]
        hashes=dict(zip("AB",[m["ema_sha256"] for m in info]))
        run=SimpleNamespace(model=sz.upper(),early=files[0],late=files[1],h=h/100.,
            samples=8 if smoke else 256, batch=1 if smoke else args.batch,seed=800121+rep,
            probe_seed=800073+rep,probes=2 if smoke else 8,device="cuda",cross_hop=cross)
        if target.exists():
            old=load(target)
            assert old["sha256"]==hashes and old["samples"]==run.samples and old["seed"]==run.seed
            return
        with claim(root/(stem+".lock")) as ok:
            if not ok or target.exists(): return
            log("START",stem)
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            for attempt in range(2):
                try:
                    data=run_pair.run(run)
                    break
                except torch.cuda.OutOfMemoryError:
                    if run.batch==1:raise
                    run.batch=1
                    gc.collect()
                    torch.cuda.empty_cache()
            assert data["sha256"]==hashes and max(data["max_abs_closure"].values())<1.e-7
            if cross:
                for k in ("AA","BB"):
                    other=k[0]+("A" if k=="BB" else "B")
                    assert abs(data["arms"][k]["je_one"]["mean"]-data["arms"][other]["je_one"]["mean"])<1.e-7
            data.update(steps=[1000*a,1000*b],ema_checks=info,
                recipe={"objective":"iMF","bellman_space":"state","beta":0 if ctrl else .1,"p":.5,
                        "lr":3e-6,"seed":137,"batch":256,"release_step":0},
                phase="smoke" if smoke else ("repeat" if rep else "paired"),
                wall_seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            tmp=target.with_suffix(".partial")
            tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
            tmp.replace(target)
            log("DONE",stem,round(data["wall_seconds"],1),data["paired"]["BB-AA"]["gap"])
            gc.collect()
            torch.cuda.empty_cache()
    log("waiting for idle GPU")
    until=time.monotonic()+6*3600
    while time.monotonic()<until:
        if (root/"cancel").exists():return
        if int(smi(["--query-gpu=memory.used"]))<140 and not smi(["--query-compute-apps=pid"]):
            torch.cuda.init()
            torch.zeros(1,device="cuda")
            if any(int(k)!=os.getpid() for k in smi(["--query-compute-apps=pid"]).splitlines()):
                log("concurrent allocation, yielding")
                return
            break
        time.sleep(1.5)
    else:raise TimeoutError("No idle slot")
    queue=list(jobs())
    execute(queue[0] if gpu==0 else queue[1],smoke=True)
    if gpu==3:
        wait_until=time.monotonic()+180
        while not (out/"smoke-xl.json").exists():
            if time.monotonic()>wait_until: raise TimeoutError("XL smoke check")
            time.sleep(1)
    for spec in queue:
        if (root/"cancel").exists():return
        execute(spec)
    log("finished")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--batch",type=int,default=4)
    main(p.parse_args())
