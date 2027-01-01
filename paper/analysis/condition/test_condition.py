"""Run as python3 test_condition.py [start_seed end_exclusive]. See protocol.md."""
import sys,csv
from setup import *

@torch.no_grad()
def probe(net,seed):
    gen=torch.Generator().manual_seed(seed)
    z=torch.randn(N,2,generator=gen)
    p=ndtr(z.numpy())
    lo,hi=np.full_like(p,-10.),np.full_like(p,10.)
    for _ in range(60):
        mid=(lo+hi)*.5
        go=cdf(mid)<p
        lo,hi=np.where(go,mid,lo),np.where(go,hi,mid)
    xstar=(lo+hi)*.5
    assert np.max(abs(cdf(xstar)-p))<1e-12
    truth=z-torch.from_numpy(xstar)
    x=samples(N,gen)
    s=torch.rand(N,1,generator=gen)
    one,zero=torch.ones_like(s),torch.zeros_like(s)
    u,q,state=targets(net,z,zero,one,z-x,s)
    teacher=z-state
    d=u-teacher
    sq=lambda x:x.square().sum(dim=1)
    a=OUTPUT_STEP*BETA/2
    e=u-OUTPUT_STEP*(u-q)/(sq(u-q)[:,None]+.001)-truth
    inn=(e*d).sum(dim=1)
    margin=inn-a*sq(d)/2
    base=sq(e)
    updated=sq(e-a*d)
    change=updated-base
    assert max(abs(change+2*a*margin))<1e-12
    return {k:float(v.double().mean()) for k,v in dict(margin=margin,
        d2=sq(d),base=base,updated=updated,delta=change,frac=change<0,
        direct=sq(u-truth),replace=sq(teacher-truth),partial=sq(u-.1*d-truth)).items()}

def trial(seed):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(4,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
    opt=torch.optim.Adam(net.parameters(),lr=LR,betas=(.9,.95))
    stream=torch.Generator().manual_seed(2000+seed)
    for _ in range(PRE):
        train_step(net,opt,0.,stream)
    net.eval()
    cal=probe(net,100000+seed)
    pred=int(cal['margin']>0)
    ev=probe(net,200000+seed)
    return dict(seed=seed,calibration_margin=cal['margin'],pred=pred,**ev)

if __name__=='__main__':
    lo,hi=(map(int,sys.argv[1:]) if len(sys.argv)>1 else (4001,4065))
    with open(f'trials_{lo}_{hi}.csv','w',newline='') as f:
        for seed in range(lo,hi):
            r=trial(seed)
            if seed==lo:
                wr=csv.DictWriter(f,fieldnames=list(r));wr.writeheader()
            wr.writerow(r);f.flush()
            print(seed, round(time.perf_counter()-start,1),flush=True)
