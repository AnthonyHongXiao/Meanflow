"""Follow-up. Oracle choice of an output interpolation fraction for each frozen model."""
from test_condition import *
from pathlib import Path
import setup
root=Path(__file__).resolve().parent

def run(seed,ref):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(4,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
    opt=torch.optim.Adam(net.parameters(),lr=LR,betas=(.9,.95))
    stream=torch.Generator().manual_seed(2000+seed)
    for _ in range(PRE): train_step(net,opt,0.,stream)
    net.eval()
    cal=probe(net,100000+seed)
    c=1+(cal['direct']-cal['replace'])/cal['d2']
    alpha=float(np.clip(.5*c,0,1))
    test=probe(net,200000+seed)
    if ref is not None:
        assert abs(test['direct']-float(ref['direct']))<1e-11
        assert abs(cal['margin']-float(ref['calibration_margin']))<1e-11
    chose=(1-alpha)*test['direct']+alpha*test['replace']-alpha*(1-alpha)*test['d2']
    # Re-evaluate the frozen fraction separately on the same held-out samples.
    gen=torch.Generator().manual_seed(200000+seed)
    z=torch.randn(N,2,generator=gen);p=ndtr(z.numpy());lo=np.full_like(p,-10.);hi=-lo
    for _ in range(60):
        mid=(hi+lo)*.5
        go=setup.cdf(mid)<p
        lo,hi=np.where(go,mid,lo),np.where(go,hi,mid)
    truth=torch.from_numpy((lo+hi)/2)
    samples(N,gen)
    s=torch.rand(N,1,generator=gen)
    o=torch.ones_like(s);w=o*0
    with torch.no_grad():
        u=z-vel(net,z,w,o); first=z-(o-s)*vel(net,z,s,o)
        two=first-s*vel(net,first,w,s)
        observed=((1-alpha)*u+alpha*two-truth).square().sum(1).mean().item()
        assert abs(chose-observed)<1e-11
        assert abs(test['partial']-float((.9*u+.1*two-truth).square().sum(1).mean()))<1e-11
    return dict(seed=seed,mu=setup.MU,sd=setup.SD,c=c,alpha=alpha,chosen=observed,
                cal_margin=cal['margin'],**test)
if __name__=='__main__':
    with open(root/'trials_4001_4065.csv') as fp:
        refs={int(row['seed']):row for row in csv.DictReader(fp)}
    with open(root/'calibration.csv','w',newline='') as fp:
        for mu,sd,lo,hi in [(1.05,np.sqrt(1.765-1.05**2),5001,5033),(1.25,.45,4001,4065)]:
            setup.MU,setup.SD=mu,sd
            for seed in range(lo,hi):
                d=run(seed,refs.get(seed))
                if seed==5001: wr=csv.DictWriter(fp,fieldnames=list(d));wr.writeheader()
                wr.writerow(d);fp.flush()
                print(seed,round(time.perf_counter()-start,1),flush=True)
