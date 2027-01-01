from test_condition import *
from pathlib import Path
root=Path(__file__).resolve().parent

@torch.no_grad()
def score(net,z,truth,s):
    o=torch.ones_like(s);w=o*0
    def f(y,r,t):return y-(t-r)*vel(net,y,r,t)
    def composed(h):return f(f(z,h,o),w,h)
    err=lambda u:float(u.square().sum(1).mean())
    u=f(z,w,o)
    return [err(u-truth),err(composed(.5*o)-truth),err(u-composed(s))]

def run(seed,ref):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(4,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
    opt=torch.optim.Adam(net.parameters(),lr=LR,betas=(.9,.95))
    stream=torch.Generator().manual_seed(2000+seed)
    for _ in range(PRE):train_step(net,opt,0.,stream)
    assert abs(probe(net,200000+seed)['direct']-float(ref['direct']))<1.e-10
    gen=torch.Generator().manual_seed(300000+seed)
    z=torch.randn(N,2,generator=gen)
    p=ndtr(z.numpy());lo=np.full_like(p,-10.);hi=-lo
    for _ in range(60):
        mid=(hi+lo)*.5
        go=cdf(mid)<p
        lo,hi=np.where(go,mid,lo),np.where(go,hi,mid)
    truth=torch.from_numpy((lo+hi)/2)
    assert np.max(abs(cdf(truth.numpy())-p))<1e-12
    s=torch.rand(N,1,generator=gen)
    r={'seed':seed}
    keys=['mse1','mse2','defect']
    r.update(zip(['start_'+k for k in keys],score(net,z,truth,s)))
    end=None
    for arm,b in [('mf',0.),('beta',.1)]:
        model,adam=copy.deepcopy((net,opt))
        assert next(model.parameters()) is adam.param_groups[0]['params'][0]
        g=torch.Generator().set_state(stream.get_state())
        for _ in range(POST):train_step(model,adam,b,g)
        if end is None:end=g.get_state()
        else:assert torch.equal(g.get_state(),end)
        r.update(zip([arm+'_'+k for k in keys],score(model,z,truth,s)))
    return r
if __name__=='__main__':
    with open(root/'trials_4001_4065.csv') as fp:
        records=list(csv.DictReader(fp))
    with open(root/'followup.csv','w',newline='') as fp:
        for i,v in enumerate(records):
            seed=int(v['seed']);assert seed==4001+i
            d=run(seed,v)
            if i==0: wr=csv.DictWriter(fp,fieldnames=list(d));wr.writeheader()
            wr.writerow(d);fp.flush()
            print(seed,round(time.perf_counter()-start,1),flush=True)
