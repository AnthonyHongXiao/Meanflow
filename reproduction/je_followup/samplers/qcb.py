"""Discrete, directional quasi-conformal transport of Bellman defects.
Time 1 is noise. Lists of cell diagnostics run from t=0 towards t=1.
"""
import math
import torch


def split(weights):
    """Left inverse at half mass, exact within piecewise constant bins."""
    w = [float(x) for x in weights]
    if not w or any(not math.isfinite(x) or x < 0 for x in w):
        raise ValueError('need finite nonnegative weights')
    remaining = math.fsum(w) / 2
    if remaining == 0:
        return .5
    for i, a in enumerate(w):
        if a > 0 and remaining <= a:
            return (i+remaining/a)/len(w)
        remaining -= a
    raise RuntimeError('inconsistent mass')


def edge(net, x, y, t, r):
    assert 0 <= r < t <= 1
    v=net(x, x.new_full((len(x),),r), x.new_full((len(x),),t), y=y)
    if v.shape!=x.shape:
        raise ValueError('expected a velocity of the same shape as the state')
    return x-(t-r)*v


@torch.enable_grad()
def probe_batch(net,z,y,probes,bins):
    """Return [batch, bins] raw and pushed squared defects per latent dimension.

    probes is [K,B,...]. For J = d x_0 / d x_i, E(q q^T)=I implies
    E_q[((J^T q) dot R)^2] = ||J R||^2. The scale need not be divided out.
    """
    if net.training or torch.is_inference_mode_enabled() or bins<2:
        raise ValueError('use eval, allow input gradients, at least two bins')
    if probes.shape[1:]!=z.shape or len(probes)<1 or z.dtype not in [torch.float32,torch.float64]:
        raise ValueError('invalid probes or state precision')
    states=[None]*(bins+1)
    defects=[None]*bins
    states[bins]=z.detach()
    with torch.no_grad():
        for i in reversed(range(bins)):
            t,m,r=(i+1)/bins,(i+.5)/bins,i/bins
            x=states[i+1]
            states[i]=edge(net,x,y,t,r)
            halves=edge(net,edge(net,x,y,t,m),y,m,r)
            defects[i]=states[i]-halves
    raw=[]; transported=[]
    cov=probes.detach()
    d=z[0].numel()
    for i in range(bins):
        R=defects[i]
        raw.append(R.flatten(1).square().mean(1))
        transported.append((cov*R).flatten(2).sum(-1).square().mean(0)/d)
        if i+1==bins:
            break
        # q_{i+1} = (D F_{i <- i+1})^T q_i, after scoring the defect at i.
        x=states[i+1].detach().requires_grad_(True)
        out=edge(net,x,y,(i+1)/bins,i/bins)
        cov=torch.stack([torch.autograd.grad(out,x,grad_outputs=q,
                          retain_graph=(k+1<len(cov)))[0] for k,q in enumerate(cov)])
    a,b=torch.stack(raw,1),torch.stack(transported,1)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise FloatingPointError('nonfinite defect or cotangent')
    return a.double().cpu(),b.double().cpu()


def describe(raw, pushed):
    def stats(samples):
        avg=samples.mean(0)
        rho=avg.pow(.25)
        return dict(mean_square=avg.tolist(),rho=rho.tolist(),h=split(rho),
                    quarters=[split(a.mean(0).pow(.25)) for a in samples.chunk(4)],
                    leave_quarter_out=[split(((samples.sum(0)-a.sum(0))/(len(samples)-len(a))).pow(.25))
                                       for a in samples.chunk(4)])
    return dict(bins=raw.shape[1],raw=stats(raw),transported=stats(pushed))


def calibrate(net,device,bins=32,count=128,batch=16,K=8):
    if count%batch or count%4:
        raise ValueError('use four equal blocks and full batches')
    g=torch.Generator(device=device).manual_seed(800071)
    gp=torch.Generator(device=device).manual_seed(800073)
    raws=[]; pushes=[]
    for start in range(0,count,batch):
        z=torch.randn(batch,4,32,32,device=device,generator=g)
        y=torch.randint(0,1000,(batch,),device=device,generator=g)
        q=torch.randn(K,*z.shape,device=device,generator=gp)
        a,b=probe_batch(net,z,y,q,bins)
        raws.append(a); pushes.append(b)
        print('calibration',bins,start+batch,'/',count,flush=True)
    result=describe(torch.cat(raws),torch.cat(pushes))
    result.update(count=count,batch=batch,probes=K,seed=800071,probe_seed=800073)
    return result
