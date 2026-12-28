"""Projected Gaussian endpoint tangent of local defects. Index i runs data -> noise."""
import torch
from qcb import edge,split

def tangent(Y,U):
    """Y[B,K] endpoint, U[B,M,K] signed terminal shifts. Output unit cell costs squared."""
    n,k=Y.shape
    if U.ndim!=3 or (U.shape[0],U.shape[-1])!=(n,k) or n<=k:
        raise ValueError("Check projected dimensions and sample size")
    y=Y.double()-Y.double().mean(0)
    u=U.double().transpose(0,1)  # M,B,K
    C=y.T@y/(n-1)
    lam,P=torch.linalg.eigh(C)
    if lam.min()<=1.e-11*lam.max() or not torch.isfinite(lam).all():
        raise ValueError('singular or ill-conditioned projected covariance')
    a=u.mean(1)
    c=y.T@(u-a[:,None,:])/(n-1)
    H=c+c.transpose(-2,-1)
    b2=(a@P).square()
    T2=(P.T@H@P).square()
    w=(b2.sum(-1)+0.5*(T2/(lam[:,None]+lam[None,:])).sum((-2,-1)))/k
    f=((b2/lam).sum(-1)+0.5*(T2/(lam[:,None]*lam[None,:])).sum((-2,-1)))/k
    return dict(W2=w, FR=f, QC=u.square().mean((1,2)))

def report(Y,U):
    full=tangent(Y,U)
    n=len(Y)
    out={}
    for name,z in full.items():
        rho=z.pow(.25)
        out[name]=dict(power=z.tolist(),rho=rho.tolist(),h=split(rho),leave_quarter_out=[],halves=[])
    def block(mask,key):
        for name,z in tangent(Y[mask],U[mask]).items():
            out[name][key].append(split(z.pow(.25)))
    for i in range(4):
        block(torch.arange(n)//(n//4)!=i,'leave_quarter_out')
    for i in range(2):
        block(torch.arange(n)//(n//2)==i,'halves')
    eig=torch.linalg.eigvalsh(torch.cov(Y.double().T))
    return dict(methods=out,eigenvalues=eig.tolist(),n=n,bins=U.size(1),dimension=Y.size(1))

@torch.enable_grad()
def measure(net,z,y,Q,bins):
    """Accumulate P^T J_i R_i with the same signed test directions for all samples."""
    if net.training or torch.is_inference_mode_enabled() or bins<2:
        raise ValueError('use eval mode with input gradients enabled')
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
    Y=states[0].flatten(1)@Q
    cov=Q.T.contiguous().view(-1,1,*z.shape[1:]).expand(-1,*z.shape).contiguous()
    shifts=[]
    for i,R in enumerate(defects):
        shifts.append((cov*R).flatten(2).sum(-1).T)
        if i+1==bins: break
        x=states[i+1].detach().requires_grad_(True)
        f=edge(net,x,y,(i+1)/bins,i/bins)
        cov=torch.stack([torch.autograd.grad(f,x,grad_outputs=q,retain_graph=j+1<len(cov))[0]
                         for j,q in enumerate(cov)])
    return Y.double().cpu(),torch.stack(shifts,1).double().cpu()

def calibrate(net,device):
    g=torch.Generator(device=device).manual_seed(800071)
    gp=torch.Generator(device='cpu').manual_seed(800073)
    Q=torch.linalg.qr(torch.randn(4096,8,generator=gp,dtype=torch.float64),mode='reduced').Q.to(device=device,dtype=torch.float32)
    Ys,Us=[],[]
    for start in range(0,128,16):
        z=torch.randn(16,4,32,32,device=device,generator=g)
        y=torch.randint(0,1000,(16,),device=device,generator=g)
        a,b=measure(net,z,y,Q,32)
        Ys.append(a)
        Us.append(b)
        print('signed calibration',start+16,'/128',flush=True)
    Y,U=torch.cat(Ys),torch.cat(Us)
    return report(Y,U),Y,U,Q.cpu()
