"""Two-edge BOSS planning on MeanFlow. Time goes from one to zero."""
import torch

def velocity(net,x,y,t,r,mode):
    if mode not in ('native','euler'):
        raise ValueError('native or euler required')
    tvec=x.new_full((len(x),),t)
    rvec=x.new_full((len(x),),r) if mode=='native' else tvec
    return net(x,rvec,tvec,y=y)

@torch.no_grad()
def sample(net,z,y,h,mode):
    if not 0<h<1 or net.training:
        raise ValueError('use an interior time and eval mode')
    x=z-(1-h)*velocity(net,z,y,1.,h,mode)
    return x-h*velocity(net,x,y,h,0.,mode)

@torch.no_grad()
def costs(net,z,y,mode,bins=100):
    """Rows correspond to increasing h=j/bins. Never compose predicted first jump for planning."""
    if bins<2 or net.training:
        raise ValueError("invalid budget or training mode")
    x=z
    states=[None]*(bins+1)
    slopes=[None]*(bins+1)
    states[bins]=z
    for j in range(bins,0,-1):
        v=velocity(net,x,y,j/bins,(j-1)/bins,mode)
        if mode=='euler': slopes[j]=v
        x=x-v/bins
        states[j-1]=x
    left=[];right=[]
    for j in range(1,bins):
        h=j/bins
        xh=states[j]
        a=slopes[-1] if mode=='euler' else velocity(net,z,y,1.,h,mode)
        b=slopes[j] if mode=='euler' else velocity(net,xh,y,h,0.,mode)
        left.append(((z-(1-h)*a)-xh).double().flatten(1).square().mean(1))
        right.append(((xh-h*b)-x).double().flatten(1).square().mean(1))
    return torch.stack([torch.stack(left,dim=1),torch.stack(right,dim=1)],dim=-1)

def solve(c):
    if c.ndim!=3 or c.shape[2]!=2 or not torch.isfinite(c).all() or (c<0).any():
        raise ValueError('bad edge costs')
    x=c.double().mean(0)
    total=x.sum(-1)
    j=int(total.argmin())
    return dict(h=(j+1)/(len(total)+1),minimum=float(total[j]),left=x[:,0].tolist(),right=x[:,1].tolist(),
                total=total.tolist(),halves=[(1+int(v.mean(0).sum(-1).argmin()))/(len(total)+1) for v in c.chunk(2)])

def calibrate(net,device,mode,count=128,bins=100):
    g=torch.Generator(device=device).manual_seed(800071)
    blocks=[]
    for i in range(0,count,16):
        z=torch.randn(16,4,32,32,device=device,generator=g)
        y=torch.randint(0,1000,(16,),device=device,generator=g)
        blocks.append(costs(net,z,y,mode,bins).cpu())
    err=torch.cat(blocks)
    return solve(err),err
