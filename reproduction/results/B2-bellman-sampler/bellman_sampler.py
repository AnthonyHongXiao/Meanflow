"""Time grids from the XT Bellman composition defect. No FID or label tuning.

The callback F(x,t,r) implements a single state transition from t to r.
All costs for calibration are offline. The sampler uses exactly len(grid)-1 calls.
"""
import math
import torch


@torch.inference_mode()
def measure(F, noise, bins=16):
    """Use one fine reference trajectory. Measure the defect of each coarse step.
    Returns [batch,bins] float64 mean squared residuals per latent coordinate,
    in descending time order. Cost = 3*bins forward evaluations per sample.
    """
    assert bins >= 2
    x = noise.float()
    mse = []
    for i in range(bins):
        t, r = 1-i/bins, 1-(i+1)/bins
        s = (t+r)*0.5
        direct = F(x,t,r)
        x = F(F(x,t,s),s,r).float()
        mse.append((direct.float()-x).square().flatten(1).mean(1))
    return torch.stack(mse,dim=1).double()


def time_grid(mse, nfe):
    """Invert the cumulative density of the square root of local RMS defect."""
    if not isinstance(nfe,int) or nfe < 1:
        raise ValueError("nfe must be a positive integer")
    v = torch.as_tensor(mse,dtype=torch.float64).flatten().cpu()
    if len(v)<2 or not torch.isfinite(v).all() or v.min()<0:
        raise ValueError("expected nonnegative finite bin means")
    if v.max()==0:
        return [1-i/nfe for i in range(nfe+1)]
    weights = (v/v.max()).clamp_min(torch.finfo(v.dtype).eps).pow(.25)
    cdf = torch.cat([weights.new_zeros(1),weights.cumsum(0)])
    grid = [1.]
    for j in range(1,nfe):
        target = j*cdf[-1]/nfe
        i = int(torch.searchsorted(cdf,target))-1
        fraction = float((target-cdf[i])/weights[i])
        grid.append(1-(i+fraction)/len(v))
    grid.append(0.)
    assert all(t>r for t,r in zip(grid,grid[1:]))
    return grid


@torch.inference_mode()
def sample(F,noise,grid,*,readout=None):
    """Optional bound per-channel correction, one network call per edge.
    Resolve the readout with bellman_readout.lookup for the loaded checkpoint.
    """
    if not (len(grid)>1 and grid[0]==1. and grid[-1]==0. and
            all(t>r for t,r in zip(grid,grid[1:]))):
        raise ValueError("expected a decreasing time grid from 1 to 0")
    if readout is not None:
        readout.check(grid,noise.device)
    z=noise
    for i,(t,r) in enumerate(zip(grid,grid[1:])):
        y=F(z,t,r)
        z=y if readout is None else readout.apply(i,z,y)
    return z
