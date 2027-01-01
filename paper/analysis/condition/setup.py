"""CPU training for a known two-dimensional flow. All errors use exact endpoint maps."""
import copy, json, time
import numpy as np
import torch
from torch import nn
from scipy.special import ndtr

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
start = time.perf_counter()
MU, SD, BATCH, N, PRE, POST = 1.25, 0.45, 128, 8192, 750, 200
LR, BETA, OUTPUT_STEP = 0.001, 0.1, 0.0001
# Each coordinate has an independent mixture component, so each marginal flow
# is the increasing 1D quantile map. The training target never sees this map.
def samples(n, gen):
    return MU * (2 * torch.randint(2, (n, 2), generator=gen) - 1) + SD * torch.randn(n, 2, generator=gen)

def cdf(x):
    return (ndtr((x - MU) / SD) + ndtr((x + MU) / SD)) / 2


def vel(model, y, r, t):
    return model(torch.cat((y, r, t), 1))

@torch.no_grad()
def targets(model, y, r, t, g, s):
    u, ju = torch.func.jvp(lambda a,b: vel(model, a, r, b), (y,t), (g,torch.ones_like(t)))
    q = g - (t-r)*ju
    ys = y - (t-s)*vel(model, y, s, t)
    target = ys - (s-r)*vel(model, ys, r, s)
    return u, q, target

def train_step(model, opt, beta, gen):
    x, noise = samples(BATCH, gen), torch.randn(BATCH, 2, generator=gen)
    r, t = (torch.randn(2, BATCH, 1, generator=gen)-0.4).sigmoid().sort(0).values
    tau = t-r
    y = x + t*(noise-x)
    s = r + tau*torch.rand(BATCH, 1, generator=gen)
    _, q, target = targets(model, y, r, t, noise-x, s)
    u = vel(model, y, r, t)
    sq = (tau*(u-q)).square().sum(1)
    main = sq / (sq.detach()+0.001)
    xt = (y-tau*u-target).square().mean(1)*(tau[:,0]>0.02)
    opt.zero_grad(set_to_none=True)
    (main + beta*xt).mean().backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()
