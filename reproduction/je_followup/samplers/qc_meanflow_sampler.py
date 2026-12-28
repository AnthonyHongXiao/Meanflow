"""Quasiconformal strain calibration for a frozen MeanFlow velocity network.

Example for the ZhuYu SiT (fixed guidance embedded in its weights):

    net.eval()
    # x0 is a *calibration* batch in the model's scaled latent space.
    clock = calibrate_strain(net, x0, torch.randn_like(x0), y)
    times = strain_schedule(clock, nfe=2)       # save once per EMA
    samples = sample(net, fresh_noise, times, fresh_labels)

For other models wrap the velocity as model(x, r, t, y=y). For example, the
authors' unconditional CIFAR network accepts net(x, (t, t-r), aug_cond=None).
Use the same guidance in calibration and generation. Inputs must be independent
across the batch. Calibration requires input gradients, preferably in FP32.

The schedule minimizes the largest integrated mass under a piecewise-constant
estimate of the RMS trace-free strain. The exact-flow bound assumes true flow
marginals. Here (1-t)*x0+t*z approximates them without solving a trajectory.
Mismatch is possible, especially for guidance. No FID guarantee is implied.
"""
from __future__ import annotations

import bisect
import math

import torch


def strain_schedule(clock, nfe=2):
    """Inverse CDF of a nonnegative density on equal-width bins, from 1 to 0."""
    if type(nfe) is not int or nfe < 1:
        raise ValueError("nfe must be a positive integer")
    w = [float(a) for a in clock]
    if not w or not all(math.isfinite(a) and a >= 0 for a in w):
        raise ValueError("expected finite, nonnegative strain measurements")
    if max(w) == 0 or min(w) == max(w):
        return [j / nfe for j in range(nfe, -1, -1)]
    c = [0.0]
    scale = max(w)
    for mass in w:
        c.append(c[-1] + mass / scale)
    times = [1.0]
    for j in range(nfe - 1, 0, -1):
        level = c[-1] * (j / nfe)
        i = bisect.bisect_left(c, level, lo=1)
        if c[i] == level:
            # All points on a zero-mass plateau solve the same minimax problem.
            hi = bisect.bisect_right(c, level) - 1
            index = (i + hi) / 2
        else:
            index = i - 1 + (level - c[i - 1]) / (c[i] - c[i - 1])
        times.append(index / len(w))
    times.append(0.0)
    return times


@torch.enable_grad()
def calibrate_strain(model, clean, noise, y=None, *, bins=32, probes=4,
                     batch_size=8, seed=137):
    """Return density values ordered from data (0) to noise (1).

    For a uniform unit vector q, A = D_x u(x,t,t), and trace-free symmetric
    part S, Var(q^T A q) = 2 ||S||_F^2 / [d(d+2)]. VJPs suffice. Reuse each
    random direction across times, never across samples. One diagonal forward
    and 'probes' VJPs per time and minibatch. No two-hop paths are evaluated.
    """
    if model.training or torch.is_inference_mode_enabled():
        raise ValueError("use eval() outside inference_mode for calibration")
    if any(type(a) is not int or a < 1 for a in (bins, batch_size, probes)) or probes < 2:
        raise ValueError("use positive integer bins and batch_size, and probes >= 2")
    if (clean.shape != noise.shape or clean.ndim < 2 or not len(clean)
            or clean[0].numel() < 2 or clean.device != noise.device
            or clean.dtype != noise.dtype or clean.dtype not in (torch.float32, torch.float64)):
        raise ValueError("expected matching FP32/FP64 batches, dimension >= 2")
    if y is not None and (len(y) != len(clean) or y.device != clean.device):
        raise ValueError("labels must match calibration samples and device")
    d = clean[0].numel()
    rng = torch.Generator(device=clean.device).manual_seed(seed)
    power = torch.zeros(bins, dtype=clean.dtype, device=clean.device)
    ref = torch.zeros_like(power)
    for start in range(0, len(clean), batch_size):
        sl = slice(start, start + batch_size)
        x0, z = clean[sl].detach(), noise[sl].detach()
        labels = None if y is None else y[sl]
        directions = torch.randn((probes, *x0.shape), dtype=x0.dtype,
                                 device=x0.device, generator=rng)
        directions.flatten(2).div_(directions.flatten(2).norm(dim=-1, keepdim=True))
        for i in range(bins):
            time = (i + 0.5) / bins
            t = x0.new_full((len(x0),), time)
            state = torch.lerp(x0, z, time).requires_grad_()
            v = model(state, t, t, y=labels)
            if v.shape != state.shape or not v.requires_grad:
                raise ValueError("the velocity must have state shape and allow input gradients")
            quadratic = []
            for k, q in enumerate(directions):
                jtq, = torch.autograd.grad(v, state, grad_outputs=q,
                                           retain_graph=(k + 1 < probes))
                quadratic.append((q * jtq).flatten(1).sum(dim=1))
                ref[i] += jtq.square().sum() / probes
            power[i] += torch.stack(quadratic).var(dim=0, unbiased=True).sum()
    # Suppress numerical residue in the isotropic/rotation-only case.
    if not bool(torch.isfinite(power).all() & torch.isfinite(ref).all()):
        raise ValueError("nonfinite input Jacobian estimates")
    power[power <= (16 * torch.finfo(clean.dtype).eps) ** 2 * ref] = 0
    return (power * (d * (d + 2) / (4 * len(clean)))).sqrt().cpu().tolist()


@torch.no_grad()
def sample(model, noise, times, y=None):
    """Native x_r = x_t - (t-r)u(x_t,r,t); exactly one call per interval."""
    ts = [float(t) for t in times]
    if (model.training or len(ts) < 2 or ts[0] != 1 or ts[-1] != 0
            or any(not r < t for t, r in zip(ts, ts[1:]))):
        raise ValueError("use eval() and strictly descending times from 1 to 0")
    x = noise
    for t, r in zip(ts, ts[1:]):
        src = torch.full((len(x),), t, device=x.device, dtype=torch.float32)
        dst = torch.full_like(src, r)
        v = model(x, dst, src, y=y)
        if v.shape != x.shape:
            raise ValueError("velocity shape mismatch")
        x = x - (t - r) * v
    return x
