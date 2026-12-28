"""Frozen mean-velocity probe. No checkpoint loader, training or raw sample output.

model(x, r, t, y=y) must return u(x,r,t). Use eval mode, frozen FP32
weights and a backend permitting forward-mode AD (e.g. non-fused attention).
The h in the loss compares to a fixed 16-step paired endpoint, not to real data.
"""
import torch


def jump(model, z, y, t, r):
    ones = z.new_ones(len(z))
    return z - (t - r) * model(z, r * ones, t * ones, y=y)


def two_step(model, z, y, h):
    ones = z.new_ones(len(z))
    x = z - (1 - h) * model(z, h * ones, ones, y=y)
    return x - h * model(x, 0 * ones, h * ones, y=y)


def dot(a, b):
    a = a.flatten(1).detach().cpu().double()
    b = b.flatten(1).detach().cpu().double()
    return (a * b).mean(1)


@torch.no_grad()
def probe(model, z, y, *, locked_h=None):
    """Return per-example scalar statistics. Pass frozen locked_h only on holdout."""
    if model.training or z.dtype != torch.float32 or torch.is_inference_mode_enabled():
        raise ValueError("Use eval mode, FP32 noise and no inference_mode")
    out = {}
    teacher = z
    for i in range(16, 0, -1):
        teacher = jump(model, teacher, y, i / 16, (i - 1) / 16)
        if i == 9:
            mid = teacher

    x = jump(model, z, y, 1., .5)
    ref_second = jump(model, mid, y, .5, 0.)
    if locked_h is None:
        t = z.new_tensor(.5)
        y0, dy = torch.func.jvp(lambda h: two_step(model, z, y, h), (t,), (torch.ones_like(t),))
        out.update(num=dot(y0 - teacher, dy), den=dot(dy, dy))
    else:
        if not 0 < locked_h < 1:
            raise ValueError("Expected an interior split")
        y0 = jump(model, x, y, .5, 0.)
        for name, h in [('step', locked_h), ('historical_036', .36)]:
            a = two_step(model, z, y, h) - teacher
            out[name] = dot(a, a)

    e = x - mid
    p = y0 - ref_second
    b = ref_second - teacher
    full = y0 - teacher
    direct = jump(model, z, y, 1., 0.)
    bias = direct - teacher
    delta = y0 - direct
    out.update(local=dot(e, e), p2=dot(p, p), b2=dot(b, b), cross=2 * dot(p, b),
               uniform=dot(full, full), direct=dot(bias, bias),
               defect=dot(delta, delta), align=2 * dot(delta, bias))
    return out


def run(model):
    """Recompute the stored experiment on a loaded B/2 model, with independent seeds."""
    device = next(model.parameters()).device
    results = {}
    locked = None
    for split, seed in [('fit', 800111), ('test', 800112)]:
        g = torch.Generator(device='cpu').manual_seed(seed)
        z = torch.randn(64, 4, 32, 32, generator=g)
        y = torch.randint(0, 1000, (64,), generator=g)
        batches = [probe(model, a.to(device), b.to(device), locked_h=locked)
                   for a, b in zip(z.split(4), y.split(4))]
        stats = {k: torch.cat([p[k] for p in batches]) for k in batches[0]}
        if not all(torch.isfinite(x).all() for x in stats.values()):
            raise ValueError("Nonfinite measurements")
        if split == 'fit':
            den = stats['den'].mean().item()
            if den <= 0:
                raise ValueError("Flat tangent at 0.5")
            locked = max(.05, min(.95, .5 - stats['num'].mean().item() / den))
        results[split] = stats
    return locked, results
