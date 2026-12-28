"""Paired Jacobian energy at one and two steps, with a signed cross term.

Preechakul et al., https://jedeficit.konpat.me/paper.pdf, Eq. (1).
This measures sensitivity to *initial noise*, not to the time label. Example:

    net.eval().requires_grad_(False)
    edge = native_edge(lambda x, r, t: net(x, r, t, y=labels))
    rows = observe(edge, z, .36, sample_ids=indices)

Use independent samples in each batch, FP32 without autocast, and the same
noise, labels, sample IDs and seed across checkpoints. Supply any custom
edge(x,t,r) returning a state for other model parameterizations. No parameters
are updated. A differentiable readout, e.g. a decoder with the correct latent
scaling, changes the output space; do not use quantization or no-grad sampling.
"""
import operator

import torch


def native_edge(velocity):
    """Adapt an interval-average velocity u(x,r,t), with batch-shaped r,t."""
    def step(x, t, r):
        shape = (len(x),)
        u = velocity(x, x.new_full(shape, r), x.new_full(shape, t))
        if u.shape != x.shape:
            raise ValueError("velocity must have the state shape")
        return x - (t - r) * u
    return step


def _signs(output, ids, seed, probes):
    # One CPU stream per sample. Recreate the streams for each path so both
    # maps use identical probes regardless of sharding, ordering or batch size.
    streams = [torch.Generator(device="cpu").manual_seed((seed + i * 2654435761) % 2**32)
               for i in ids]
    for _ in range(probes):
        bits = torch.stack([torch.randint(2, output.shape[1:], generator=g,
                                          device="cpu", dtype=torch.int8) for g in streams])
        yield bits.mul_(2).sub_(1).to(output)


def _vjp(y, x, v, retain):
    return torch.autograd.grad(y, x, grad_outputs=v, retain_graph=retain)[0]


@torch.enable_grad()
def observe(edge, z, h, *, sample_ids, seed=800073, probes=8, readout=None):
    """Return per-example CPU float64 estimates; aggregate over samples last.

    A = first hop, B = second hop followed by readout, J1 = direct including
    readout. J2 = B' A', D = J2 - J1. All derivatives use the generated
    midpoint. je_residual = ||D||_F² / d and cross = 2<J1,D>_F / d,
    so je_two = je_one + je_residual + cross for each row, even at finite K.
    d is the readout dimension, except je_first uses the midpoint dimension.
    je_second is local sensitivity at the midpoint, not JE of the whole map.
    """
    ids = [operator.index(i) for i in sample_ids]
    seed, probes = operator.index(seed), operator.index(probes)
    if torch.is_inference_mode_enabled():
        raise ValueError("leave inference_mode for derivative measurements")
    if not 0 < h < 1 or probes < 1 or z.ndim < 2 or not z.numel():
        raise ValueError("need 0 < h < 1, positive probe count and a nonempty batch")
    if z.dtype not in (torch.float32, torch.float64):
        raise ValueError("use FP32 or FP64")
    if len(ids) != len(z) or len(set(ids)) != len(ids) or any(i < 0 or i >= 2**32 for i in ids):
        raise ValueError("supply one unique unsigned 32-bit ID per example")
    decode = (lambda x: x) if readout is None else readout
    x = z.detach().requires_grad_(True)
    one = decode(edge(x, 1., 0.))
    if len(one) != len(z) or not one.numel() or not one.requires_grad:
        raise ValueError("need a differentiable batched readout")
    shape, d = one.shape, one[0].numel()
    # Release this graph before building the two-hop graph.
    direct = [_vjp(one, x, v, k + 1 < probes).cpu().double()
              for k, v in enumerate(_signs(one, ids, seed, probes))]
    del one

    mid = edge(x, 1., h)
    if mid.shape != x.shape or not mid.requires_grad:
        raise ValueError("first hop must be a differentiable state map")
    leaf = mid.detach().requires_grad_(True)
    two = decode(edge(leaf, h, 0.))
    if two.shape != shape or not two.requires_grad:
        raise ValueError("use the same differentiable output coordinates for both paths")
    names = ("je_one", "je_two", "je_residual", "cross", "je_first", "je_second")
    totals = torch.zeros(len(names), len(ids), dtype=torch.float64, device="cpu")
    signs = zip(_signs(two, ids, seed, probes), _signs(mid, ids, seed, probes))
    for k, (v, q) in enumerate(signs):
        keep = k + 1 < probes
        b = _vjp(two, leaf, v, keep)
        ab = _vjp(mid, x, b, True).cpu().double()
        a = _vjp(mid, x, q, keep).cpu().double()
        j, diff = direct[k], ab - direct[k]

        def dot(t, s, dim=d):
            return (t * s).flatten(1).sum(1) / dim

        b = b.cpu().double()
        totals += torch.stack((dot(j, j), dot(ab, ab), dot(diff, diff), 2 * dot(j, diff),
                               dot(a, a, mid[0].numel()), dot(b, b)))
    if not torch.isfinite(totals).all():
        raise FloatingPointError("non-finite Jacobian energy")
    return dict(zip(names, totals / probes))
