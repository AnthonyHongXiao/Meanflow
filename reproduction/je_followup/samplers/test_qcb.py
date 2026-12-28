"""Small CPU checks. Run python -B -m pytest -q -p no:cacheprovider test_qcb.py."""
import math

import pytest
import torch

import qcb


def basis(z):
    """Exact second moment I, with K=d deterministic final covectors."""
    d = z[0].numel()
    return (math.sqrt(d) * torch.eye(d, dtype=z.dtype))[:, None].expand(d, len(z), d)


class Toy(torch.nn.Module):
    """Noncommuting transport matrices, optional nonlinearities, and label bias."""
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
        self.calls = []

    def forward(self, x, r, t, y=None):
        assert t.shape == r.shape == y.shape == (len(x),)
        assert (t > r).all()
        self.calls.append((t[0].item(), r[0].item(), torch.is_grad_enabled()))
        a, b = x.unbind(-1)
        return torch.stack([t*a + (1+r)*b + y + self.beta*b*b,
                            -t*b + .75*r*a + self.beta*a*b], dim=-1)


def reference(z, y, n, beta):
    """Independent state recursion, analytic Jacobian and forward tangent products."""
    def step(x, t, r):
        a, b = x.unbind(-1)
        M = x.new_tensor([[t, 1+r], [.75*r, -t]])
        v = x @ M.T + torch.stack((y+beta*b*b, beta*a*b), dim=-1)
        D = M.expand(len(x), 2, 2).clone()
        D[:, 0, 1] += 2*beta*b
        D[:, 1, 0] += beta*b
        D[:, 1, 1] += beta*a
        return x - (t-r)*v, torch.eye(2, dtype=x.dtype) - (t-r)*D

    defects, jacobians = {}, {}
    x = z
    for i in range(n-1, -1, -1):
        r, m, t = i/n, (i+.5)/n, (i+1)/n
        half, _ = step(x, t, m)
        two, _ = step(half, m, r)
        x, jacobians[i] = step(x, t, r)
        defects[i] = x-two
    raw, pushed = [], []
    for i in range(n):
        u = defects[i]
        raw.append(u.square().mean(-1))
        for j in range(i-1, -1, -1):
            u = (jacobians[j] @ u.unsqueeze(-1)).squeeze(-1)
        pushed.append(u.square().mean(-1))
    return torch.stack(raw, 1), torch.stack(pushed, 1)


@pytest.mark.parametrize('beta', [0., .15])
def test_exact_directional_transport_and_call_order(beta):
    net = Toy(beta).eval()
    z = torch.tensor([[.2, -.4], [.9, .3], [-.5, .6]], dtype=torch.float64)
    y = torch.tensor([0, 1, 2])
    n = 4
    expected = reference(z, y, n, beta)
    with torch.no_grad():
        raw, pushed = qcb.probe_batch(net, z, y, basis(z), n)
    for found, ref in zip((raw, pushed), expected):
        torch.testing.assert_close(found, ref, atol=1e-14, rtol=1e-11)
    torch.testing.assert_close(raw[:, 0], pushed[:, 0])
    assert not torch.allclose(raw[:, 1:], pushed[:, 1:])
    calls = []
    for i in reversed(range(n)):
        r, m, t = i/n, (i+.5)/n, (i+1)/n
        calls.extend([(t, r, False), (t, m, False), (m, r, False)])
    calls.extend(((i+1)/n, i/n, True) for i in range(n-1))
    assert net.calls == calls


class Translation(torch.nn.Module):
    """F(x,r,t)=x+(t-r)^2 e1, so a cell's dyadic defect is (t-r)^2 e1/2."""
    def forward(self, x, r, t, y=None):
        v = torch.zeros_like(x)
        v.flatten(1)[:, 0] = r-t
        return v


def test_leading_constant_and_bin_refinement():
    z = torch.zeros(8, 2, dtype=torch.float64)
    for n in (4, 16):
        a, b = qcb.probe_batch(Translation().eval(), z, None, basis(z), n)
        torch.testing.assert_close(a, torch.full_like(a, 1/(8*n**4)))
        torch.testing.assert_close(a, b)
        assert qcb.describe(a, b)['transported']['h'] == pytest.approx(.5)


def test_gaussian_probes_and_calibration_random_streams():
    # Reproduce the first projected component analytically on realistic latent shapes.
    state = torch.get_rng_state()
    result = qcb.calibrate(Translation().eval(), 'cpu', bins=4, count=8, batch=2, K=3)
    assert torch.equal(torch.get_rng_state(), state)
    gp = torch.Generator().manual_seed(800073)
    estimates = []
    for _ in range(4):
        q = torch.randn(3, 2, 4, 32, 32, generator=gp)
        estimates.append(q[:, :, 0, 0, 0].square().mean(0))
    raw = 1/(4096*4*4**4)
    pushed = torch.cat(estimates).double().mean().item()*raw
    for key, ref in [('raw', raw), ('transported', pushed)]:
        stats = result[key]
        assert stats['mean_square'] == pytest.approx([ref]*4, rel=2e-5, abs=0.)
        assert stats['rho'] == pytest.approx([ref**.25]*4, rel=2e-5)
        assert stats['h'] == pytest.approx(.5, abs=2e-5)


def test_fourth_root_after_averaging_and_quarter_omissions():
    x = torch.tensor([[1, 1], [1, 16], [1, 81], [1, 256]], dtype=torch.float64)
    result = qcb.describe(x, x.flip(1))
    def expected(rows):
        ratio = (sum(rows)/len(rows))**.25
        return .75-.25/ratio
    v = [1, 16, 81, 256]
    assert result['raw']['h'] == pytest.approx(expected(v))
    assert result['transported']['h'] == pytest.approx(1-expected(v))
    assert result['raw']['quarters'] == pytest.approx([expected([a]) for a in v])
    assert result['raw']['leave_quarter_out'] == pytest.approx(
        [expected(v[:i]+v[i+1:]) for i in range(4)])


def test_split_zero_plateau_scaling_and_guards():
    assert qcb.split([0, 0, 0]) == .5
    assert qcb.split([2, 0, 0, 2]) == .25
    for scale in (1e-8, 1, 1e6):
        assert qcb.split([scale, 3*scale]) == pytest.approx(2/3)
    for invalid in ([], [1, -1], [math.inf], [math.nan]):
        with pytest.raises(ValueError):
            qcb.split(invalid)
    with pytest.raises(ValueError):
        qcb.calibrate(Translation().eval(), 'cpu', count=6, batch=2)
    z = torch.zeros(2, 2)
    with pytest.raises(ValueError):
        qcb.probe_batch(Translation(), z, None, basis(z), 4)
    with torch.inference_mode(), pytest.raises(ValueError):
        qcb.probe_batch(Translation().eval(), z, None, basis(z), 4)
