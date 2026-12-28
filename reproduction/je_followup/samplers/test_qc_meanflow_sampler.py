import math

import pytest
import torch

from qc_meanflow_sampler import calibrate_strain, sample, strain_schedule


class GaussianFlow(torch.nn.Module):
    """Exact linear flow and exact average velocities of a 2D Gaussian bridge."""

    def __init__(self, a, b):
        super().__init__()
        self.register_buffer("variances", torch.tensor([a*a, b*b], dtype=torch.float64))
        self.calls = []

    def forward(self, x, r, t, y=None):
        self.calls.append((float(r[0]), float(t[0])))
        t, r = t[:, None].to(x), r[:, None].to(x)
        s = self.variances.to(x)
        def std(v):
            return ((1 - v)**2 * s + v**2).sqrt()
        # Rationalized (1 - std(r)/std(t))/(t-r), including the diagonal.
        return x * ((t+r)*(1+s)-2*s)/(std(t)*(std(t)+std(r)))


@pytest.mark.parametrize("a,b", [(0.25,1.), (0.5,2.), (1.,4.)])
def test_gaussian_closed_form_and_nfe(a, b):
    net = GaussianFlow(a, b).eval()
    x0, z = torch.zeros(16, 2), torch.ones(16, 2)
    original_state = torch.random.get_rng_state()
    rho = calibrate_strain(net, x0, z, bins=64, probes=4)
    assert torch.equal(original_state, torch.random.get_rng_state())
    assert all(r == t for r, t in net.calls)
    times = strain_schedule(rho)
    geometric_std = math.sqrt(a*b)
    assert times[1] == pytest.approx(geometric_std/(1+geometric_std), abs=0.0003)
    net.calls.clear()
    out = sample(net, z, times)
    torch.testing.assert_close(out, z * torch.tensor([a,b]))
    assert len(net.calls) == 2
    assert net.calls[0][0] == pytest.approx(times[1])
    assert net.calls[1][1] == pytest.approx(times[1])


def test_pure_scale_and_rotation():
    class Similarity(torch.nn.Module):
        def forward(self, x, r, t, y=None):
            return 2*x + t[:, None]*torch.stack([-x[:,1], x[:,0]], dim=1)
    z = torch.ones(12, 2)
    rho = calibrate_strain(Similarity().eval(), z, z, bins=5)
    assert rho == [0.] * 5
    assert strain_schedule(rho, nfe=4) == [1,.75,.5,.25,0]


def test_piecewise_constant_quantiles():
    assert strain_schedule([1.,0.,0.,1.]) == [1.,.5,0.]
    assert strain_schedule([1.,3.]) == pytest.approx([1., 2/3, 0.])
    assert strain_schedule([1.,3.], nfe=1) == [1.,0.]
    with pytest.raises(ValueError):
        strain_schedule([1.,float("nan")])


def test_identical_jacobians_different_optimal_h():
    class Bias(torch.nn.Module):
        def __init__(self, flip):
            super().__init__()
            self.flip = flip

        def forward(self, x, r, t, y=None):
            gap = t - r
            p = (1-t) if self.flip else r
            shift = -gap * (3 - 2*gap - 6.75*p)
            return 0*x + torch.stack([shift, torch.zeros_like(shift)], dim=1)

    z = torch.zeros(8, 2)
    for flip, h in [(False, 1/3), (True, 2/3)]:
        model = Bias(flip).eval()
        assert calibrate_strain(model, z, z, bins=3) == [0.]*3
        torch.testing.assert_close(sample(model, z, [1,h,0]), z)
        assert sample(model, z, [1,.5,0]).abs().max() > 0.1
