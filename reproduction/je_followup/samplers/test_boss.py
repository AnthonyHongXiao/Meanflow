"""Independent CPU checks of BOSS reference costs and two-call deployment."""
import math

import pytest
import torch

from boss2 import costs, sample, solve


class ToyNet(torch.nn.Module):
    """A nonlinear, class-conditioned field with distinct r and t roles."""
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, r, t, y):
        self.calls.append((x.clone(), r.clone(), t.clone(), y.clone()))
        assert r.shape == t.shape == y.shape == (len(x),)
        r, t, label = (v[:, None, None, None] for v in (r, t, y))
        return (.4 * x.square() + (.8 * x.roll(1, -1) + t).sin()
                - .7*r**2 + .35*t + .1*label)


def _data():
    z = torch.linspace(-.7, .8, 24, dtype=torch.float32).reshape(3, 2, 2, 2)
    y = torch.tensor([2, 0, 5])
    return z, y


def _step(x, label, start, end, mode):
    """Scalar reference; the final dimension has two interchanged entries."""
    arg_r = start if mode == "euler" else end
    return [
        value + (end-start) * (
            .4 * value**2 + math.sin(.8*x[j ^ 1] + start)
            - .7*arg_r**2 + .35*start + .1*label
        )
        for j, value in enumerate(x)
    ]


def _mse(x, y):
    return sum((a-b)**2 for a, b in zip(x, y)) / len(x)


@pytest.mark.parametrize("mode", ["euler", "native"])
@pytest.mark.parametrize("bins", [2, 7])
def test_edge_costs_match_reference_path(mode, bins):
    z, y = _data()
    got = costs(ToyNet().eval(), z.clone(), y.clone(), mode, bins)
    assert got.shape == (len(z), bins-1, 2)
    expected = torch.empty_like(got, dtype=torch.float64)
    rollout_error = torch.empty_like(expected[:, :, 1])
    for index, (x, label) in enumerate(zip(z.flatten(1).tolist(), y.tolist())):
        ref = {bins: x}
        for j in range(bins, 0, -1):
            ref[j-1] = _step(ref[j], label, j/bins, (j-1)/bins, mode)
        for j in range(1, bins):
            h = j/bins
            first = _step(x, label, 1., h, mode)
            second = _step(ref[j], label, h, 0., mode)
            expected[index, j-1, 0] = _mse(first, ref[j])
            expected[index, j-1, 1] = _mse(second, ref[0])
            rollout_error[index, j-1] = _mse(_step(first, label, h, 0., mode), ref[0])

    torch.testing.assert_close(got.double(), expected, rtol=2e-5, atol=2e-7)
    # The shortest edge on each end agrees exactly with one reference step.
    assert got[:, -1, 0].abs().max() < 1e-10
    assert got[:, 0, 1].abs().max() < 1e-10
    if bins > 2:
        # A direct rollout from the predicted midpoint must not be the edge cost.
        assert (rollout_error - expected[:, :, 1]).abs().max() > .001
        assert not torch.allclose(got[:, :, 1].double(), rollout_error, atol=1.e-5)


@pytest.mark.parametrize("mode", ["euler", "native"])
@pytest.mark.parametrize("h", [.25, .67])
def test_deployment_uses_predicted_midpoint_and_two_forwards(mode, h):
    z, y = _data()
    net = ToyNet().eval()
    output = sample(net, z.clone(), y.clone(), h, mode)
    assert len(net.calls) == 2
    first, final = [], []
    for x, label in zip(z.flatten(1).tolist(), y.tolist()):
        first.append(_step(x, label, 1., h, mode))
        final.append(_step(first[-1], label, h, 0., mode))
    torch.testing.assert_close(output, z.new_tensor(final).reshape_as(z), rtol=2e-6, atol=4e-7)
    for call, state, start, end in zip(
            net.calls, (z, z.new_tensor(first).reshape_as(z)), (1., h), (h, 0.)):
        x, r, t, labels = call
        torch.testing.assert_close(x, state, rtol=2e-6, atol=4e-7)
        torch.testing.assert_close(t, torch.full_like(t, start))
        torch.testing.assert_close(r, torch.full_like(r, start if mode == "euler" else end))
        torch.testing.assert_close(labels, y)


def test_schedule_minimizes_mean_sum_and_uses_interior_time_index():
    # Individual halves choose 1/4 and 3/4. The common schedule minimizes the
    # average sum at 2/4, where neither edge by itself is globally cheapest.
    edge_cost = torch.tensor([[[0., 0.], [1., 2.], [9., 0.]],
                              [[0., 9.], [1., 2.], [0., 0.]]])
    plan = solve(edge_cost)
    assert plan["total"] == [4.5, 3., 4.5]
    assert plan["minimum"] == 3.
    assert plan["h"] == .5
    assert plan["halves"] == [.25, .75]
