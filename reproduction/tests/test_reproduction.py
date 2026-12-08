"""Regression checks for the loss, matched grid, and release adapters."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cifar10 import arms, sample
from cotj.schedule import load_schedule
from common import write_json
from loss import bellman_loss, bellman_residual
from parameterization import destination


def test_state_and_velocity_have_equal_loss_and_gradient():
    z = torch.Generator().manual_seed(11)
    x = torch.randn(5, 3, 8, 8, generator=z, dtype=torch.float64)
    r = torch.tensor([0, 0.3, 0.4, 0.49, 0.5], dtype=x.dtype)
    t = torch.tensor([1, 0.7, 0.451, 0.5, 0.5], dtype=x.dtype)
    m = r + (t - r) * 0.31
    slope = torch.tensor(0.31, dtype=x.dtype, requires_grad=True)
    calls = []

    def velocity(state, start, end):
        calls.append(torch.is_grad_enabled())
        return slope * state + (start + end).view(-1, 1, 1, 1)

    lv = bellman_loss(velocity, x, r, t, m, "velocity", 0.05)
    lx = bellman_loss(velocity, x, r, t, m, "x_t", 0.05)
    torch.testing.assert_close(lx, lv, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(lx, slope), torch.autograd.grad(lv, slope),
                               rtol=1e-10, atol=1e-12)
    assert calls == [True, False, False] * 2
    diag = bellman_loss(velocity, x, t, t, t, "x_t", 0.05)
    assert diag == 0
    assert torch.isfinite(bellman_residual(velocity, x, r, t, m, "x_t", 0.05)).all()
    with pytest.raises(ValueError):
        destination(x, r, t, x[:, :1])


def test_uniform_state_and_velocity_exactly_agree_and_count_nfe():
    class MockCifar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, state, times, cond):
            self.calls += 1
            assert cond is None
            t, h = times
            return state * 0.3 + (h + t).view(-1, 1, 1, 1)

    net = MockCifar()
    noise = torch.ones(3, 3, 8, 8)
    for nfe in (1, 2, 4):
        before = net.calls
        baseline = sample(net, noise, nfe, "velocity")
        state = sample(net, noise, nfe, "x_t")
        assert net.calls - before == 2 * nfe
        assert torch.equal(baseline, state)


def test_cifar_grid_has_a_matched_control_at_every_lr():
    plan = list(arms().values())
    assert len(plan) == 28
    controls = {row["lr"] for row in plan if row["weight"] == 0}
    assert controls == {row["lr"] for row in plan if row["weight"] > 0}
    for lr, weight in {(row["lr"], row["weight"]) for row in plan if row["weight"]}:
        assert {row["mode"] for row in plan if (row["lr"], row["weight"]) == (lr, weight)} == {"velocity", "x_t"}


def test_schedule_enforces_checkpoint_and_exact_nfe(tmp_path):
    path = tmp_path / "plan.json"
    write_json(path, dict(model="cifar", checkpoint_sha256="hash", schedules={"2": {"revised": [1, 0.6, 0]}}))
    assert load_schedule(path, "revised", "cifar", "hash", 2) == [1, 0.6, 0]
    with pytest.raises(ValueError, match="checkpoint"):
        load_schedule(path, "revised", "cifar", "other", 2)


def test_snap_adapter_preserves_interval_and_shapes():
    from imagenet.backend import SnapVelocity

    class FakeSnap(torch.nn.Module):
        def construct_cond_from_labels(self, labels):
            return labels

        def forward(self, states, *, sigma, sigma_next, cond, sc_latents):
            assert states.shape == (3, 1, 4, 8, 8)
            assert sc_latents is None
            assert cond[0, 123] == 1 and cond[1].sum() == 0
            return states * (sigma - sigma_next).reshape(-1, 1, 1, 1, 1)

    model = SnapVelocity(FakeSnap())
    z = torch.ones(3, 4, 8, 8)
    t = torch.ones(3)
    r = torch.tensor([0.2, 0.3, 0.5])
    y = torch.tensor([123, 1000, 999])
    value, tangent = torch.func.jvp(lambda x: model(x, r, t, y), (z,), (z,))
    assert value.shape == z.shape
    torch.testing.assert_close(value, tangent)
