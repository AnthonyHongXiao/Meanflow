"""Run from the repo root: PYTHONPATH=meanflow python3 -m unittest discover -s meanflow/tests -v"""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from loss import TwoStepRelaxLoss
from models.meanflow import MeanFlow
from models.time_sampler import sample_two_timesteps


def make_args(**changes):
    values = dict(
        param="velocity", relax_weight=0.7, relax_min_gap=1e-3,
        norm_p=0.75, norm_eps=1e-3, tr_sampler="uniform", ratio=0.75,
        P_mean_t=-0.6, P_std_t=1.6, P_mean_r=-4.0, P_std_r=1.6,
        ema_decay=0.999, ema_decays=[],
    )
    values.update(changes)
    return SimpleNamespace(**values)


class ToyVelocity(torch.nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.35))
        self.curve = torch.nn.Parameter(torch.tensor(0.2))
        self.dropout = dropout

    def forward(self, z, r, t, y=None):
        assert r.shape == t.shape == (z.shape[0],)
        r = r.view(-1, 1, 1, 1)
        t = t.view(-1, 1, 1, 1)
        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.scale * z + self.curve * (t.square() + r * t)


class ScriptedVelocity(torch.nn.Module):
    """Known velocities for the JVP, student, first teacher and second teacher calls."""

    def __init__(self, student, first, second, t):
        super().__init__()
        self.student = torch.nn.Parameter(student - t.view(-1, 1, 1, 1))
        self.first = torch.nn.Parameter(first.clone())
        self.second = torch.nn.Parameter(second.clone())
        self.calls = []

    def forward(self, z, r, t, y=None):
        self.calls.append((z.detach().clone(), r.detach().clone(),
                           t.detach().clone(), torch.is_grad_enabled(), y))
        if len(self.calls) <= 2:
            # du/dt = 1: the MeanFlow target is NOT equal to v_ref in these tests.
            return self.student + t.view(-1, 1, 1, 1) + 0 * z
        if len(self.calls) == 3:
            return self.first + 0 * z
        if len(self.calls) == 4:
            return self.second + 0 * z
        raise AssertionError("Unexpected extra model call")


def fixed_loss(model, x0, noise, t, r, fraction, args=None, denominator=None, y=None):
    with patch("loss.torch.randn_like", return_value=noise), \
         patch("loss.sample_two_timesteps", return_value=(t, r)), \
         patch("loss.torch.rand_like", return_value=fraction):
        return TwoStepRelaxLoss(args or make_args())(
            model, x0, y, relax_denominator=denominator,
        )


def original_meanflow_loss(model, x0, args):
    """Independent baseline: single JVP forward, as in the upstream MeanFlow code."""
    noise = torch.randn_like(x0)
    t, r = sample_two_timesteps(args, x0.shape[0], x0.device)
    t_ = t.view(-1, 1, 1, 1)
    r_ = r.view(-1, 1, 1, 1)
    z = (1 - t_) * x0 + t_ * noise
    v = noise - x0
    u, dudt = torch.func.jvp(
        lambda z, r, t: model(z, r, t),
        (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)),
    )
    target = (v - (t_ - r_) * dudt).detach()
    squared = (u - target).square().sum(dim=(1, 2, 3))
    weights = (squared.detach() + args.norm_eps) ** args.norm_p
    return (squared / weights).mean()


class MeanFlowRelaxTest(unittest.TestCase):
    def test_hand_calculated_max_loss_and_gradients(self):
        # Two samples and three pixels: rules out scalar max and active-only means.
        shape = (2, 1, 1, 3)
        x0 = torch.zeros(shape)
        noise = torch.tensor([[1., 1., 1.], [-1., -1., -1.]]).view(shape)
        student = torch.tensor([[4., 0., 3.], [2., 1., -2.]]).view(shape)
        first = torch.tensor([[2., -1., 0.], [0., 0., -3.]]).view(shape)
        second = torch.tensor([[3., 0., 2.], [-2., -1., -2.]]).view(shape)
        t, r = torch.tensor([0.9, 0.8]), torch.tensor([0.2, 0.3])
        fraction = torch.tensor([0.2, 0.8])
        args = make_args()
        model = ScriptedVelocity(student, first, second, t)
        condition = torch.tensor([2, 5])
        total, logs = fixed_loss(model, x0, noise, t, r, fraction, args, y=condition)

        # Active excesses are [[1, 0, 1], [2, 1, 0]]: sum / ALL six pixels = 5/6.
        expected_relax = torch.tensor(5 / 6)
        torch.testing.assert_close(logs["relax_loss"], expected_relax)
        independent_student = student.clone().requires_grad_()
        target = noise - (t - r).view(2, 1, 1, 1)  # du/dt = 1
        squared = (independent_student - target).square().sum(dim=(1, 2, 3))
        weights = (squared.detach() + args.norm_eps) ** args.norm_p
        expected_main = (squared / weights).mean()
        expected_main.backward()
        torch.testing.assert_close(logs["main_loss"], expected_main.detach())
        torch.testing.assert_close(total, expected_main.detach() + 0.7 * expected_relax)

        total.backward()
        relax_gradient = torch.tensor([[1., 0., 1.], [1., 1., 0.]]).view(shape) / 6
        torch.testing.assert_close(
            model.student.grad, independent_student.grad + 0.7 * relax_gradient,
        )
        self.assertIsNone(model.first.grad)
        self.assertIsNone(model.second.grad)
        self.assertTrue(all(not value.requires_grad for value in logs.values()))

        # Check exact teacher time order, non-midpoint sampling and predicted input.
        m = r + (t - r) * fraction
        z_t = t.view(2, 1, 1, 1) * noise
        predicted_z_m = z_t - (t - m).view(2, 1, 1, 1) * first
        torch.testing.assert_close(model.calls[2][0], z_t)
        torch.testing.assert_close(model.calls[2][1], m)
        torch.testing.assert_close(model.calls[2][2], t)
        torch.testing.assert_close(model.calls[3][0], predicted_z_m)
        torch.testing.assert_close(model.calls[3][1], r)
        torch.testing.assert_close(model.calls[3][2], m)
        self.assertEqual([call[3] for call in model.calls], [False, True, False, False])
        self.assertTrue(all(call[4] is condition for call in model.calls))

    def test_max_is_used_instead_of_the_commented_accumulated_error(self):
        x0 = torch.zeros(1, 1, 1, 2)
        t, r = torch.tensor([0.8]), torch.tensor([0.2])
        student, first, second = x0 + 0.75, x0 + 1, x0 - 1
        model = ScriptedVelocity(student, first, second, t)
        _, logs = fixed_loss(model, x0, x0, t, r, torch.tensor([0.25]))
        # Max error is 1, but the accumulated error is |0.75*1 + 0.25*(-1)| = 0.5.
        # The implemented max version must give zero penalty to student error 0.75.
        self.assertEqual(logs["relax_loss"].item(), 0.0)

    def test_valid_sample_mean_and_optional_denominator(self):
        x0 = torch.zeros(2, 1, 1, 2)
        t, r = torch.tensor([0.8, 0.5]), torch.tensor([0.2, 0.5])
        student = torch.tensor([[2., 0.], [100., 100.]]).view_as(x0)
        for denominator, expected in [(None, 0.5), (4, 0.25)]:
            with self.subTest(denominator=denominator):
                model = ScriptedVelocity(student, x0 + 1, x0 - 1, t)
                _, logs = fixed_loss(
                    model, x0, x0, t, r, torch.tensor([0.3, 0.7]),
                    denominator=denominator,
                )
                torch.testing.assert_close(logs["relax_loss"], torch.tensor(expected))

    def test_all_diagonal_or_tiny_intervals_have_zero_relaxation(self):
        x0 = torch.zeros(3, 1, 1, 2)
        t, r = torch.tensor([0., 0.0005, 0.001]), torch.zeros(3)
        model = ScriptedVelocity(x0 + 2, x0, x0, t)
        total, logs = fixed_loss(model, x0, x0, t, r, torch.tensor([0., 0.4, 1.]))
        self.assertEqual(logs["relax_loss"].item(), 0.0)
        torch.testing.assert_close(total, logs["main_loss"])
        total.backward()
        self.assertTrue(torch.isfinite(model.student.grad).all())

    def test_equal_student_and_teacher_errors_have_no_extra_gradient(self):
        x0 = torch.zeros(1, 1, 1, 2)
        t, r = torch.tensor([0.8]), torch.tensor([0.2])
        gradients = []
        for weight in (0.0, 1.0):
            model = ScriptedVelocity(x0 + 1, x0 + 1, x0 - 1, t)
            total, logs = fixed_loss(
                model, x0, x0, t, r, torch.tensor([0.2]), make_args(relax_weight=weight),
            )
            self.assertEqual(logs["relax_loss"].item(), 0.0)
            total.backward()
            gradients.append(model.student.grad)
            self.assertEqual(len(model.calls), 2 if weight == 0 else 4)
        torch.testing.assert_close(*gradients)

    def test_disabled_relaxation_matches_upstream_loss_gradient_and_rng(self):
        for sampler in ("uniform", "v0", "v1"):
            for ratio in (0.0, 0.75, 1.0):
                for dropout in (0.0, 0.3):
                    with self.subTest(sampler=sampler, ratio=ratio, dropout=dropout):
                        args = make_args(relax_weight=0.0, tr_sampler=sampler, ratio=ratio)
                        torch.manual_seed(42)
                        x0 = torch.randn(2, 3, 2, 5)
                        original = ToyVelocity(dropout)
                        rewritten = copy.deepcopy(original)
                        torch.manual_seed(123)
                        expected = original_meanflow_loss(original, x0, args)
                        expected.backward()
                        expected_rng = torch.get_rng_state()
                        torch.manual_seed(123)
                        actual, logs = TwoStepRelaxLoss(args)(rewritten, x0)
                        actual.backward()
                        torch.testing.assert_close(actual, expected)
                        torch.testing.assert_close(torch.get_rng_state(), expected_rng)
                        for actual_p, expected_p in zip(rewritten.parameters(), original.parameters()):
                            torch.testing.assert_close(actual_p.grad, expected_p.grad)
                        self.assertEqual(logs["relax_loss"].item(), 0.0)

    def test_teacher_rng_is_isolated_from_main_loss(self):
        x0 = torch.ones(2, 3, 2, 5)
        model = ToyVelocity(dropout=0.3)
        torch.manual_seed(123)
        _, baseline = TwoStepRelaxLoss(make_args(relax_weight=0.0))(model, x0)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(123)
        _, enabled = TwoStepRelaxLoss(make_args())(model, x0)
        torch.testing.assert_close(enabled["main_loss"], baseline["main_loss"])
        torch.testing.assert_close(torch.get_rng_state(), expected_rng)

    def test_image_shapes_dtypes_and_outer_autocast(self):
        for shape in ((1, 3, 4, 5), (3, 2, 2, 5)):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(shape=shape, dtype=dtype):
                    model = ToyVelocity().to(dtype=dtype)
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        loss, logs = TwoStepRelaxLoss(make_args())(
                            model, torch.randn(shape, dtype=dtype),
                        )
                    self.assertEqual(loss.shape, torch.Size([]))
                    self.assertTrue(all(torch.isfinite(v) for v in logs.values()))
                    loss.backward()
                    self.assertTrue(all(torch.isfinite(p.grad) for p in model.parameters()))

    def test_existing_meanflow_wrapper_with_real_small_unet(self):
        from models.unet import SongUNet

        args = make_args()
        model = MeanFlow(SongUNet, args, dict(
            img_resolution=8, in_channels=3, out_channels=3,
            model_channels=8, channel_mult=[1], num_blocks=1,
            attn_resolutions=[], dropout=0.1, augment_dim=9,
        ))
        x0 = torch.randn(2, 3, 8, 8)
        augment = torch.randn(2, 9)
        loss, logs = model.forward_with_loss(x0, augment, return_logs=True)
        loss.backward()
        self.assertTrue(all(torch.isfinite(v) for v in logs.values()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.net.parameters()))
        self.assertTrue(all(p.grad is None for p in model.net_ema.parameters()))
        # The default entry point used by train.py still returns a scalar tensor.
        self.assertEqual(model.forward_with_loss(x0, augment).shape, torch.Size([]))

    def test_rejects_state_output_invalid_options_and_non_image_input(self):
        with self.assertRaisesRegex(ValueError, "velocity"):
            TwoStepRelaxLoss(make_args(param="state"))
        for name in ("relax_weight", "relax_min_gap"):
            for value in (-1.0, float("nan"), float("inf")):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    TwoStepRelaxLoss(make_args(**{name: value}))
        for shape in ((2, 3), (0, 3, 4, 4)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "shape"):
                TwoStepRelaxLoss(make_args())(ToyVelocity(), torch.zeros(shape))


if __name__ == "__main__":
    unittest.main()
