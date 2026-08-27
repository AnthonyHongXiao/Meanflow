import unittest

import torch

from multilevel import (
    MultilevelConfig,
    multilevel_refinement_loss,
    refinement_weight,
    rollout_endpoint,
)


class ConstantVelocity(torch.nn.Module):
    def __init__(self, velocity: float):
        super().__init__()
        self.velocity = torch.nn.Parameter(
            torch.tensor(float(velocity)), requires_grad=False
        )

    def forward(self, state, r, t, **kwargs):
        return torch.ones_like(state) * self.velocity


class LinearStateVelocity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, state, r, t, **kwargs):
        return self.gain * state


class MultilevelTests(unittest.TestCase):
    def test_constant_velocity_is_exact_at_every_level(self):
        teacher = ConstantVelocity(2.0)
        state = torch.ones(3, 1, 2, 2)
        r = torch.zeros(3)
        t = torch.ones(3)

        y1 = rollout_endpoint(teacher, state, r, t, 1)
        y2 = rollout_endpoint(teacher, state, r, t, 2)
        y4 = rollout_endpoint(teacher, state, r, t, 4)

        expected = -torch.ones_like(state)
        torch.testing.assert_close(y1, expected)
        torch.testing.assert_close(y2, expected)
        torch.testing.assert_close(y4, expected)

    def test_refinement_gate_accepts_convergent_rollouts(self):
        teacher = LinearStateVelocity()
        state = torch.ones(4, 1, 1, 1)
        r = torch.zeros(4)
        t = torch.ones(4)
        student_velocity = torch.zeros_like(state, requires_grad=True)
        config = MultilevelConfig(
            probability=1.0,
            warmup_steps=0,
            ramp_steps=0,
            min_gap=0.0,
            gate="soft",
            gate_margin=torch.log(torch.tensor(2.0)).item(),
            gate_temperature=0.25,
            adaptive_p=0.0,
        )

        loss, metrics = multilevel_refinement_loss(
            student_velocity=student_velocity,
            teacher_model=teacher,
            z_t=state,
            r=r,
            t=t,
            model_kwargs={},
            config=config,
        )

        self.assertGreater(metrics["defect_1_2"].item(), metrics["defect_2_4"].item())
        self.assertGreater(metrics["gate_mean"].item(), 0.5)
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(student_velocity.grad)
        self.assertTrue(torch.isfinite(student_velocity.grad).all())

    def test_short_intervals_are_excluded(self):
        teacher = LinearStateVelocity()
        state = torch.ones(2, 1, 1, 1)
        velocity = torch.zeros_like(state, requires_grad=True)
        loss, metrics = multilevel_refinement_loss(
            student_velocity=velocity,
            teacher_model=teacher,
            z_t=state,
            r=torch.tensor([0.99, 0.50]),
            t=torch.tensor([1.00, 0.51]),
            model_kwargs={},
            config=MultilevelConfig(min_gap=0.05),
        )
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(metrics["eligible_fraction"].item(), 0.0)

    def test_mass_normalization_preserves_gate_confidence(self):
        teacher = LinearStateVelocity()
        state = torch.ones(4, 1, 1, 1)
        r = torch.zeros(4)
        t = torch.ones(4)
        student_velocity = torch.zeros_like(state)
        common = dict(
            probability=1.0,
            warmup_steps=0,
            ramp_steps=0,
            min_gap=0.0,
            gate="soft",
            gate_margin=torch.log(torch.tensor(2.0)).item(),
            gate_temperature=0.25,
            adaptive_p=0.0,
        )

        conditional, metrics = multilevel_refinement_loss(
            student_velocity=student_velocity,
            teacher_model=teacher,
            z_t=state,
            r=r,
            t=t,
            model_kwargs={},
            config=MultilevelConfig(**common, normalization="conditional"),
        )
        mass, _ = multilevel_refinement_loss(
            student_velocity=student_velocity,
            teacher_model=teacher,
            z_t=state,
            r=r,
            t=t,
            model_kwargs={},
            config=MultilevelConfig(**common, normalization="mass"),
        )

        torch.testing.assert_close(mass, conditional * metrics["gate_mean"])
        self.assertLess(mass.item(), conditional.item())

    def test_refinement_weight_warmup_and_ramp(self):
        config = MultilevelConfig(warmup_steps=10, ramp_steps=10, weight=0.2)
        self.assertEqual(refinement_weight(config, 9), 0.0)
        self.assertAlmostEqual(refinement_weight(config, 10), 0.02)
        self.assertAlmostEqual(refinement_weight(config, 19), 0.2)


if __name__ == "__main__":
    unittest.main()
