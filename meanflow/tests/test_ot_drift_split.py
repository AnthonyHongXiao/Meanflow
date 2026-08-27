import math
import unittest

import torch

from coupling import (
    CouplingConfig,
    couple_prior_to_data,
    couple_prior_to_data_with_context,
    fisher_hellinger_per_sample,
    fisher_rao_pairwise_cost,
    low_frequency_distribution,
)
from drift_split import (
    DriftSplitConfig,
    drift_gated_split_loss,
    should_compute_drift_split,
)


class ConstantVelocity(torch.nn.Module):
    def __init__(self, velocity: float):
        super().__init__()
        self.register_buffer("velocity", torch.tensor(float(velocity)))

    def forward(self, state, r, t, **kwargs):
        return torch.ones_like(state) * self.velocity


class LinearVelocity(torch.nn.Module):
    """Backward Euler is improved by splitting for dz/dt = z."""

    def forward(self, state, r, t, **kwargs):
        return state


class OTCouplingTests(unittest.TestCase):
    def test_exact_assignment_reorders_prior_and_reduces_cost(self):
        data = torch.tensor([[[[0.0]]], [[[10.0]]]])
        prior = torch.tensor([[[[9.0]]], [[[1.0]]]])
        paired, metrics = couple_prior_to_data(
            data, prior, CouplingConfig(method="ot")
        )

        expected = torch.tensor([[[[1.0]]], [[[9.0]]]])
        torch.testing.assert_close(paired, expected)
        self.assertLess(metrics["ot_cost"].item(), metrics["independent_cost"].item())

    def test_low_frequency_fisher_geometry_is_small_for_identical_images(self):
        torch.manual_seed(7)
        images = torch.randn(3, 3, 8, 8)
        probability = low_frequency_distribution(
            images, pool_size=4, temperature=0.5
        )
        pairwise = fisher_rao_pairwise_cost(probability, probability)
        hellinger = fisher_hellinger_per_sample(probability, probability)

        self.assertEqual(tuple(probability.shape), (3, 48))
        torch.testing.assert_close(probability.sum(1), torch.ones(3))
        self.assertTrue(torch.all(pairwise.diagonal() < 1e-4))
        self.assertTrue(torch.all(hellinger < 1e-5))

    def test_split_fisher_returns_confident_context_for_consistent_teacher(self):
        torch.manual_seed(11)
        data = torch.randn(4, 3, 8, 8)
        prior = torch.randn_like(data)
        paired, metrics, context = couple_prior_to_data_with_context(
            data,
            prior,
            CouplingConfig(
                method="ot",
                cost="split_fisher",
                fisher_warmup_steps=0,
                fisher_ramp_steps=0,
                fisher_alpha=0.5,
                fisher_pool_size=4,
            ),
            teacher_model=ConstantVelocity(0.0),
            global_step=0,
        )

        self.assertEqual(paired.shape, prior.shape)
        self.assertTrue(context.active)
        self.assertIsNotNone(context.teacher_split_endpoint)
        self.assertGreater(metrics["coupling_fisher_confidence"].item(), 0.99)
        self.assertAlmostEqual(metrics["coupling_fisher_alpha"].item(), 0.5, places=4)


class DriftSplitTests(unittest.TestCase):
    def test_branch_schedule_does_not_advance_global_rng(self):
        config = DriftSplitConfig(
            probability=0.25, warmup_steps=0, ramp_steps=0
        )
        torch.manual_seed(123)
        expected = torch.rand(4)
        torch.manual_seed(123)
        decisions = [
            should_compute_drift_split(config, step, torch.device("cpu"))
            for step in range(8)
        ]
        actual = torch.rand(4)

        self.assertEqual(decisions, [True, False, False, False] * 2)
        torch.testing.assert_close(actual, expected)

    def test_better_split_teacher_supervises_direct_student(self):
        state = torch.ones(4, 1, 1, 1)
        reference = torch.full_like(state, math.exp(-1.0))
        student_velocity = torch.zeros_like(state, requires_grad=True)

        loss, metrics, _ = drift_gated_split_loss(
            student_velocity=student_velocity,
            teacher_model=LinearVelocity(),
            z_t=state,
            z_r_reference=reference,
            clean_reference=reference,
            noise_reference=state,
            path_type="linear",
            r=torch.zeros(4),
            t=torch.ones(4),
            model_kwargs={},
            config=DriftSplitConfig(
                probability=1.0,
                warmup_steps=0,
                ramp_steps=0,
                min_gap=0.0,
                gate="hard",
                objective="distill",
            ),
        )

        self.assertGreater(metrics["teacher_advantage"].item(), 0.0)
        self.assertGreater(metrics["path_advantage"].item(), 0.0)
        self.assertEqual(metrics["drift_student_pass_rate"].item(), 1.0)
        self.assertEqual(metrics["drift_path_pass_rate"].item(), 1.0)
        self.assertEqual(metrics["drift_gate_pass_rate"].item(), 1.0)
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(student_velocity.grad)
        self.assertTrue(torch.isfinite(student_velocity.grad).all())

    def test_split_is_rejected_when_teacher_direct_path_is_better(self):
        state = torch.ones(3, 1, 1, 1)
        reference = torch.zeros_like(state)
        student_velocity = torch.zeros_like(state, requires_grad=True)

        loss, metrics, _ = drift_gated_split_loss(
            student_velocity=student_velocity,
            teacher_model=LinearVelocity(),
            z_t=state,
            z_r_reference=reference,
            clean_reference=reference,
            noise_reference=state,
            path_type="linear",
            r=torch.zeros(3),
            t=torch.ones(3),
            model_kwargs={},
            config=DriftSplitConfig(
                probability=1.0,
                warmup_steps=0,
                ramp_steps=0,
                min_gap=0.0,
                gate="hard",
                objective="distill",
            ),
        )

        # The split teacher beats the weak online student but is worse than
        # the same EMA teacher's direct path.  A student-vs-teacher-only gate
        # would accept this harmful target; the path gate must reject it.
        self.assertGreater(metrics["teacher_advantage"].item(), 0.0)
        self.assertLess(metrics["path_advantage"].item(), 0.0)
        self.assertEqual(metrics["drift_student_pass_rate"].item(), 1.0)
        self.assertEqual(metrics["drift_path_pass_rate"].item(), 0.0)
        self.assertEqual(metrics["drift_gate_pass_rate"].item(), 0.0)
        self.assertEqual(loss.item(), 0.0)

    def test_bellman_search_reports_nontrivial_candidate_costs(self):
        state = torch.ones(5, 1, 1, 1)
        reference = torch.full_like(state, math.exp(-1.0))
        student_velocity = torch.zeros_like(state, requires_grad=True)

        loss, metrics, _ = drift_gated_split_loss(
            student_velocity=student_velocity,
            teacher_model=LinearVelocity(),
            z_t=state,
            z_r_reference=reference,
            clean_reference=reference,
            noise_reference=state,
            path_type="linear",
            r=torch.zeros(5),
            t=torch.ones(5),
            model_kwargs={},
            config=DriftSplitConfig(
                probability=1.0,
                warmup_steps=0,
                ramp_steps=0,
                min_gap=0.0,
                gate="hard",
                num_candidates=4,
                objective="distill",
            ),
        )

        self.assertGreater(metrics["bellman_candidate_spread"].item(), 0.0)
        self.assertGreaterEqual(metrics["bellman_best_fraction"].item(), 0.2)
        self.assertLessEqual(metrics["bellman_best_fraction"].item(), 0.8)
        self.assertEqual(metrics["bellman_path_entropy"].item(), 0.0)
        self.assertGreater(loss.item(), 0.0)

    def test_reweight_preserves_target_and_returns_emphasis(self):
        state = torch.ones(4, 1, 1, 1)
        reference = torch.full_like(state, math.exp(-1.0))
        student_velocity = torch.zeros_like(state, requires_grad=True)

        loss, metrics, emphasis = drift_gated_split_loss(
            student_velocity=student_velocity,
            teacher_model=LinearVelocity(),
            z_t=state,
            z_r_reference=reference,
            clean_reference=reference,
            noise_reference=state,
            path_type="linear",
            r=torch.zeros(4),
            t=torch.ones(4),
            model_kwargs={},
            config=DriftSplitConfig(
                probability=1.0,
                warmup_steps=0,
                ramp_steps=0,
                min_gap=0.0,
                gate="hard",
                objective="reweight",
            ),
        )

        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.all(emphasis > 0.0))
        self.assertGreater(metrics["bellman_emphasis_mean"].item(), 0.0)
        self.assertEqual(metrics["bellman_emphasis_active_mean"].item(), 1.0)


if __name__ == "__main__":
    unittest.main()
