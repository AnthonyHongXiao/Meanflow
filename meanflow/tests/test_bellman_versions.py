import copy
import unittest

import torch

from loss import MeanFlowRelaxLoss, shortdf_relaxation


class TinyMeanFlow(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.2))

    def forward(self, x, r, t):
        gap = (t - r).reshape(-1, *([1] * (x.ndim - 1)))
        return self.scale * x + 0.1 * gap


class BellmanVersionTests(unittest.TestCase):
    def test_single_candidate_reproduces_bellman2_relaxation(self):
        direct = torch.tensor([[[[2.0, 0.0]]]], requires_grad=True)
        continuation = torch.tensor([[[[0.0, 1.0]]]])
        edge = torch.zeros_like(continuation)
        loss, metrics = shortdf_relaxation(
            direct, continuation, edge, margin=0.0, target_mix=0.9
        )
        torch.testing.assert_close(loss, torch.tensor(1.0))
        torch.testing.assert_close(
            metrics["relax_mask_rate"], torch.tensor(0.5)
        )

    def test_confidence_corrected_min_is_entry_wise(self):
        direct = torch.full((1, 1, 1, 2), 2.0)
        candidates = torch.tensor(
            [
                [[[[0.0, 1.0]]]],
                [[[[1.0, 0.0]]]],
            ]
        )
        loss, metrics = shortdf_relaxation(
            direct,
            candidates,
            torch.zeros_like(candidates),
            margin=0.0,
            target_mix=0.25,
        )
        torch.testing.assert_close(loss, torch.tensor(1.75))
        torch.testing.assert_close(
            metrics["target_disagreement"], torch.tensor(1.0)
        )

    def test_all_versions_are_finite_and_only_train_student(self):
        for version, midpoints in (
            ("bellman1", 1),
            ("bellman1", 2),
            ("bellman2", 1),
            ("bellman3", 2),
        ):
            with self.subTest(version=version, midpoints=midpoints):
                torch.manual_seed(7)
                model = TinyMeanFlow()
                ema = copy.deepcopy(model).requires_grad_(False).eval()
                graph = copy.deepcopy(model).requires_grad_(False).eval()
                loss_fn = MeanFlowRelaxLoss(
                    time_sampler="uniform",
                    ratio_r_not_equal_t=1.0,
                    relax_weight=1.0,
                    bellman_version=version,
                    bellman_midpoints=midpoints,
                )
                losses = loss_fn(
                    model,
                    torch.randn(4, 1, 2, 2),
                    ema_model=ema,
                    graph_model=graph,
                )
                self.assertTrue(torch.isfinite(losses["total_loss"]))
                losses["total_loss"].backward()
                self.assertIsNotNone(model.scale.grad)
                self.assertIsNone(ema.scale.grad)
                self.assertIsNone(graph.scale.grad)

    def test_midpoint_sampling_does_not_advance_training_rng(self):
        loss_fn = MeanFlowRelaxLoss(
            bellman_version="bellman3", bellman_midpoints=2
        )
        r = torch.tensor([0.1, 0.2])
        t = torch.tensor([0.8, 0.9])
        torch.manual_seed(17)
        expected = torch.rand(4)
        torch.manual_seed(17)
        loss_fn._sample_midpoints(r, t, 2, None)
        actual = torch.rand(4)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
