"""Four real Gloo processes: compare distributed loss/gradients with a global oracle."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from loss import TwoStepRelaxLoss
from test_loss import make_args
from training.train_loop import synchronize_gradients, gradient_sanity_check


class Velocity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.tensor(2.0))
        self.calls = 0

    def forward(self, z, r, t, y=None):
        self.calls += 1
        if self.calls <= 2:
            return self.p + t.view(-1, 1, 1, 1) + 0 * z
        return 0 * z + (0.0 if self.calls == 3 else 1.0)


class Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Velocity()

    def forward(self, *args):
        return self.net(*args)


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=rendezvous)
    try:
        for all_invalid in (False, True):
            # Valid sample counts differ across ranks: 0, 1, 2, 1.
            r = torch.zeros(8)
            t = torch.tensor([0., 0., 0.4, 0., 0.5, 0.8, 0.0001, 0.7])
            if all_invalid:
                t.zero_()
            args = make_args(relax_weight=0.3)
            model = DistributedDataParallel(Wrapper(), broadcast_buffers=False)
            local = slice(rank * 2, rank * 2 + 2)
            x0 = torch.zeros(2, 1, 1, 2)
            with patch("loss.torch.randn_like", return_value=x0), \
                 patch("loss.sample_two_timesteps", return_value=(t[local], r[local])), \
                 patch("loss.torch.rand_like", return_value=torch.tensor([0.2, 0.8])):
                actual, logs = TwoStepRelaxLoss(args)(model.module, x0)
            actual.backward()
            synchronize_gradients(model)
            gradient_sanity_check(model)
            global_loss = actual.detach().clone()
            global_active = logs["relax_active_fraction"].clone()
            dist.all_reduce(global_loss)
            dist.all_reduce(global_active)
            global_loss /= 4
            global_active /= 4

            p = torch.tensor(2.0, requires_grad=True)
            # An independent full-batch formula, not another call to loss.py.
            prediction = p + t
            target = -t
            squared = 2 * (prediction - target).square()
            main = (squared / (squared.detach() + args.norm_eps) ** args.norm_p).mean()
            valid = t > args.relax_min_gap
            relax = (prediction[valid] - 1).mean() if valid.any() else p * 0
            expected = main + 0.3 * relax
            expected.backward()
            torch.testing.assert_close(global_loss, expected.detach())
            torch.testing.assert_close(model.module.net.p.grad, p.grad)
            torch.testing.assert_close(global_active, torch.tensor(0.0 if all_invalid else 1.0))

        # Exercise TorchMetrics' real distributed reduction with a tiny feature
        # extractor, NOT pretrained Inception and NOT an experimental FID result.
        from torchmetrics.image.fid import FrechetInceptionDistance as RealFID
        from torch.utils.data import DataLoader, TensorDataset
        from test_training_pipeline import arguments, new_model
        from training.eval_loop import eval_model

        class RGBMean(torch.nn.Module):
            num_features = 3

            def forward(self, images):
                return images.float().mean(dim=(2, 3))

        instances = []

        class RecordingFID(RealFID):
            def __init__(self, **kwargs):
                super().__init__(feature=RGBMean(), **kwargs)
                self.generated = []
                instances.append(self)

            def update(self, images, real):
                if not real:
                    self.generated.append(images.cpu())
                return super().update(images, real)

        torch.manual_seed(44)
        images = torch.rand(10, 3, 2, 2)
        dataset = TensorDataset(images, torch.arange(10))
        loader = DataLoader(dataset, batch_size=2, sampler=list(range(rank, 10, 4)))
        args = arguments(fid_samples=7, eval_batch_size=2, compute_fid=True)
        model = new_model(args)
        with patch("torchmetrics.image.fid.FrechetInceptionDistance", RecordingFID):
            metrics = eval_model(model, model.net_ema, loader, torch.device("cpu"), 0, args)
        assert metrics["real_samples"] == 10 and metrics["generated_samples"] == 7
        gathered = [None] * 4
        dist.all_gather_object(gathered, torch.cat(instances[0].generated))
        reference = RealFID(feature=RGBMean(), normalize=True, sync_on_compute=False)
        reference.update(images, real=True)
        reference.update(torch.cat(gathered), real=False)
        torch.testing.assert_close(torch.tensor(metrics["fid"]), reference.compute().float())
    finally:
        dist.destroy_process_group()


class DistributedLossTest(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "Gloo is unavailable")
    def test_four_ranks_with_unequal_valid_counts_and_all_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(worker, args=(rendezvous,), nprocs=4, join=True)


if __name__ == "__main__":
    unittest.main()
