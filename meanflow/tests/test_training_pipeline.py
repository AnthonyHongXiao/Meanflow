"""Checkpoint, evaluation-protocol and step-loop tests without downloading data or FID weights."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from models.meanflow import MeanFlow
from train_arg_parser import get_args_parser
from training.eval_loop import eval_model, evaluate_and_record
from training.load_and_save import initialize_weights, load_model, save_model
from training.train_loop import train_one_epoch, train_step


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.2))

    def forward(self, z, times, augment=None):
        t, h = times
        return self.weight * z + t.view(-1, 1, 1, 1) ** 2 + 0.1 * h.view(-1, 1, 1, 1)


def arguments(**updates):
    args = get_args_parser().parse_args([])
    args.distributed = False
    args.device = "cpu"
    args.output_dir = ""
    args.warmup_epochs = 0
    args.num_workers = 0
    args.ema_decays = [0.99995]
    args.relax_weight = 0.01
    args.lr = 1e-5
    args.batch_size = 2
    args.max_steps = 3
    args.log_per_step = 1
    args.save_every = 2
    for key, value in updates.items():
        setattr(args, key, value)
    return args


def new_model(args):
    return MeanFlow(TinyNet, args, {})


class FakeMetric:
    """Not an FID calculation: only tests feature counts and RNG handling."""
    def __init__(self, **kwargs):
        self.real = []
        self.fake = []

    def to(self, device):
        return self

    def update(self, images, real):
        (self.real if real else self.fake).append(images.clone())

    def compute(self):
        return torch.tensor(42.0)  # Deliberately NOT the expected real initial FID.


class TrainingPipelineTest(unittest.TestCase):
    def test_initializes_selected_ema_strictly_and_keeps_new_learning_rate(self):
        args = arguments()
        source = new_model(args)
        source.net.weight.data.fill_(1)
        source.net_ema.weight.data.fill_(3)
        source.net_ema1.weight.data.fill_(7)
        source.num_updates.fill_(800000)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "official-format.pth"
            torch.save({"model": source.state_dict(), "args": args}, checkpoint)
            args.init_checkpoint = str(checkpoint)
            model = new_model(args)
            optimizer = torch.optim.Adam(model.net.parameters(), lr=args.lr)
            schedule = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
            self.assertEqual(load_model(args, model, optimizer, schedule), (0, 0))
            for name in ("net", "net_ema", "net_ema1"):
                self.assertEqual(getattr(model, name).weight.item(), 7)
            self.assertEqual(model.num_updates.item(), 0)
            self.assertEqual(optimizer.param_groups[0]["lr"], 1e-5)
            self.assertEqual(len(optimizer.state), 0)
            with self.assertRaisesRegex(ValueError, "no 'missing"):
                initialize_weights(model, {"model": source.state_dict()}, "missing")

    def test_step_limit_checkpoint_logs_and_exact_mid_epoch_resume(self):
        torch.manual_seed(8)
        data = TensorDataset(torch.rand(10, 3, 2, 2), torch.arange(10))
        with tempfile.TemporaryDirectory() as directory:
            args = arguments(output_dir=directory)
            loader = DataLoader(data, batch_size=2, sampler=DistributedSampler(
                data, num_replicas=1, rank=0, seed=args.seed), generator=torch.Generator())
            model = new_model(args)
            optimizer = torch.optim.Adam(model.net.parameters(), lr=args.lr)
            schedule = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=1)
            step = train_one_epoch(model, train_step, loader, optimizer, schedule,
                                   torch.device("cpu"), 0, None, args)
            self.assertEqual(step, 3)
            self.assertTrue((Path(directory) / "checkpoint-step0000002.pth").is_file())
            self.assertTrue((Path(directory) / "checkpoint-step0000003.pth").is_file())
            records = [json.loads(line) for line in (Path(directory) / "train_metrics.jsonl").read_text().splitlines()]
            self.assertEqual([record["step"] for record in records], [1, 2, 3])
            self.assertIn("weighted_relax_loss", records[-1])

            resumed_args = copy.deepcopy(args)
            resumed_args.resume = str(Path(directory) / "checkpoint-step0000002.pth")
            resumed = new_model(resumed_args)
            new_optimizer = torch.optim.Adam(resumed.net.parameters(), lr=args.lr)
            new_schedule = torch.optim.lr_scheduler.ConstantLR(new_optimizer, factor=1.0, total_iters=1)
            step, skip = load_model(resumed_args, resumed, new_optimizer, new_schedule)
            self.assertEqual((step, skip), (2, 2))
            resumed_args.output_dir = str(Path(directory) / "resumed")
            Path(resumed_args.output_dir).mkdir()
            step = train_one_epoch(resumed, train_step, loader, new_optimizer, new_schedule,
                                   torch.device("cpu"), 0, None, resumed_args, step, skip)
            self.assertEqual(step, 3)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(resumed.state_dict()[key], value, rtol=0, atol=0)
            resumed_args.lr = 6e-5
            with self.assertRaisesRegex(ValueError, "lr"):
                load_model(resumed_args, resumed, new_optimizer, new_schedule)

    def test_fid_exact_counts_fixed_noise_and_acceptance_failure(self):
        args = arguments(compute_fid=True, eval_only=True, fid_samples=7, eval_batch_size=4)
        data = TensorDataset(torch.zeros(10, 3, 2, 2), torch.arange(10))
        loader = DataLoader(data, batch_size=4)
        model = new_model(args)
        instances = []

        def metric_factory(**kwargs):
            instance = FakeMetric(**kwargs)
            instances.append(instance)
            return instance

        with patch("torchmetrics.image.fid.FrechetInceptionDistance", side_effect=metric_factory):
            first = eval_model(model, model.net_ema, loader, torch.device("cpu"), 0, args)
            second = eval_model(model, model.net_ema, loader, torch.device("cpu"), 999, args)
            self.assertEqual(first["generated_samples"], 7)
            self.assertEqual(first["real_samples"], 10)
            self.assertEqual([batch.shape[0] for batch in instances[0].fake], [4, 3])
            torch.testing.assert_close(torch.cat(instances[0].fake), torch.cat(instances[1].fake))
            self.assertTrue(model.training)
            args.fid_max = 2.9
            with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                evaluate_and_record(model, loader, torch.device("cpu"), 0, args, 0)

    def test_eval_shards_have_no_duplicate_real_images(self):
        from train import get_data_loader
        dataset = TensorDataset(torch.zeros(10, 3, 2, 2), torch.arange(10))
        all_indices = []
        for rank in range(4):
            with patch("train.datasets.CIFAR10", return_value=dataset), \
                 patch("train.distributed_mode.get_world_size", return_value=4), \
                 patch("train.distributed_mode.get_rank", return_value=rank), \
                 patch("train.dist.barrier"):
                loader = get_data_loader(arguments(), is_for_fid=True)
                all_indices.extend(loader.sampler)
        self.assertEqual(sorted(all_indices), list(range(10)))


if __name__ == "__main__":
    unittest.main()
