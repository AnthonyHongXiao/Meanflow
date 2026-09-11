# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Licensed under the CC-by-NC license in the root LICENSE file.
# Modified for Bellman-max fine-tuning and reproducible evaluation.
"""One-step FID evaluation with fixed noise, exact sample counts and no training writes."""

import json
import logging
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torchvision.utils import save_image

from training.distributed_mode import get_rank, get_world_size
import models.rng as rng

logger = logging.getLogger(__name__)


@torch.no_grad()
def eval_model(model, net_ema, data_loader, device, epoch, args, suffix=""):
    network = model.module if isinstance(model, DistributedDataParallel) else model
    was_training = model.training
    model.eval()
    rank, world_size = get_rank(), get_world_size()
    if not 1 < args.fid_samples <= len(data_loader.dataset):
        raise ValueError("fid_samples must be between 2 and the real dataset size")

    # Remainders are assigned exactly, rather than rounding up on every rank.
    target_count = args.fid_samples // world_size + int(rank < args.fid_samples % world_size)
    metric = None
    if args.compute_fid:
        from torchmetrics.image.fid import FrechetInceptionDistance
        metric = FrechetInceptionDistance(normalize=True).to(device)

    num_real = num_fake = 0
    for batch_index, (samples, _) in enumerate(data_loader):
        samples = samples.to(device, non_blocking=True)
        num_real += samples.shape[0]
        if metric is not None:
            metric.update(samples, real=True)

        count = min(samples.shape[0], target_count - num_fake)
        if count > 0:
            devices = [device.index] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                # No epoch/step/configuration in this seed: all runs use the same noise.
                torch.manual_seed(rng.fold_in(args.eval_seed, rank, batch_index, "fid"))
                with torch.autocast(device.type, enabled=False):
                    generated = network.sample(
                        samples_shape=(count, *samples.shape[1:]), net=net_ema,
                        device=device, num_steps=1)
            generated = (generated * 0.5 + 0.5).clamp(0, 1)
            generated = torch.floor(generated * 255) / 255
            if metric is not None:
                metric.update(generated, real=False)
            if args.output_dir and batch_index == 0 and rank == 0:
                directory = Path(args.output_dir) / "snapshots"
                directory.mkdir(parents=True, exist_ok=True)
                save_image(generated[:64], directory / f"{epoch}{suffix}.png")
            if args.save_fid_samples and args.output_dir:
                directory = Path(args.output_dir) / "fid_samples"
                directory.mkdir(parents=True, exist_ok=True)
                for index, sample in enumerate(generated):
                    save_image(sample, directory / f"rank{rank}_{num_fake + index:06d}{suffix}.png")
            num_fake += count

        if not args.compute_fid:
            model.train(was_training)
            return {}
        if rank == 0 and (batch_index + 1) % 25 == 0:
            logger.info("FID features: rank 0 generated %d/%d", num_fake, target_count)
        if args.test_run:
            break

    # Compute only after EVERY rank has finished; uneven real-data shards are safe.
    counts = torch.tensor([num_real, num_fake], device=device, dtype=torch.int64)
    if world_size > 1:
        dist.all_reduce(counts)
    if not args.test_run:
        expected = (len(data_loader.dataset), args.fid_samples)
        if tuple(counts.tolist()) != expected:
            raise RuntimeError(f"FID sample-count mismatch: {counts.tolist()} != {expected}")
    fid = float(metric.compute().cpu())
    model.train(was_training)
    if not math.isfinite(fid):
        raise FloatingPointError(f"Nonfinite FID: {fid}")
    return {"fid": fid, "real_samples": int(counts[0]), "generated_samples": int(counts[1]),
            "nfe": 1, "eval_seed": args.eval_seed, "eval_batch_size_per_gpu": args.eval_batch_size,
            "world_size": world_size, "partial": bool(args.test_run)}


def evaluate_and_record(model, data_loader, device, epoch, args, global_step, log_writer=None):
    network = model.module if isinstance(model, DistributedDataParallel) else model
    if args.eval_weights not in network._modules:
        raise ValueError(f"Unknown evaluation network: {args.eval_weights}")
    selected = network._modules[args.eval_weights]
    metrics = eval_model(model, selected, data_loader, device, epoch, args, suffix="_" + args.eval_weights)
    if not metrics:
        return metrics
    metrics.update(step=global_step, eval_weights=args.eval_weights,
                   ema_decay=getattr(selected, "ema_decay", None),
                   init_checkpoint=getattr(args, "source_checkpoint", args.init_checkpoint),
                   init_weights=args.init_weights)
    if get_rank() == 0:
        logger.info("FID_%s: %.8f (%d real, %d generated)", args.eval_weights,
                    metrics["fid"], metrics["real_samples"], metrics["generated_samples"])
        if args.output_dir:
            (Path(args.output_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        if log_writer is not None:
            log_writer.add_scalar("FID", metrics["fid"], global_step)
    if args.fid_max is not None and metrics["fid"] >= args.fid_max:
        raise RuntimeError(f"Initial-FID acceptance failed: {metrics['fid']:.6f} >= {args.fid_max}")
    return metrics
