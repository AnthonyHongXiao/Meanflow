# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Licensed under the CC-by-NC license in the root LICENSE file.
# Modified for Bellman-max fine-tuning and reproducible evaluation.
"""One training epoch, with global loss logging and exact optimizer-step limits."""

import json
import logging
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from models.augment import AugmentPipe
import models.rng as rng
from training.load_and_save import save_model

logger = logging.getLogger(__name__)
LOSS_KEYS = ("loss", "main_loss", "relax_loss", "weighted_relax_loss", "relax_active_fraction")
augment_pipe = AugmentPipe(p=0.12, xflip=1e8, yflip=0, scale=1,
                          rotate_frac=0, aniso=1, translate_frac=1)


def synchronize_gradients(model):
    """JVP uses the unwrapped model, so synchronize gradients explicitly."""
    if not isinstance(model, DistributedDataParallel):
        return
    for parameter in model.module.net.parameters():
        if parameter.requires_grad:
            if parameter.grad is None:
                raise RuntimeError("Missing live-network gradient")
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad /= dist.get_world_size()


def gradient_sanity_check(model):
    if not isinstance(model, DistributedDataParallel):
        return
    parameter = next(model.module.net.parameters())
    norm = parameter.grad.norm()
    norms = [torch.zeros_like(norm) for _ in range(dist.get_world_size())]
    dist.all_gather(norms, norm)
    if not all(torch.allclose(norm, other) for other in norms):
        raise RuntimeError("Gradient synchronization check failed")


def train_step(model_without_ddp, samples, aug_cond):
    loss, logs = model_without_ddp.forward_with_loss(samples, aug_cond, return_logs=True)
    loss.backward()
    return logs


def train_one_epoch(model, compiled_train_step, data_loader, optimizer, lr_schedule,
                    device, epoch, log_writer, args, global_step=0, skip_batches=0):
    model.train()
    network = model.module if isinstance(model, DistributedDataParallel) else model
    totals = torch.zeros(len(LOSS_KEYS), device=device)
    num_logged = 0
    start_time = time.perf_counter()

    # Replaying this epoch and skipping completed batches also replays data augmentation.
    data_loader.sampler.set_epoch(epoch)
    if data_loader.generator is not None:
        data_loader.generator.manual_seed(rng.fold_in(args.seed, epoch, rng.get_rank(), "loader"))

    for batch_index, (samples, _) in enumerate(data_loader):
        if batch_index < skip_batches:
            continue
        if global_step >= args.max_steps:
            break
        optimizer.zero_grad(set_to_none=True)
        samples = samples.to(device, non_blocking=True) * 2.0 - 1.0
        if args.use_edm_aug:
            samples, aug_cond = rng.augment_with_rng_control(
                augment_pipe, samples, args.seed, global_step)
        else:
            aug_cond = None

        logs = rng.train_step_with_rng_control(
            compiled_train_step, network, global_step, args.seed, samples, aug_cond)
        synchronize_gradients(model)
        if global_step == 0 or batch_index == skip_batches:
            gradient_sanity_check(model)

        values = torch.stack([logs[key].float() for key in LOSS_KEYS])
        # loss.py supplies W * local_relax_sum / global_valid_count.
        # The rank mean is therefore the actual global objective.
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
            values /= dist.get_world_size()
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite loss values at step {global_step}: {values}")

        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        network.update_ema()
        lr_schedule.step()
        global_step += 1
        totals += values
        num_logged += 1

        finished = global_step >= args.max_steps or args.test_run
        if global_step % args.log_per_step == 0 or finished or batch_index + 1 == len(data_loader):
            means = (totals / num_logged).cpu().tolist()
            seconds = (time.perf_counter() - start_time) / num_logged
            record = dict(zip(LOSS_KEYS, means))
            record.update(step=global_step, epoch=epoch, lr=lr, sec_per_iter=seconds)
            if rng.get_rank() == 0:
                logger.info(
                    "Epoch %d [%d/%d]: loss=%.6f main_loss=%.6f relax_loss=%.6f "
                    "weighted_relax_loss=%.6f active=%.4f lr=%.8g step=%d sec_per_iter=%.4f",
                    epoch, batch_index + 1, len(data_loader), *means, lr, global_step, seconds)
                if args.output_dir:
                    with (Path(args.output_dir) / "train_metrics.jsonl").open("a") as stream:
                        stream.write(json.dumps(record) + "\n")
                if log_writer is not None:
                    for key, value in record.items():
                        log_writer.add_scalar(key, value, global_step)
            totals.zero_()
            num_logged = 0
            start_time = time.perf_counter()

        if finished or (args.save_every > 0 and global_step % args.save_every == 0):
            save_model(args, epoch, network, optimizer, lr_schedule,
                       global_step, batch_index + 1)
        if finished:
            break
    return global_step
