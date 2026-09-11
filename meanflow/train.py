# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Licensed under the CC-by-NC license in the root LICENSE file.
# Modified for Bellman-max fine-tuning and reproducible evaluation.
"""Train or evaluate the velocity-output MeanFlow + Bellman-max model."""

import json
import logging
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torchvision.datasets as datasets
from torch.nn.parallel import DistributedDataParallel

from models.model_configs import instantiate_model
import models.rng as rng
from train_arg_parser import get_args_parser
from training import distributed_mode
from training.data_transform import get_transform_cifar, get_transform_mnist
from training.eval_loop import evaluate_and_record
from training.load_and_save import load_model, LOSS_VARIANT
from training.train_loop import train_one_epoch, train_step

torch.set_float32_matmul_precision("high")
logger = logging.getLogger(__name__)


def get_data_loader(args, is_for_fid):
    rank, world_size = distributed_mode.get_rank(), distributed_mode.get_world_size()
    # Only rank 0 downloads/extracts a dataset into a shared directory.
    if world_size > 1 and rank != 0:
        dist.barrier()
    if args.dataset == "cifar10":
        dataset = datasets.CIFAR10(args.data_path, train=True, download=(rank == 0),
                                   transform=get_transform_cifar(is_for_fid))
    else:
        dataset = datasets.MNIST(args.data_path, train=True, download=(rank == 0),
                                 transform=get_transform_mnist())
    if world_size > 1 and rank == 0:
        dist.barrier()

    if is_for_fid:
        # Unlike DistributedSampler, this never pads with duplicate real images.
        sampler = list(range(rank, len(dataset), world_size))
        batch_size = args.eval_batch_size
    else:
        sampler = torch.utils.data.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        batch_size = args.batch_size
    generator = torch.Generator().manual_seed(rng.fold_in(args.seed, rank, "loader"))
    return torch.utils.data.DataLoader(
        dataset, sampler=sampler, batch_size=batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_mem,
        drop_last=not is_for_fid, generator=generator,
        worker_init_fn=partial(rng.worker_init_fn, rank=rank, base_seed=args.seed))


def main(args):
    distributed_mode.init_distributed_mode(args)
    rank, world_size = distributed_mode.get_rank(), distributed_mode.get_world_size()
    args.world_size = world_size
    if rank == 0:
        logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                            format="%(asctime)s %(levelname)s %(message)s")
    if args.batch_size < 1 or args.eval_batch_size < 1 or args.max_steps < 0:
        raise ValueError("Batch sizes must be positive and max_steps nonnegative")
    if args.lr <= 0 or args.norm_eps <= 0 or args.ema_period < 1:
        raise ValueError("lr, norm_eps and ema_period must be positive")
    if args.log_per_step < 1 or args.save_every < 0 or args.warmup_epochs < 0:
        raise ValueError("Invalid logging, checkpoint or warmup interval")
    if args.fid_max is not None and (not args.compute_fid or not args.eval_only or args.test_run):
        raise ValueError("FID acceptance requires a full --eval_only --compute_fid run")
    if args.output_dir:
        directory = Path(args.output_dir)
        if not args.resume and not args.eval_only and (directory / "checkpoint-last.pth").exists():
            raise FileExistsError("Output already contains a run; use --resume or a new directory")
        directory.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", args.gpu if args.distributed else (device.index or 0))
        torch.cuda.set_device(device)
    seed = rng.fold_in(args.seed, rank, "initialize")
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    torch.backends.cudnn.benchmark = True

    model = instantiate_model(args).to(device)
    logger.info("Loss=%s; world_size=%d; batch/GPU=%d; total batch=%d",
                LOSS_VARIANT, world_size, args.batch_size, args.batch_size * world_size)

    if args.eval_only:
        global_step, _ = load_model(args, model)
        loader = get_data_loader(args, is_for_fid=True)
        evaluate_and_record(model, loader, device, args.start_epoch, args, global_step)
        return

    train_loader = get_data_loader(args, is_for_fid=False)
    if len(train_loader) == 0:
        raise ValueError("Training data loader has no complete minibatch")
    args.max_steps = args.max_steps or args.epochs * len(train_loader)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=args.lr,
                                 betas=args.optimizer_betas, weight_decay=0.0)
    warmup_steps = args.warmup_epochs * len(train_loader)
    if warmup_steps > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-8 / args.lr, end_factor=1.0, total_iters=warmup_steps)
        constant = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=1)
        schedule = torch.optim.lr_scheduler.SequentialLR(
            optimizer, [warmup, constant], milestones=[warmup_steps])
    else:
        schedule = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=1)

    global_step, skip_batches = load_model(args, model, optimizer, schedule)
    args.start_epoch += skip_batches // len(train_loader)
    skip_batches %= len(train_loader)
    if args.distributed:
        model = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False, find_unused_parameters=False)

    writer = None
    if rank == 0 and args.output_dir:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(args.output_dir)
        config = vars(args).copy()
        config.update(loss_variant=LOSS_VARIANT, effective_batch_size=args.batch_size * world_size,
                      torch_version=str(torch.__version__))
        (Path(args.output_dir) / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    logger.info("Learning rate=%g; warmup steps=%d; initial step=%d; final step=%d",
                optimizer.param_groups[0]["lr"], warmup_steps, global_step, args.max_steps)

    compiled_train_step = torch.compile(train_step, disable=not args.compile)
    fid_loader = get_data_loader(args, is_for_fid=True) if args.compute_fid else None
    final_epoch = args.start_epoch
    num_epochs = math.ceil(args.max_steps / len(train_loader))
    for epoch in range(args.start_epoch, num_epochs):
        final_epoch = epoch
        global_step = train_one_epoch(
            model, compiled_train_step, train_loader, optimizer, schedule, device,
            epoch, writer, args, global_step, skip_batches)
        skip_batches = 0
        finished = global_step >= args.max_steps or args.test_run
        periodic_eval = args.eval_frequency > 0 and (epoch + 1) % args.eval_frequency == 0
        if fid_loader is not None and (finished or periodic_eval):
            evaluate_and_record(model, fid_loader, device, epoch, args, global_step, writer)
        if finished:
            break
    else:
        # A completed checkpoint can resume just to repeat its final evaluation.
        if fid_loader is not None:
            evaluate_and_record(model, fid_loader, device, final_epoch, args, global_step, writer)
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    try:
        main(args)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
