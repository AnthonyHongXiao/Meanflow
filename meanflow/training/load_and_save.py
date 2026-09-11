# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Licensed under the CC-by-NC license in the root LICENSE file.
# Modified for Bellman-max fine-tuning and reproducible evaluation.
"""Checkpoint initialization (weights only) and resuming (full training state)."""

import logging
from pathlib import Path

import torch

from training.distributed_mode import is_main_process

LOSS_VARIANT = "bellman_velocity_max_linear_v1"


def read_checkpoint(path):
    """Only load trusted training checkpoints; upstream stores an argparse Namespace."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("Expected an upstream checkpoint containing a 'model' state dict")
    saved_args = checkpoint.get("args", {})
    saved_args = saved_args if isinstance(saved_args, dict) else vars(saved_args)
    if saved_args.get("param", "velocity") != "velocity":
        raise ValueError("A state-output checkpoint cannot initialize this velocity model")
    return checkpoint


def initialize_weights(model, checkpoint, prefix):
    """Copy ONE selected source network to the live net and every new EMA net."""
    source = {key[len(prefix) + 1:]: value for key, value in checkpoint["model"].items()
              if key.startswith(prefix + ".")}
    if not source:
        raise ValueError(f"Checkpoint has no '{prefix}.*' weights; refusing a fallback")
    model.net.load_state_dict(source, strict=True)
    for name, network in model.named_children():
        if name.startswith("net_ema"):
            network.load_state_dict(source, strict=True)
    model.num_updates.zero_()
    logging.info("Initialized live network and fresh EMAs strictly from %s; optimizer is NEW", prefix)


def load_model(args, model_without_ddp, optimizer=None, lr_schedule=None):
    if args.init_checkpoint:
        checkpoint = read_checkpoint(args.init_checkpoint)
        initialize_weights(model_without_ddp, checkpoint, args.init_weights)
        args.source_checkpoint = args.init_checkpoint
        return 0, 0

    if not args.resume:
        return 0, 0

    checkpoint = read_checkpoint(args.resume)
    if checkpoint.get("loss_variant") != LOSS_VARIANT and not args.eval_only:
        raise ValueError("Use --init_checkpoint for upstream/old experiments, not --resume")
    model_without_ddp.load_state_dict(checkpoint["model"], strict=True)
    if args.eval_only:
        return checkpoint.get("global_step", 0), 0

    saved = checkpoint["args"]
    saved = saved if isinstance(saved, dict) else vars(saved)
    args.source_checkpoint = saved.get("source_checkpoint", saved.get("init_checkpoint", ""))
    # Changing these would silently turn resuming into a different experiment.
    for name in ("lr", "relax_weight", "batch_size", "seed", "tr_sampler", "ratio",
                 "norm_p", "norm_eps", "relax_min_gap", "dropout", "use_edm_aug",
                 "P_mean_t", "P_std_t", "P_mean_r", "P_std_r", "ema_decay",
                 "ema_decays", "ema_period", "world_size", "num_workers", "warmup_epochs"):
        if saved.get(name) != getattr(args, name):
            raise ValueError(f"Resume config differs for {name}; use the original run flags")
    optimizer.load_state_dict(checkpoint["optimizer"])
    lr_schedule.load_state_dict(checkpoint["lr_schedule"])
    args.start_epoch = checkpoint["epoch"]
    logging.info("Resumed %s at optimizer step %s", args.resume, checkpoint["global_step"])
    return checkpoint["global_step"], checkpoint["batch_in_epoch"]


def save_model(args, epoch, model_without_ddp, optimizer, lr_schedule,
               global_step, batch_in_epoch):
    if not is_main_process() or not args.output_dir:
        return
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model": model_without_ddp.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_schedule": lr_schedule.state_dict(),
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "global_step": global_step,
        "args": vars(args).copy(),
        "loss_variant": LOSS_VARIANT,
    }
    # Write numbered checkpoints atomically; keep a cheap hard link to the latest.
    destination = directory / f"checkpoint-step{global_step:07d}.pth"
    temporary = destination.with_suffix(".partial")
    torch.save(checkpoint, temporary)
    temporary.replace(destination)
    latest_tmp = directory / "checkpoint-last.partial"
    if latest_tmp.exists():
        latest_tmp.unlink()
    try:
        latest_tmp.hardlink_to(destination)
    except OSError:
        # Filesystems without hard-link support still get a recoverable last checkpoint.
        import shutil
        shutil.copyfile(destination, latest_tmp)
    latest_tmp.replace(directory / "checkpoint-last.pth")
    logging.info("Saved checkpoint at step %d to %s", global_step, destination)
