#!/usr/bin/env python3
"""Single-GPU ImageNet SiT training for the two no-OT Bellman algorithms."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import signal
import time
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from torch.utils.data import DataLoader

from dataset import LMDBLatentsDataset
from imagenet_bellman_ablation_loss import compute_losses
from sit import SiT_models


STOP_REQUESTED = False


def gradient_inner_product(left, right):
    value = torch.zeros((), dtype=torch.float64, device=left[0].device)
    for first, second in zip(left, right):
        value += (first.detach().double() * second.detach().double()).sum()
    return value


def gradient_l2_norm(gradients):
    return gradient_inner_product(gradients, gradients).clamp_min(0).sqrt()


def project_and_cap_auxiliary(
    main_gradients,
    auxiliary_gradients,
    *,
    target_ratio,
    max_weight,
    project_conflicts,
    epsilon=1e-12,
):
    """Project a conflicting auxiliary gradient, then apply a detached ratio cap."""
    main_norm = gradient_l2_norm(main_gradients)
    raw_aux_norm = gradient_l2_norm(auxiliary_gradients)
    raw_dot = gradient_inner_product(main_gradients, auxiliary_gradients)
    raw_cos = raw_dot / (main_norm * raw_aux_norm).clamp_min(epsilon)
    conflict = raw_dot < 0
    projected = auxiliary_gradients
    if project_conflicts and bool(conflict.item()):
        coefficient = raw_dot / (main_norm.square() + epsilon)
        projected = [
            auxiliary - coefficient.to(auxiliary.dtype) * main
            for main, auxiliary in zip(main_gradients, auxiliary_gradients)
        ]
    projected_norm = gradient_l2_norm(projected)
    projected_dot = gradient_inner_product(main_gradients, projected)
    projected_cos = projected_dot / (main_norm * projected_norm).clamp_min(epsilon)
    if projected_norm.item() == 0.0:
        weight = torch.zeros_like(main_norm)
    else:
        weight = (target_ratio * main_norm / (projected_norm + epsilon)).clamp(
            min=0.0, max=max_weight
        )
    applied_ratio = weight * projected_norm / (main_norm + epsilon)
    return {
        "gradients": projected,
        "weight": weight.detach(),
        "main_norm": main_norm.detach(),
        "raw_aux_norm": raw_aux_norm.detach(),
        "projected_aux_norm": projected_norm.detach(),
        "raw_cos": raw_cos.detach(),
        "projected_cos": projected_cos.detach(),
        "conflict": conflict.detach().to(torch.float64),
        "applied_ratio": applied_ratio.detach(),
    }


def request_stop(signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"Received signal {signum}; saving at the next optimizer boundary.", flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def create_logger(output_dir: Path):
    logger = logging.getLogger(f"imagenet_teacher.{output_dir.name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        file_handler = logging.FileHandler(output_dir / "train.log")
        file_handler.setFormatter(formatter)
        logger.addHandler(console)
        logger.addHandler(file_handler)
    return logger


@torch.no_grad()
def update_ema(ema_model, model, decay):
    ema_parameters = OrderedDict(ema_model.named_parameters())
    for name, parameter in model.named_parameters():
        ema_parameters[name].mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
    ema_buffers = OrderedDict(ema_model.named_buffers())
    for name, buffer in model.named_buffers():
        ema_buffers[name].copy_(buffer.detach())


def checkpoint_state_dict(payload):
    if isinstance(payload, dict) and "ema" in payload:
        state = payload["ema"]
    elif isinstance(payload, dict) and "net_ema1" in payload:
        state = payload["net_ema1"]
    else:
        state = payload
    if not isinstance(state, dict):
        raise TypeError("Checkpoint does not contain a state dictionary")
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    return state


def load_official_source(path, model, ema):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint_state_dict(payload)
    model.load_state_dict(state, strict=True)
    ema.load_state_dict(state, strict=True)


def checkpoint_payload(model, ema, optimizer, args, step, epoch, elapsed):
    return {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "opt": optimizer.state_dict(),
        "args": vars(args),
        "steps": step,
        "epoch": epoch,
        "elapsed_training_seconds": elapsed,
        "source_checkpoint_sha256": sha256(args.source_checkpoint),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }


def save_checkpoint(output_dir, model, ema, optimizer, args, step, epoch, elapsed):
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint_dir / "checkpoint-last.pt.partial"
    final = checkpoint_dir / "checkpoint-last.pt"
    torch.save(
        checkpoint_payload(model, ema, optimizer, args, step, epoch, elapsed),
        temporary,
    )
    os.replace(temporary, final)
    if args.checkpoint_steps > 0 and (step % args.eval_steps == 0 or step == args.max_steps):
        milestone = checkpoint_dir / f"checkpoint-step{step:07d}.pt"
        if milestone.exists():
            raise FileExistsError(f"Refusing to overwrite {milestone}")
        os.link(final, milestone)
    return final


def restore_checkpoint(path, model, ema, optimizer):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    ema.load_state_dict(payload["ema"], strict=True)
    optimizer.load_state_dict(payload["opt"])
    torch.set_rng_state(payload["torch_rng_state"])
    torch.cuda.set_rng_state(payload["cuda_rng_state"])
    np.random.set_state(payload["numpy_rng_state"])
    random.setstate(payload["python_rng_state"])
    return (
        int(payload["steps"]),
        int(payload["epoch"]),
        float(payload.get("elapsed_training_seconds", 0.0)),
    )


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each isolated lane must expose exactly one GPU")
    if args.batch_size * args.gradient_accumulation_steps != args.effective_batch_size:
        raise ValueError("microbatch * accumulation must equal effective batch size")
    if args.method == "teacher_hinge" and args.bellman_weight <= 0:
        raise ValueError("Teacher hinge requires a positive fixed weight")
    if args.method == "user_map" and args.bellman_weight != args.max_bellman_weight:
        raise ValueError("User-map bellman_weight records its maximum adaptive weight")
    if args.method == "user_map" and args.aux_grad_ratio <= 0:
        raise ValueError("User-map auxiliary gradient ratio must be positive")
    if args.parameterization not in ("velocity", "state"):
        raise ValueError("Unsupported parameterization")

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_root=Path(json.loads((Path(__file__).parent/'protocol.json').read_text())['scratch'])
    slot=tmp_root/output_dir.name
    slot.mkdir(mode=0o700,exist_ok=True)
    link=output_dir/'checkpoints'
    if not link.exists():link.symlink_to(slot,target_is_directory=True)
    assert link.resolve()==slot.resolve()
    (output_dir/'eval').mkdir(exist_ok=True)
    logger = create_logger(output_dir)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    model = SiT_models[args.model](
        input_size=args.resolution // 8,
        num_classes=args.num_classes,
        use_cfg=True,
        learn_sigma=(args.model=="SiT-XL/2"),
        fused_attn=False,
        qk_norm=False,
    ).to(device)
    ema = deepcopy(model).to(device)
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    # Preserve the supplied teacher semantics.  SiT has no stochastic dropout,
    # but train mode is recorded explicitly instead of silently substituting an
    # eval-mode teacher.
    ema.train()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=0.0,
        eps=1e-8,
    )

    global_step = 0
    epoch = 0
    elapsed_before = 0.0
    if args.resume:
        global_step, epoch, elapsed_before = restore_checkpoint(
            args.resume, model, ema, optimizer
        )
        logger.info("Resumed %s at step %d", args.resume, global_step)
    else:
        if sha256(args.source_checkpoint) != args.source_checkpoint_sha256:
            raise ValueError("Official source checkpoint signature mismatch")
        load_official_source(args.source_checkpoint, model, ema)

    dataset = LMDBLatentsDataset(args.data_dir, flip_prob=0.5)
    if len(dataset) != args.expected_samples:
        raise RuntimeError(f"Expected {args.expected_samples:,} images, found {len(dataset):,}")
    updates_per_epoch = len(dataset) // args.effective_batch_size
    epoch = global_step // updates_per_epoch
    training_start_step = global_step
    shuffle = torch.Generator()

    class EpochIndices:
        def __iter__(self):
            limit = updates_per_epoch * args.effective_batch_size
            offset = (global_step % updates_per_epoch) * args.effective_batch_size
            indices = torch.randperm(len(dataset), generator=shuffle).tolist()
            return iter(indices[offset:limit])

    loader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=EpochIndices(),
        generator=torch.Generator().manual_seed(args.seed + global_step),
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0, drop_last=True,
    )

    atomic_json(output_dir / "args.json", vars(args))
    parameters = sum(parameter.numel() for parameter in model.parameters())
    logger.info(
        "START method=%s parameterization=%s model=%s params=%d seed=%d "
        "microbatch=%d accum=%d effective_batch=%d lr=%.8g "
        "bellman_weight=%.6g aux_ratio=%.6g source=%s",
        args.method,
        args.parameterization,
        args.model,
        parameters,
        args.seed,
        args.batch_size,
        args.gradient_accumulation_steps,
        args.effective_batch_size,
        args.learning_rate,
        args.bellman_weight,
        args.aux_grad_ratio,
        args.source_checkpoint_sha256,
    )
    status_path = output_dir / "status.json"
    metrics_path = output_dir / "train_metrics.jsonl"
    train_started = time.monotonic()
    deadline = train_started + max(0.0, args.max_wall_seconds - elapsed_before)
    latent_scale = torch.tensor(0.18215, device=device)
    optimizer.zero_grad(set_to_none=True)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    accumulated_main_gradients = None
    accumulated_auxiliary_gradients = None
    accumulated = {}
    accumulated_microbatches = 0
    window_updates = 0
    window_started = time.monotonic()
    exit_reason = "max_steps"

    try:
        while global_step < args.max_steps and time.monotonic() < deadline:
            shuffle.manual_seed(args.seed + epoch)
            for moments, labels in loader:
                if STOP_REQUESTED or time.monotonic() >= deadline:
                    exit_reason = "signal" if STOP_REQUESTED else "wall_time"
                    break
                moments = moments.to(device, non_blocking=True)
                labels = torch.as_tensor(labels, device=device, dtype=torch.long)
                with torch.no_grad():
                    images = DiagonalGaussianDistribution(moments).sample() * latent_scale
                model.train()
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    total, diagnostics, (main_component, auxiliary_component) = compute_losses(
                        model,
                        ema,
                        images,
                        labels,
                        args,
                    )
                values = torch.stack([value.float() for value in diagnostics.values()])
                if not torch.isfinite(values).all() or not torch.isfinite(total):
                    raise FloatingPointError(f"Nonfinite loss diagnostics: {diagnostics}")
                if args.method == "user_map":
                    main_gradients = torch.autograd.grad(
                        main_component / args.gradient_accumulation_steps,
                        trainable_parameters,
                        retain_graph=True,
                    )
                    auxiliary_gradients = torch.autograd.grad(
                        auxiliary_component / args.gradient_accumulation_steps,
                        trainable_parameters,
                    )
                    if accumulated_main_gradients is None:
                        accumulated_main_gradients = [
                            gradient.detach().clone() for gradient in main_gradients
                        ]
                        accumulated_auxiliary_gradients = [
                            gradient.detach().clone() for gradient in auxiliary_gradients
                        ]
                    else:
                        for destination, gradient in zip(
                            accumulated_main_gradients, main_gradients
                        ):
                            destination.add_(gradient.detach())
                        for destination, gradient in zip(
                            accumulated_auxiliary_gradients, auxiliary_gradients
                        ):
                            destination.add_(gradient.detach())
                else:
                    (total / args.gradient_accumulation_steps).backward()
                accumulated_microbatches += 1
                for key, value in diagnostics.items():
                    accumulated[key] = accumulated.get(key, 0.0) + float(value)
                if accumulated_microbatches < args.gradient_accumulation_steps:
                    continue

                if global_step in (training_start_step,750):
                    head=model.final_layer.linear.weight.grad
                    good=sum(p.grad is not None for p in trainable_parameters)
                    if head is None or (head.float().abs().max().item()==0) or not torch.isfinite(head).all():
                        raise FloatingPointError("Output gradient check failed")
                    logger.info("GRADIENT CHECK step=%s params=%s/%s head_max=%g peak_mem_GB=%.2f",global_step+1,good,len(trainable_parameters),head.abs().max().item(),torch.cuda.max_memory_allocated()/1e9)
                projection = None
                if args.method == "user_map":
                    projection = project_and_cap_auxiliary(
                        accumulated_main_gradients,
                        accumulated_auxiliary_gradients,
                        target_ratio=args.aux_grad_ratio,
                        max_weight=args.max_bellman_weight,
                        project_conflicts=args.project_conflicts,
                    )
                    for parameter, main_gradient, auxiliary_gradient in zip(
                        trainable_parameters,
                        accumulated_main_gradients,
                        projection["gradients"],
                    ):
                        parameter.grad = (
                            main_gradient
                            + projection["weight"].to(main_gradient.dtype)
                            * auxiliary_gradient
                        )

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.max_grad_norm
                )
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Nonfinite gradient norm: {grad_norm.item()}")
                if args.warmup_steps:
                    if global_step < args.warmup_steps:
                        fraction = global_step / args.warmup_steps
                    else:
                        fraction = min(1., (global_step - args.warmup_steps) /
                                       (200_160 - args.warmup_steps - 1))
                        fraction = (1. + math.cos(math.pi * fraction)) / 2.
                    learning_rate = args.floor_lr + (args.learning_rate - args.floor_lr) * fraction
                else:
                    learning_rate = args.learning_rate
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_ema(ema, model, args.ema_decay)
                global_step += 1
                window_updates += 1
                averaged = {
                    key: value / args.gradient_accumulation_steps
                    for key, value in accumulated.items()
                }
                if projection is not None:
                    effective_weight = float(projection["weight"])
                    averaged["effective_bellman_weight"] = effective_weight
                    averaged["weighted_bellman_loss"] = (
                        effective_weight * averaged["bellman_loss"]
                    )
                    averaged["loss"] = (
                        averaged["main_loss"] + averaged["weighted_bellman_loss"]
                    )
                    averaged["main_grad_norm"] = float(projection["main_norm"])
                    averaged["raw_bellman_grad_norm"] = float(
                        projection["raw_aux_norm"]
                    )
                    averaged["projected_bellman_grad_norm"] = float(
                        projection["projected_aux_norm"]
                    )
                    averaged["raw_grad_cos"] = float(projection["raw_cos"])
                    averaged["projected_grad_cos"] = float(
                        projection["projected_cos"]
                    )
                    averaged["gradient_conflict"] = float(projection["conflict"])
                    averaged["applied_aux_grad_ratio"] = float(
                        projection["applied_ratio"]
                    )
                averaged["grad_norm"] = float(grad_norm)
                averaged["learning_rate"] = optimizer.param_groups[0]["lr"]
                accumulated = {}
                accumulated_microbatches = 0
                accumulated_main_gradients = None
                accumulated_auxiliary_gradients = None

                elapsed = elapsed_before + time.monotonic() - train_started
                if global_step % args.log_steps == 0 or global_step == 1:
                    now = time.monotonic()
                    record = {
                        **averaged,
                        "meanflow_loss": averaged["main_loss"],
                        "step": global_step,
                        "epoch": epoch,
                        "elapsed_training_seconds": elapsed,
                        "sec_per_update": (now - window_started) / window_updates,
                        "eta_training_seconds": (args.max_steps - global_step) *
                            (now - train_started) / (global_step - training_start_step),
                        "timestamp": time.time(),
                    }
                    with metrics_path.open("a") as stream:
                        stream.write(json.dumps(record, sort_keys=True) + "\n")
                    logger.info(
                        "step=%d loss=%.6f mf=%.6f bellman=%.6f weighted=%.6f "
                        "weight=%.6f active=%.4f map_gap=%.6f jvp=%.6f "
                        "raw_cos=%.5f projected_cos=%.5f conflict=%.0f "
                        "ratio=%.5f grad=%.5f lr=%.8g sec/update=%.3f elapsed=%.2fh eta=%.2fh",
                        global_step,
                        record["loss"],
                        record["main_loss"],
                        record["bellman_loss"],
                        record["weighted_bellman_loss"],
                        record["effective_bellman_weight"],
                        record["bellman_active_fraction"],
                        record["teacher_gap"],
                        record["jvp_norm"],
                        record["raw_grad_cos"],
                        record["projected_grad_cos"],
                        record["gradient_conflict"],
                        record["applied_aux_grad_ratio"],
                        record["grad_norm"],
                        record["learning_rate"],
                        record["sec_per_update"],
                        elapsed / 3600.0,
                        record["eta_training_seconds"] / 3600.0,
                    )
                    atomic_json(
                        status_path,
                        {
                            "status": "running",
                            "method": args.method,
                            "parameterization": args.parameterization,
                            "step": global_step,
                            "epoch": epoch,
                            "elapsed_training_seconds": elapsed,
                            "last_metrics": record,
                            "pid": os.getpid(),
                            "updated_epoch": time.time(),
                        },
                    )
                    window_started = now
                    window_updates = 0

                if global_step % args.checkpoint_steps == 0:
                    path = save_checkpoint(
                        output_dir, model, ema, optimizer, args,
                        global_step, epoch, elapsed,
                    )
                    logger.info("Saved checkpoint %s", path)
                    while global_step < args.max_steps and not STOP_REQUESTED:
                        pending = sum(1 for f in path.parent.glob("checkpoint-step*.pt")
                                      if not (output_dir/"eval"/f"step-{f.stem[-7:]}.json").exists())
                        if pending < 4:
                            break
                        time.sleep(30)
                if global_step >= args.max_steps:
                    break
            epoch += 1
            if STOP_REQUESTED or time.monotonic() >= deadline:
                break

        elapsed = elapsed_before + time.monotonic() - train_started
        if global_step >= args.max_steps:
            exit_reason = "max_steps"
        elif STOP_REQUESTED:
            exit_reason = "signal"
        else:
            exit_reason = "wall_time"
        if global_step % args.checkpoint_steps:
            final = save_checkpoint(
                output_dir, model, ema, optimizer, args,
                global_step, epoch, elapsed,
            )
        else:
            final = output_dir / "checkpoints/checkpoint-last.pt"
        status = "complete" if global_step == args.max_steps else "stopped"
        atomic_json(
            status_path,
            {
                "status": status,
                "reason": exit_reason,
                "method": args.method,
                "parameterization": args.parameterization,
                "step": global_step,
                "epoch": epoch,
                "elapsed_training_seconds": elapsed,
                "checkpoint": str(final),
                "pid": os.getpid(),
                "updated_epoch": time.time(),
            },
        )
        logger.info(
            "FINISHED status=%s reason=%s step=%d elapsed=%.2fh",
            status, exit_reason, global_step, elapsed / 3600.0,
        )
        if global_step != args.max_steps and not STOP_REQUESTED:
            raise RuntimeError(f"Training stopped at step {global_step}/{args.max_steps}")
    except Exception as error:
        elapsed = elapsed_before + time.monotonic() - train_started
        atomic_json(
            status_path,
            {
                "status": "failed",
                "method": args.method,
                "parameterization": args.parameterization,
                "step": global_step,
                "epoch": epoch,
                "elapsed_training_seconds": elapsed,
                "error": f"{type(error).__name__}: {error}",
                "pid": os.getpid(),
                "updated_epoch": time.time(),
            },
        )
        logger.exception("Training failed")
        raise


def parse_args():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--source-checkpoint-sha256", required=True)
    parser.add_argument("--method", choices=["teacher_hinge", "user_map"], required=True)
    parser.add_argument(
        "--parameterization", choices=["velocity", "state"], required=True
    )
    parser.add_argument("--model", choices=list(SiT_models), default="SiT-B/4")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--effective-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--expected-samples", type=int, default=1_281_167)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--bellman-weight", type=float, required=True)
    parser.add_argument("--aux-grad-ratio", type=float, default=0.03)
    parser.add_argument("--max-bellman-weight", type=float, default=64.0)
    parser.add_argument("--project-conflicts", action="store_true")
    parser.add_argument("--bellman-min-gap", type=float, default=1e-4)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--weighting", choices=["adaptive", "uniform"], default="adaptive")
    parser.add_argument("--adaptive-p", type=float, default=1.0)
    parser.add_argument("--norm-eps", type=float, default=1e-3)
    parser.add_argument("--time-mu", type=float, default=-0.4)
    parser.add_argument("--time-sigma", type=float, default=1.0)
    parser.add_argument("--ratio-r-not-equal-t", type=float, default=0.25)
    parser.add_argument("--cfg-prob", type=float, default=0.1)
    parser.add_argument("--cfg-omega", type=float, default=3.0)
    parser.add_argument("--cfg-kappa", type=float, default=0.0)
    parser.add_argument("--cfg-min-t", type=float, default=0.0)
    parser.add_argument("--cfg-max-t", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--max-wall-seconds", type=float, default=19800)
    parser.add_argument("--log-steps", type=int, default=20)
    parser.add_argument("--checkpoint-steps", type=int, default=1000)
    parser.add_argument("--resume", default="")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
