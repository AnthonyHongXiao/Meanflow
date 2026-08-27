"""Train OT-coupled MeanFlow with optional drift-gated split distillation."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from copy import deepcopy
import json
import logging
import math
import os
from pathlib import Path
from typing import Dict

import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms as T
from tqdm.auto import tqdm

from coupling import CouplingConfig
from drift_split import DriftSplitConfig
from loss import MDCMeanFlowLoss
from multilevel import MultilevelConfig
from unet import SongUNet


logger = get_logger(__name__)


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


@torch.no_grad()
def copy_model(target: torch.nn.Module, source: torch.nn.Module) -> None:
    target.load_state_dict(unwrap(source).state_dict())


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(unwrap(model).named_parameters())
    for name, parameter in model_params.items():
        ema_params[name].mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)

    ema_buffers = OrderedDict(ema_model.named_buffers())
    for name, buffer in unwrap(model).named_buffers():
        if name in ema_buffers:
            ema_buffers[name].copy_(buffer)


def freeze(model: torch.nn.Module) -> torch.nn.Module:
    model.requires_grad_(False)
    model.eval()
    return model


def create_file_logger(directory: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(directory, "log.txt")),
        ],
        force=True,
    )
    return logging.getLogger("ecmeanflow")


def learning_rate(step: int, base_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    return base_lr


def build_multilevel_config(args: argparse.Namespace) -> MultilevelConfig:
    if args.ref_ratio_threshold <= 0.0:
        raise ValueError("--ref-ratio-threshold must be positive")
    return MultilevelConfig(
        enabled=args.multilevel,
        probability=args.ref_probability,
        warmup_steps=args.ref_warmup_steps,
        ramp_steps=args.ref_ramp_steps,
        weight=args.ref_weight,
        min_gap=args.ref_min_gap,
        gate=args.ref_gate,
        gate_margin=math.log(args.ref_ratio_threshold),
        gate_temperature=args.ref_temperature,
        gate_threshold=args.ref_gate_threshold,
        adaptive_p=args.ref_adaptive_p,
        adaptive_c=args.ref_adaptive_c,
        normalization=args.ref_normalization,
        target=args.ref_target,
        richardson_clip=args.ref_richardson_clip,
    )


def build_drift_split_config(args: argparse.Namespace) -> DriftSplitConfig:
    return DriftSplitConfig(
        enabled=args.drift_split,
        probability=args.drift_probability,
        warmup_steps=args.drift_warmup_steps,
        ramp_steps=args.drift_ramp_steps,
        weight=args.drift_weight,
        min_gap=args.drift_min_gap,
        gate=args.drift_gate,
        trust_margin=args.drift_trust_margin,
        gate_temperature=args.drift_temperature,
        midpoint_min=args.drift_midpoint_min,
        midpoint_max=args.drift_midpoint_max,
        num_candidates=args.drift_candidates,
        selection=args.drift_selection,
        selection_temperature=args.drift_selection_temperature,
        objective=args.drift_objective,
        rank_weight=args.drift_rank_weight,
        align_weight=args.drift_align_weight,
        path_gate=args.drift_path_gate,
    )


def reduce_metrics(accelerator: Accelerator, metrics: Dict[str, torch.Tensor]) -> Dict[str, float]:
    reduced: Dict[str, float] = {}
    for name, value in metrics.items():
        if not torch.is_tensor(value):
            value = torch.as_tensor(value, device=accelerator.device)
        reduced[name] = accelerator.gather(value.detach().float().reshape(1)).mean().item()
    return reduced


def save_checkpoint(
    path: str,
    accelerator: Accelerator,
    model: torch.nn.Module,
    ema: torch.nn.Module,
    graph: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    global_step: int,
) -> None:
    checkpoint = {
        "model": accelerator.unwrap_model(model).state_dict(),
        "ema": ema.state_dict(),
        "graph": graph.state_dict(),
        "opt": optimizer.state_dict(),
        "args": vars(args),
        "steps": global_step,
    }
    accelerator.save(checkpoint, path)


def main(args: argparse.Namespace) -> None:
    project_config = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=Path(args.output_dir, args.logging_dir),
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_config=project_config,
    )
    device = accelerator.device
    set_seed(args.seed + accelerator.process_index)
    torch.backends.cudnn.benchmark = True
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    save_dir = os.path.join(args.output_dir, args.exp_name)
    checkpoint_dir = os.path.join(save_dir, "checkpoints")
    run_logger = None
    if accelerator.is_main_process:
        os.makedirs(checkpoint_dir, exist_ok=True)
        with open(os.path.join(save_dir, "args.json"), "w", encoding="utf-8") as handle:
            json.dump(vars(args), handle, indent=2)
        run_logger = create_file_logger(save_dir)
        run_logger.info("Experiment directory: %s", save_dir)

    model = SongUNet(
        img_resolution=args.resolution,
        in_channels=3,
        out_channels=3,
    ).to(device)
    if args.channels_last:
        model.to(memory_format=torch.channels_last)

    ema = freeze(deepcopy(model).to(device))
    graph = freeze(deepcopy(model).to(device))
    copy_model(ema, model)
    copy_model(graph, model)

    multilevel_config = build_multilevel_config(args)
    drift_split_config = build_drift_split_config(args)
    loss_fn = MDCMeanFlowLoss(
        path_type=args.path_type,
        weighting=args.weighting,
        time_sampler=args.time_sampler,
        time_mu=args.time_mu,
        time_sigma=args.time_sigma,
        ratio_r_not_equal_t=args.ratio_r_not_equal_t,
        adaptive_p=args.adaptive_p,
        label_dropout_prob=0.0,
        objective=args.base_objective,
        imf_velocity_weight=args.imf_velocity_weight,
        coupling=CouplingConfig(
            method=args.coupling,
            cost=args.coupling_cost,
            normalize_cost=args.ot_normalize_cost,
            fisher_base_cost=args.fisher_base_cost,
            fisher_warmup_steps=args.fisher_warmup_steps,
            fisher_ramp_steps=args.fisher_ramp_steps,
            fisher_probability=args.fisher_probability,
            fisher_alpha=args.fisher_alpha,
            fisher_confidence_temperature=args.fisher_confidence_temperature,
            fisher_feature_temperature=args.fisher_feature_temperature,
            fisher_pool_size=args.fisher_pool_size,
            fisher_midpoint=args.fisher_midpoint,
            fisher_consistency_weight=args.fisher_consistency_weight,
        ),
        drift_split=drift_split_config,
        multilevel=multilevel_config,
    )

    optimizer_kwargs = dict(
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )
    if args.fused_optimizer and device.type == "cuda":
        optimizer_kwargs["fused"] = True
    optimizer = torch.optim.Adam(model.parameters(), **optimizer_kwargs)

    transform = T.Compose(
        [
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )
    dataset = datasets.CIFAR10(
        root=args.data_dir, train=True, download=True, transform=transform
    )
    if args.batch_size % accelerator.num_processes != 0:
        raise ValueError("--batch-size must be divisible by the number of processes")
    local_batch_size = args.batch_size // accelerator.num_processes
    dataloader = DataLoader(
        dataset,
        batch_size=local_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    steps_per_epoch = math.ceil(
        len(dataloader)
        / accelerator.num_processes
        / args.gradient_accumulation_steps
    )
    max_steps = args.max_train_steps or args.epochs * steps_per_epoch

    global_step = 0
    if args.resume_step > 0:
        checkpoint_path = os.path.join(
            checkpoint_dir, f"{args.resume_step:07d}.pt"
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        graph.load_state_dict(checkpoint.get("graph", checkpoint["ema"]))
        optimizer.load_state_dict(checkpoint["opt"])
        global_step = int(checkpoint["steps"])
        del checkpoint

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    model.train()
    ema.eval()
    graph.eval()

    if accelerator.is_main_process:
        run_logger.info("Parameters: %s", f"{sum(p.numel() for p in unwrap(model).parameters()):,}")
        run_logger.info("Base objective: %s", args.base_objective)
        run_logger.info("Coupling: method=%s cost=%s", args.coupling, args.coupling_cost)
        run_logger.info("Coupling config: %s", loss_fn.coupling)
        run_logger.info("Drift-split config: %s", drift_split_config)
        run_logger.info("Multilevel config: %s", multilevel_config)
        run_logger.info("Maximum optimizer steps: %d", max_steps)

    progress = tqdm(
        total=max_steps,
        initial=global_step,
        desc="ECMeanFlow CIFAR-10",
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True,
    )
    last_saved_step = -1
    grad_norm = torch.zeros((), device=device)
    window_steps = 0
    window_branches = 0.0
    window_drift_branches = 0.0
    window_sums = {
        "loss": 0.0,
        "base_loss": 0.0,
        "ot_cost": 0.0,
        "independent_cost": 0.0,
        "ot_relative_gain": 0.0,
        "ot_solve_ms": 0.0,
        "coupling_base_cost": 0.0,
        "coupling_fisher_cost": 0.0,
        "coupling_fisher_schedule": 0.0,
        "coupling_fisher_alpha": 0.0,
        "coupling_fisher_confidence": 0.0,
        "coupling_fisher_defect": 0.0,
        "coupling_fisher_active": 0.0,
        "fisher_consistency_loss": 0.0,
        "fisher_consistency_weight": 0.0,
        "drift_lambda": 0.0,
        "drift_split_loss": 0.0,
        "drift_rank_loss": 0.0,
        "drift_align_loss": 0.0,
        "direct_ref_error": 0.0,
        "split_ref_error": 0.0,
        "teacher_direct_ref_error": 0.0,
        "teacher_advantage": 0.0,
        "path_advantage": 0.0,
        "drift_gate_mean": 0.0,
        "drift_gate_pass_rate": 0.0,
        "drift_student_pass_rate": 0.0,
        "drift_path_pass_rate": 0.0,
        "bellman_path_cost": 0.0,
        "bellman_path_entropy": 0.0,
        "bellman_best_fraction": 0.0,
        "bellman_candidate_spread": 0.0,
        "bellman_emphasis_mean": 0.0,
        "bellman_emphasis_active_mean": 0.0,
        "bellman_base_weight_mean": 0.0,
        "refinement_lambda": 0.0,
        "refinement_loss": 0.0,
        "defect_1_2": 0.0,
        "defect_2_4": 0.0,
        "gate_mean": 0.0,
        "gate_pass_rate": 0.0,
        "estimated_order": 0.0,
    }

    while global_step < max_steps:
        for images, _ in dataloader:
            images = images.to(device, non_blocking=True)
            if args.channels_last:
                images = images.contiguous(memory_format=torch.channels_last)

            current_lr = learning_rate(global_step, args.learning_rate, args.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            with accelerator.accumulate(model):
                # Keep the unwrapped EMA/graph teacher in the same autocast
                # regime as the prepared online model.
                with accelerator.autocast():
                    loss, metrics = loss_fn(
                        model,
                        images,
                        teacher_model=graph,
                        global_step=global_step,
                    )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if accelerator.sync_gradients:
                    update_ema(ema, model, args.ema_decay)
                    update_ema(graph, model, args.teacher_ema_decay)

            if accelerator.sync_gradients:
                global_step += 1
                progress.update(1)
                if (
                    args.graph_refresh_steps > 0
                    and global_step % args.graph_refresh_steps == 0
                ):
                    copy_model(graph, ema)

                logs = reduce_metrics(accelerator, metrics)
                logs["grad_norm"] = float(grad_norm)
                logs["lr"] = current_lr
                window_steps += 1
                window_sums["loss"] += logs["loss"]
                window_sums["base_loss"] += logs["base_loss"]
                for key in (
                    "ot_cost",
                    "independent_cost",
                    "ot_relative_gain",
                    "ot_solve_ms",
                    "coupling_base_cost",
                    "coupling_fisher_cost",
                    "coupling_fisher_schedule",
                    "coupling_fisher_alpha",
                    "coupling_fisher_confidence",
                    "coupling_fisher_defect",
                    "coupling_fisher_active",
                    "fisher_consistency_loss",
                    "fisher_consistency_weight",
                    "drift_lambda",
                    "bellman_base_weight_mean",
                ):
                    window_sums[key] += logs[key]
                window_sums["refinement_lambda"] += logs["refinement_lambda"]
                branch_value = logs["refinement_branch"]
                window_branches += branch_value
                if branch_value > 0.5:
                    for key in (
                        "refinement_loss",
                        "defect_1_2",
                        "defect_2_4",
                        "gate_mean",
                        "gate_pass_rate",
                        "estimated_order",
                    ):
                        window_sums[key] += logs[key]
                drift_branch_value = logs["drift_branch"]
                window_drift_branches += drift_branch_value
                if drift_branch_value > 0.5:
                    for key in (
                        "drift_split_loss",
                        "drift_rank_loss",
                        "drift_align_loss",
                        "direct_ref_error",
                        "split_ref_error",
                        "teacher_direct_ref_error",
                        "teacher_advantage",
                        "path_advantage",
                        "drift_gate_mean",
                        "drift_gate_pass_rate",
                        "drift_student_pass_rate",
                        "drift_path_pass_rate",
                        "bellman_path_cost",
                        "bellman_path_entropy",
                        "bellman_best_fraction",
                        "bellman_candidate_spread",
                        "bellman_emphasis_mean",
                        "bellman_emphasis_active_mean",
                    ):
                        window_sums[key] += logs[key]
                progress.set_postfix(
                    loss=f"{logs['loss']:.4f}",
                    drift=f"{logs['drift_split_loss']:.4f}",
                    trust=f"{logs['drift_gate_pass_rate']:.2f}",
                )

                if global_step % args.log_every == 0:
                    step_denominator = max(window_steps, 1)
                    branch_denominator = max(window_branches, 1.0)
                    drift_denominator = max(window_drift_branches, 1.0)
                    if accelerator.is_main_process:
                        run_logger.info(
                            "step=%d loss=%.6f base=%.6f ot=%.3f ind=%.3f "
                            "ot_gain=%.3f ot_ms=%.2f cbase=%.3f cfish=%.3f "
                            "fsched=%.3f falpha=%.3f fconf=%.3f fdef=%.5f "
                            "factive=%.3f fcons=%.6f fw=%.4f "
                            "drift=%.6f rank=%.6f "
                            "align=%.6f lambda=%.4f Eonline=%.5f Etdirect=%.5f "
                            "Esplit=%.5f sadv=%.5f padv=%.5f trust=%.3f "
                            "pass=%.3f spass=%.3f ppass=%.3f bcost=%.5f "
                            "bent=%.3f bk=%.3f bspread=%.5f bemph=%.3f "
                            "bactive=%.3f bw=%.3f drift_branch=%.3f "
                            "ref=%.6f ref_branch=%.3f window=%d lr=%.7f",
                            global_step,
                            window_sums["loss"] / step_denominator,
                            window_sums["base_loss"] / step_denominator,
                            window_sums["ot_cost"] / step_denominator,
                            window_sums["independent_cost"] / step_denominator,
                            window_sums["ot_relative_gain"] / step_denominator,
                            window_sums["ot_solve_ms"] / step_denominator,
                            window_sums["coupling_base_cost"] / step_denominator,
                            window_sums["coupling_fisher_cost"] / step_denominator,
                            window_sums["coupling_fisher_schedule"] / step_denominator,
                            window_sums["coupling_fisher_alpha"] / step_denominator,
                            window_sums["coupling_fisher_confidence"] / step_denominator,
                            window_sums["coupling_fisher_defect"] / step_denominator,
                            window_sums["coupling_fisher_active"] / step_denominator,
                            window_sums["fisher_consistency_loss"] / step_denominator,
                            window_sums["fisher_consistency_weight"] / step_denominator,
                            window_sums["drift_split_loss"] / drift_denominator,
                            window_sums["drift_rank_loss"] / drift_denominator,
                            window_sums["drift_align_loss"] / drift_denominator,
                            window_sums["drift_lambda"] / step_denominator,
                            window_sums["direct_ref_error"] / drift_denominator,
                            window_sums["teacher_direct_ref_error"] / drift_denominator,
                            window_sums["split_ref_error"] / drift_denominator,
                            window_sums["teacher_advantage"] / drift_denominator,
                            window_sums["path_advantage"] / drift_denominator,
                            window_sums["drift_gate_mean"] / drift_denominator,
                            window_sums["drift_gate_pass_rate"] / drift_denominator,
                            window_sums["drift_student_pass_rate"] / drift_denominator,
                            window_sums["drift_path_pass_rate"] / drift_denominator,
                            window_sums["bellman_path_cost"] / drift_denominator,
                            window_sums["bellman_path_entropy"] / drift_denominator,
                            window_sums["bellman_best_fraction"] / drift_denominator,
                            window_sums["bellman_candidate_spread"] / drift_denominator,
                            window_sums["bellman_emphasis_mean"] / drift_denominator,
                            window_sums["bellman_emphasis_active_mean"] / drift_denominator,
                            window_sums["bellman_base_weight_mean"] / step_denominator,
                            window_drift_branches / step_denominator,
                            window_sums["refinement_loss"] / branch_denominator,
                            window_branches / step_denominator,
                            window_steps,
                            current_lr,
                        )
                    window_steps = 0
                    window_branches = 0.0
                    window_drift_branches = 0.0
                    for key in window_sums:
                        window_sums[key] = 0.0

                should_save = (
                    global_step % args.checkpointing_steps == 0
                    or (args.save_final and global_step >= max_steps)
                )
                if should_save and global_step != last_saved_step:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        path = os.path.join(checkpoint_dir, f"{global_step:07d}.pt")
                        save_checkpoint(
                            path, accelerator, model, ema, graph, optimizer, args, global_step
                        )
                        run_logger.info("Saved checkpoint: %s", path)
                    last_saved_step = global_step

            if global_step >= max_steps:
                break

    progress.close()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        run_logger.info("Training complete")
    accelerator.end_training()


def parse_args(input_args=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ECMeanFlow CIFAR-10 training")
    parser.add_argument("--output-dir", type=str, default="work_dir")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--logging-dir", type=str, default="logs")
    parser.add_argument("--resume-step", type=int, default=0)
    parser.add_argument("--checkpointing-steps", type=int, default=10_000)
    parser.add_argument("--save-final", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=100)

    parser.add_argument("--data-dir", type=str, default="data/cifar")
    parser.add_argument("--resolution", type=int, default=32, choices=[32])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)

    parser.add_argument("--epochs", type=int, default=19_200)
    parser.add_argument("--max-train-steps", type=int, default=800_000)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--warmup-steps", type=int, default=10_000)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--adam-weight-decay", type=float, default=0.0)
    parser.add_argument("--adam-epsilon", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.99995)
    parser.add_argument(
        "--teacher-ema-decay",
        type=float,
        default=0.999,
        help="EMA decay for the online split teacher; separate from evaluation EMA",
    )
    parser.add_argument(
        "--graph-refresh-steps",
        type=int,
        default=0,
        help="legacy optional hard refresh of the teacher from evaluation EMA",
    )

    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--fused-optimizer", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--path-type", choices=["linear", "cosine"], default="linear")
    parser.add_argument("--weighting", choices=["uniform", "adaptive"], default="adaptive")
    parser.add_argument("--time-sampler", choices=["uniform", "logit_normal"], default="logit_normal")
    parser.add_argument("--time-mu", type=float, default=-2.0)
    parser.add_argument("--time-sigma", type=float, default=2.0)
    parser.add_argument("--ratio-r-not-equal-t", type=float, default=0.75)
    parser.add_argument("--adaptive-p", type=float, default=0.75)
    parser.add_argument("--base-objective", choices=["meanflow", "imf"], default="meanflow")
    parser.add_argument("--imf-velocity-weight", type=float, default=1.0)

    parser.add_argument(
        "--coupling", choices=["independent", "ot"], default="ot"
    )
    parser.add_argument(
        "--coupling-cost",
        choices=["euclidean", "angular", "teacher_fisher", "split_fisher"],
        default="euclidean",
        help="cost used by the exact balanced minibatch assignment",
    )
    parser.add_argument(
        "--ot-normalize-cost", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--fisher-base-cost", choices=["euclidean", "angular"], default="angular"
    )
    parser.add_argument("--fisher-warmup-steps", type=int, default=1_000)
    parser.add_argument("--fisher-ramp-steps", type=int, default=1_000)
    parser.add_argument("--fisher-probability", type=float, default=1.0)
    parser.add_argument("--fisher-alpha", type=float, default=0.5)
    parser.add_argument("--fisher-confidence-temperature", type=float, default=0.25)
    parser.add_argument("--fisher-feature-temperature", type=float, default=0.5)
    parser.add_argument("--fisher-pool-size", type=int, default=8)
    parser.add_argument("--fisher-midpoint", type=float, default=0.5)
    parser.add_argument("--fisher-consistency-weight", type=float, default=0.0)

    parser.add_argument(
        "--drift-split", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--drift-probability", type=float, default=0.125)
    parser.add_argument("--drift-warmup-steps", type=int, default=2_000)
    parser.add_argument("--drift-ramp-steps", type=int, default=4_000)
    parser.add_argument("--drift-weight", type=float, default=0.50)
    parser.add_argument("--drift-min-gap", type=float, default=0.05)
    parser.add_argument("--drift-gate", choices=["soft", "hard", "none"], default="soft")
    parser.add_argument("--drift-trust-margin", type=float, default=0.0)
    parser.add_argument("--drift-temperature", type=float, default=0.05)
    parser.add_argument("--drift-midpoint-min", type=float, default=0.20)
    parser.add_argument("--drift-midpoint-max", type=float, default=0.80)
    parser.add_argument(
        "--drift-candidates",
        type=int,
        default=4,
        help="number of intermediate nodes in the two-edge Bellman relaxation",
    )
    parser.add_argument(
        "--drift-selection", choices=["hard", "soft"], default="hard"
    )
    parser.add_argument("--drift-selection-temperature", type=float, default=0.01)
    parser.add_argument(
        "--drift-objective",
        choices=["reweight", "distill"],
        default="reweight",
        help="reweight preserves the MeanFlow target; distill matches the selected path",
    )
    parser.add_argument("--drift-rank-weight", type=float, default=0.25)
    parser.add_argument("--drift-align-weight", type=float, default=1.0)
    parser.add_argument(
        "--drift-path-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "require the EMA teacher's split path to beat its own direct path "
            "before distilling the split endpoint"
        ),
    )

    parser.add_argument("--multilevel", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ref-probability", type=float, default=0.15)
    parser.add_argument("--ref-warmup-steps", type=int, default=20_000)
    parser.add_argument("--ref-ramp-steps", type=int, default=20_000)
    parser.add_argument("--ref-weight", type=float, default=0.10)
    parser.add_argument("--ref-min-gap", type=float, default=0.05)
    parser.add_argument("--ref-gate", choices=["soft", "hard", "none"], default="soft")
    parser.add_argument("--ref-ratio-threshold", type=float, default=2.0)
    parser.add_argument("--ref-temperature", type=float, default=0.25)
    parser.add_argument("--ref-gate-threshold", type=float, default=0.5)
    parser.add_argument("--ref-adaptive-p", type=float, default=1.0)
    parser.add_argument("--ref-adaptive-c", type=float, default=1e-3)
    parser.add_argument(
        "--ref-normalization",
        choices=["conditional", "mass"],
        default="conditional",
        help=(
            "conditional averages over trusted samples; mass preserves gate "
            "confidence and attenuates the auxiliary update when few samples pass"
        ),
    )
    parser.add_argument("--ref-target", choices=["y4", "richardson"], default="y4")
    parser.add_argument("--ref-richardson-clip", type=float, default=1.0)
    return parser.parse_args(input_args)


if __name__ == "__main__":
    main(parse_args())
