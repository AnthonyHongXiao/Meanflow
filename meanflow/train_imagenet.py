"""Train ECMeanFlow on VAE-encoded ImageNet latents."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset import LMDBLatentsDataset
from loss import MDCMeanFlowLoss
from sit import SiT_models
from train import (
    build_multilevel_config,
    copy_model,
    create_file_logger,
    freeze,
    learning_rate,
    reduce_metrics,
    save_checkpoint,
    unwrap,
    update_ema,
)


def main(args: argparse.Namespace) -> None:
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_config=ProjectConfiguration(
            project_dir=args.output_dir,
            logging_dir=Path(args.output_dir, args.logging_dir),
        ),
    )
    device = accelerator.device
    set_seed(args.seed + accelerator.process_index)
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

    if args.resolution % 8:
        raise ValueError("ImageNet resolution must be divisible by eight")
    model = SiT_models[args.model](
        input_size=args.resolution // 8,
        num_classes=args.num_classes,
        use_cfg=args.cfg_prob > 0.0,
        fused_attn=False,  # PyTorch JVP is not compatible with fused attention here.
        qk_norm=False,
    ).to(device)
    ema = freeze(deepcopy(model).to(device))
    graph = freeze(deepcopy(model).to(device))
    copy_model(ema, model)
    copy_model(graph, model)

    multilevel = build_multilevel_config(args)
    loss_fn = MDCMeanFlowLoss(
        path_type=args.path_type,
        weighting=args.weighting,
        time_sampler=args.time_sampler,
        time_mu=args.time_mu,
        time_sigma=args.time_sigma,
        ratio_r_not_equal_t=args.ratio_r_not_equal_t,
        adaptive_p=args.adaptive_p,
        label_dropout_prob=args.cfg_prob,
        cfg_omega=args.cfg_omega,
        cfg_kappa=args.cfg_kappa,
        cfg_min_t=args.cfg_min_t,
        cfg_max_t=args.cfg_max_t,
        objective=args.base_objective,
        imf_velocity_weight=args.imf_velocity_weight,
        multilevel=multilevel,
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

    dataset = LMDBLatentsDataset(args.data_dir, flip_prob=0.5)
    if args.batch_size % accelerator.num_processes:
        raise ValueError("--batch-size must be divisible by the number of processes")
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size // accelerator.num_processes,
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
        checkpoint_path = os.path.join(checkpoint_dir, f"{args.resume_step:07d}.pt")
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

    latent_scale = torch.tensor([0.18215] * 4, device=device).view(1, 4, 1, 1)
    latent_bias = torch.zeros_like(latent_scale)
    if accelerator.is_main_process:
        run_logger.info("Parameters: %s", f"{sum(p.numel() for p in unwrap(model).parameters()):,}")
        run_logger.info("Base objective: %s", args.base_objective)
        run_logger.info("Multilevel config: %s", multilevel)

    progress = tqdm(
        total=max_steps,
        initial=global_step,
        desc="ECMeanFlow ImageNet",
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True,
    )
    grad_norm = torch.zeros((), device=device)
    last_saved_step = -1

    while global_step < max_steps:
        for moments, labels in dataloader:
            moments = moments.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad():
                posterior = DiagonalGaussianDistribution(moments)
                images = posterior.sample() * latent_scale + latent_bias

            current_lr = learning_rate(global_step, args.learning_rate, args.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            with accelerator.accumulate(model):
                with accelerator.autocast():
                    loss, metrics = loss_fn(
                        model,
                        images,
                        {"y": labels},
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

            if accelerator.sync_gradients:
                global_step += 1
                progress.update(1)
                if args.graph_refresh_steps > 0 and global_step % args.graph_refresh_steps == 0:
                    copy_model(graph, ema)

                logs = reduce_metrics(accelerator, metrics)
                progress.set_postfix(
                    loss=f"{logs['loss']:.4f}",
                    ref=f"{logs['refinement_loss']:.4f}",
                    gate=f"{logs['gate_mean']:.2f}",
                )
                if accelerator.is_main_process and global_step % args.log_every == 0:
                    run_logger.info(
                        "step=%d loss=%.6f base=%.6f ref=%.6f lambda=%.4f "
                        "d12=%.5f d24=%.5f gate=%.3f pass=%.3f p=%.3f grad=%.3f",
                        global_step,
                        logs["loss"],
                        logs["base_loss"],
                        logs["refinement_loss"],
                        logs["refinement_lambda"],
                        logs["defect_1_2"],
                        logs["defect_2_4"],
                        logs["gate_mean"],
                        logs["gate_pass_rate"],
                        logs["estimated_order"],
                        float(grad_norm),
                    )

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
    parser = argparse.ArgumentParser(description="ECMeanFlow ImageNet training")
    parser.add_argument("--output-dir", type=str, default="work_dir")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--logging-dir", type=str, default="logs")
    parser.add_argument("--resume-step", type=int, default=0)
    parser.add_argument("--checkpointing-steps", type=int, default=50_000)
    parser.add_argument("--save-final", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=100)

    parser.add_argument("--model", type=str, default="SiT-B/4", choices=sorted(SiT_models))
    parser.add_argument("--num-classes", type=int, default=1_000)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--resolution", type=int, default=256, choices=[256, 512])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)

    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=2_500)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--adam-weight-decay", type=float, default=0.0)
    parser.add_argument("--adam-epsilon", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--graph-refresh-steps", type=int, default=1_000)

    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--fused-optimizer", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--path-type", choices=["linear", "cosine"], default="linear")
    parser.add_argument("--weighting", choices=["uniform", "adaptive"], default="adaptive")
    parser.add_argument("--time-sampler", choices=["uniform", "logit_normal"], default="logit_normal")
    parser.add_argument("--time-mu", type=float, default=-0.4)
    parser.add_argument("--time-sigma", type=float, default=1.0)
    parser.add_argument("--ratio-r-not-equal-t", type=float, default=0.25)
    parser.add_argument("--adaptive-p", type=float, default=1.0)
    parser.add_argument("--base-objective", choices=["meanflow", "imf"], default="meanflow")
    parser.add_argument("--imf-velocity-weight", type=float, default=1.0)
    parser.add_argument("--cfg-prob", type=float, default=0.1)
    parser.add_argument("--cfg-omega", type=float, default=3.0)
    parser.add_argument("--cfg-kappa", type=float, default=0.0)
    parser.add_argument("--cfg-min-t", type=float, default=0.0)
    parser.add_argument("--cfg-max-t", type=float, default=1.0)

    parser.add_argument("--multilevel", action=argparse.BooleanOptionalAction, default=True)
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
    parser.add_argument("--ref-target", choices=["y4", "richardson"], default="y4")
    parser.add_argument("--ref-richardson-clip", type=float, default=1.0)
    return parser.parse_args(input_args)


if __name__ == "__main__":
    main(parse_args())
