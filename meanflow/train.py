import argparse
from copy import deepcopy
import logging
import os
from pathlib import Path
from collections import OrderedDict
import json
import torchvision
import torchvision.transforms as T
import torch
import torch.utils.checkpoint
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed

from unet import SongUNet
from loss import MeanFlowRelaxLoss

import time

logger = get_logger(__name__)


def get_lr(step, learning_rate, warmup_steps):
    """
    Get learning rate with linear warmup
    """
    if warmup_steps > 0 and step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    else:
        return learning_rate


def unwrap_model_wrappers(model):
    """Return the underlying module for DDP, Accelerate, and torch.compile wrappers."""
    while True:
        if hasattr(model, "module"):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
        else:
            return model


@torch.no_grad()
def update_ema(ema_model, model, decay=0.99995):
    """Step the EMA model towards the current model."""
    source_model = unwrap_model_wrappers(model)
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(source_model.named_parameters())

    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    # Set accelerator
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=logging_dir
        )

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_config=accelerator_project_config,
    )
    torch.backends.cudnn.benchmark = True
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        save_dir = os.path.join(args.output_dir, args.exp_name)
        os.makedirs(save_dir, exist_ok=True)
        args_dict = vars(args)
        # Save to a JSON file
        json_dir = os.path.join(save_dir, "args.json")
        with open(json_dir, 'w') as f:
            json.dump(args_dict, f, indent=4)
        checkpoint_dir = f"{save_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(save_dir)
        logger.info(f"Experiment directory created at {save_dir}")

        # Log all args for reference
        logger.info("Training arguments:")
        for arg, value in sorted(args_dict.items()):
            logger.info(f"  {arg}: {value}")

    device = accelerator.device
    if torch.backends.mps.is_available():
        accelerator.native_amp = False
    if args.seed is not None:
        set_seed(args.seed + accelerator.process_index)

    model = SongUNet(img_resolution=32,
            in_channels=3,
            out_channels=3
    )

    model = model.to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)
    graph_model = None

    # ### %%%% ALGORITHM SWITCH: all four study arms use this same training loop.
    # MeanFlow sets relax_weight=0; Bellman 1/2/3 differ only through the loss
    # version and the explicit midpoint/target/teacher settings below.
    loss_fn = MeanFlowRelaxLoss(
        path_type=args.path_type,
        # Add MeanFlow specific parameters
        weighting=args.weighting,
        time_sampler=args.time_sampler,
        time_mu=args.time_mu,
        time_sigma=args.time_sigma,
        ratio_r_not_equal_t=args.ratio_r_not_equal_t,
        adaptive_p=args.adaptive_p,
        main_weight=args.main_weight,
        relax_weight=args.relax_weight,
        relax_margin=args.relax_margin,
        bellman_version=args.bellman_version,
        bellman_midpoints=args.bellman_midpoints,
        bellman_target_mix=args.bellman_target_mix,
    )
    if accelerator.is_main_process:
        logger.info(f"UNet Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup optimizer
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
        fused=args.fused_optimizer and device.type == "cuda",
    )

    # Setup data:
    train_dataset = torchvision.datasets.CIFAR10(
        root=args.data_dir,
        train=True,
        download=True,
        transform=T.Compose([T.RandomHorizontalFlip(),T.ToTensor(), T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])]),
    )

    local_batch_size = int(args.batch_size // accelerator.num_processes)
    loader_kwargs = {
        "batch_size": local_batch_size,
        "shuffle": True,
        "drop_last": True,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    train_dataloader = DataLoader(train_dataset, **loader_kwargs)
    if accelerator.is_main_process:
        logger.info(f"Dataset contains {len(train_dataset):,} images")
        if args.warmup_steps > 0:
            logger.info(f"Using linear warmup for {args.warmup_steps} steps")
    steps_per_epoch = len(train_dataloader) // accelerator.gradient_accumulation_steps
    if args.max_train_steps is None:
        args.max_train_steps = args.epochs * steps_per_epoch // accelerator.num_processes
    # Prepare models for training:
    update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode

    # resume:
    global_step = 0
    graph_state = None
    if args.resume_step > 0:
        ckpt_name = str(args.resume_step).zfill(7) +'.pt'
        ckpt = torch.load(
            f'{os.path.join(args.output_dir, args.exp_name)}/checkpoints/{ckpt_name}',
            map_location="cpu",
            weights_only=False,  # Trusted checkpoint generated by this training script.
            )
        model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        optimizer.load_state_dict(ckpt['opt'])
        global_step = ckpt['steps']
        graph_state = ckpt.get('graph')
        del ckpt

    # ### %%%% BELLMAN 2/3 TEACHER: create the third (graph) model only when the
    # selected objective needs it.  Bellman 1.0 normally uses only the live EMA.
    if args.relax_weight > 0 and (
        args.bellman_version != "bellman1"
        or args.bellman1_delayed_teacher
    ):
        # ShortDF's graph model is a delayed copy, separate from the live EMA.
        graph_model = deepcopy(ema).to(device).eval()
        if graph_state is not None:
            graph_model.load_state_dict(graph_state)
        requires_grad(graph_model, False)

    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )
    initial_step = global_step
    training_started = time.time()
    graph_last_refresh = global_step
    graph_refresh_count = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )
    grad_norm = torch.tensor(0.).to(device)
    for epoch in range(args.epochs):
        model.train()
        for images, _ in train_dataloader:
            images = images.to(device, non_blocking=True)
            if args.channels_last:
                images = images.contiguous(memory_format=torch.channels_last)

            # Update learning rate with warmup
            current_lr = get_lr(global_step, args.learning_rate, args.warmup_steps)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

            with accelerator.accumulate(model):
                loss_dict = loss_fn(
                    model,
                    images,
                    ema_model=ema,
                    graph_model=graph_model,
                )
                loss = loss_dict["total_loss"]

                ## optimization
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_to_clip = model.parameters()
                    grad_norm = accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if accelerator.sync_gradients:
                    update_ema(ema, model)

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                # ### %%%% BELLMAN 3.0 CHANGE: refresh the delayed graph from
                # the live EMA every N steps.  The final setting used N=1000;
                # N=0 keeps Bellman 2.0's graph frozen for exact comparison.
                if (
                    graph_model is not None
                    and args.graph_refresh_steps > 0
                    and (global_step - graph_last_refresh)
                    >= args.graph_refresh_steps
                ):
                    graph_model.load_state_dict(ema.state_dict())
                    graph_last_refresh = global_step
                    graph_refresh_count += 1
                    if accelerator.is_main_process:
                        logger.info(
                            f"Refreshed graph model from EMA at step {global_step} "
                            f"(count={graph_refresh_count})"
                        )
            if accelerator.sync_gradients and (
                (global_step % args.checkpointing_steps == 0 and global_step > 0)
                or global_step >= args.max_train_steps
            ):
                if accelerator.is_main_process:
                    checkpoint_model = unwrap_model_wrappers(accelerator.unwrap_model(model))
                    checkpoint = {
                        "model": checkpoint_model.state_dict(),
                        "ema": ema.state_dict(),
                        "graph": (
                            graph_model.state_dict()
                            if graph_model is not None
                            else None
                        ),
                        "opt": optimizer.state_dict(),
                        "args": vars(args),
                        "steps": global_step,
                    }
                    checkpoint_path = f"{checkpoint_dir}/{global_step:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")

            # ### %%%% EXPERIMENT ACCOUNTING: record weighted main/relax/total
            # losses, Bellman target diagnostics, elapsed time, and live ETA.
            should_log = accelerator.sync_gradients and (
                global_step == 1 or global_step % args.log_every == 0
            )
            if should_log:
                logs = {
                    name: accelerator.gather(value.detach().reshape(1)).mean().item()
                    for name, value in loss_dict.items()
                }
                logs["grad_norm"] = accelerator.gather(
                    torch.as_tensor(grad_norm, device=device).detach().reshape(1)
                ).mean().item()
                logs["lr"] = current_lr
                elapsed_seconds = time.time() - training_started
                completed_steps = max(global_step - initial_step, 1)
                logs["elapsed_seconds"] = elapsed_seconds
                logs["eta_seconds"] = (
                    elapsed_seconds
                    * max(args.max_train_steps - global_step, 0)
                    / completed_steps
                )
                logs["graph_age_steps"] = (
                    global_step - graph_last_refresh
                    if graph_model is not None
                    else 0
                )
                logs["graph_refresh_count"] = graph_refresh_count
                progress_bar.set_postfix(**logs)
                if accelerator.is_main_process:
                    logger.info(
                        f"Step {global_step}: total_loss={logs['total_loss']:.6f}, "
                        f"main_loss={logs['main_loss']:.6f} (weight={args.main_weight:g}), "
                        f"relax_loss={logs['relax_loss']:.6f} (weight={args.relax_weight:g}), "
                        f"relax_mask_rate={logs['relax_mask_rate']:.6f}, "
                        f"dist_t2r={logs['dist_t2r']:.6f}, "
                        f"dist_m2r={logs['dist_m2r']:.6f}, "
                        f"edge_m2t={logs['edge_m2t']:.6f}, "
                        f"dist_update={logs['dist_update']:.6f}, "
                        f"target_disagreement={logs['target_disagreement']:.6f}, "
                        f"graph_age_steps={logs['graph_age_steps']}, "
                        f"graph_refresh_count={logs['graph_refresh_count']}, "
                        f"grad_norm={logs['grad_norm']:.6f}, lr={logs['lr']:.6f}, "
                        f"elapsed_seconds={logs['elapsed_seconds']:.1f}, "
                        f"eta_seconds={logs['eta_seconds']:.1f}"
                    )

            if global_step >= args.max_train_steps:
                break

        # Log epoch completion
        if accelerator.is_main_process:
            logger.info(f"Completed epoch {epoch+1}/{args.epochs}")

        if global_step >= args.max_train_steps:
            break


    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info("Training completed!")
    accelerator.end_training()

def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="MeanFlow Training")

    # logging:
    parser.add_argument("--output-dir", type=str, default="exps")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--logging-dir", type=str, default="logs")
    parser.add_argument("--sampling-steps", type=int, default=10000)
    parser.add_argument("--resume-step", type=int, default=0)

    # model
    parser.add_argument("--num-classes", type=int, default=10)

    # dataset
    parser.add_argument("--data-dir", type=str, default="./data/cifar")
    parser.add_argument("--resolution", type=int,default=32)
    parser.add_argument("--batch-size", type=int, default=256)

    # precision
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--mixed-precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=False,
                        help="Use NHWC/channels-last tensors for convolution throughput")

    # optimization
    parser.add_argument("--epochs", type=int, default=4800)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--checkpointing-steps", type=int, default=50000)
    parser.add_argument("--log-every", type=int, default=100,
                        help="Synchronize and print metrics every N optimizer steps")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.0006)
    parser.add_argument("--warmup-steps", type=int, default=10000, help="Number of warmup steps for learning rate")
    parser.add_argument("--adam-beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam-beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam-weight-decay", type=float, default=0., help="Weight decay to use.")
    parser.add_argument("--adam-epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--fused-optimizer", action=argparse.BooleanOptionalAction, default=False,
                        help="Use the fused CUDA Adam implementation")
    parser.add_argument("--max-grad-norm", default=1.0, type=float, help="Max gradient norm.")

    # seed
    parser.add_argument("--seed", type=int, default=0)
    # cpu
    parser.add_argument("--num-workers", type=int, default=4)

    # basic loss
    parser.add_argument("--path-type", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--cfg-prob", type=float, default=0.1)
    parser.add_argument("--weighting", default="adaptive", type=str, choices=["uniform", "adaptive"], help="Loss weighting type")

    # ### %%%% MeanFlow + Bellman configuration.  Final weights were:
    # MeanFlow=0, Bellman1=0.125, Bellman2=5, Bellman3=7.5.
    parser.add_argument("--time-sampler", type=str, default="logit_normal", choices=["uniform", "logit_normal"],
                       help="Time sampling strategy")
    parser.add_argument("--time-mu", type=float, default=-2.0, help="Mean parameter for logit_normal distribution")
    parser.add_argument("--time-sigma", type=float, default=2.0, help="Std parameter for logit_normal distribution")
    parser.add_argument("--ratio-r-not-equal-t", type=float, default=0.75, help="Ratio of samples where r≠t")
    parser.add_argument("--adaptive-p", type=float, default=1.0, help="Power param for adaptive weighting")
    parser.add_argument("--main-weight", type=float, default=1.0)
    parser.add_argument("--relax-weight", type=float, default=1.0)
    parser.add_argument("--relax-margin", type=float, default=1e-4)
    parser.add_argument(
        "--bellman-version",
        choices=["bellman1", "bellman2", "bellman3"],
        default="bellman2",
    )
    parser.add_argument("--bellman-midpoints", type=int, default=1)
    parser.add_argument("--bellman-target-mix", type=float, default=0.25)
    parser.add_argument(
        "--bellman1-delayed-teacher",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the delayed graph copy for Bellman 1.0's complete rollout",
    )
    parser.add_argument(
        "--graph-refresh-steps",
        type=int,
        default=0,
        help="0 freezes the graph model; positive values refresh it from EMA",
    )

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    return args

if __name__ == "__main__":
    args = parse_args()

    main(args)
