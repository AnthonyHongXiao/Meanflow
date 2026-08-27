"""Measure corrected drift-gate statistics on an existing checkpoint."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coupling import CouplingConfig, couple_prior_to_data
from drift_split import DriftSplitConfig, drift_gated_split_loss
from loss import MDCMeanFlowLoss
from unet import SongUNet


def batch_view(values: torch.Tensor, ndim: int) -> torch.Tensor:
    return values.reshape(values.shape[0], *([1] * (ndim - 1)))


def main(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")

    model = SongUNet(img_resolution=32, in_channels=3, out_channels=3).to(device)
    teacher = deepcopy(model).to(device)
    model.load_state_dict(checkpoint["model"])
    teacher.load_state_dict(checkpoint.get("graph", checkpoint["ema"]))
    model.eval().requires_grad_(False)
    teacher.eval().requires_grad_(False)

    transform = T.Compose([T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    dataset = datasets.CIFAR10(args.data_dir, train=True, download=False, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
    )

    sampler = MDCMeanFlowLoss(
        path_type="linear",
        time_sampler="logit_normal",
        time_mu=-2.0,
        time_sigma=2.0,
        ratio_r_not_equal_t=0.75,
    )
    config = DriftSplitConfig(
        enabled=True,
        probability=1.0,
        warmup_steps=0,
        ramp_steps=0,
        min_gap=0.05,
        gate="hard",
        trust_margin=args.margin,
        midpoint_min=0.25,
        midpoint_max=0.75,
        path_gate=True,
    )
    coupling = CouplingConfig(method="ot")
    keys = [
        "direct_ref_error",
        "teacher_direct_ref_error",
        "split_ref_error",
        "teacher_advantage",
        "path_advantage",
        "drift_student_pass_rate",
        "drift_path_pass_rate",
        "drift_gate_pass_rate",
        "drift_split_loss",
    ]
    totals = {key: 0.0 for key in keys}

    with torch.no_grad():
        for batch_index, (images, _) in enumerate(loader):
            if batch_index >= args.batches:
                break
            images = images.to(device, non_blocking=True).contiguous(
                memory_format=torch.channels_last
            )
            r, t = sampler.sample_time_steps(images.shape[0], device)
            noise, _ = couple_prior_to_data(images, torch.randn_like(images), coupling)
            z_t = (1.0 - batch_view(t, images.ndim)) * images + batch_view(
                t, images.ndim
            ) * noise
            z_r = (1.0 - batch_view(r, images.ndim)) * images + batch_view(
                r, images.ndim
            ) * noise
            with torch.autocast("cuda", dtype=torch.bfloat16):
                student_velocity = model(z_t, r, t)
                _, metrics, _ = drift_gated_split_loss(
                    student_velocity=student_velocity,
                    teacher_model=teacher,
                    z_t=z_t,
                    z_r_reference=z_r,
                    clean_reference=images,
                    noise_reference=noise,
                    path_type="linear",
                    r=r,
                    t=t,
                    model_kwargs={},
                    config=config,
                )
            for key in keys:
                totals[key] += float(metrics[key])

    print(f"checkpoint={args.checkpoint}")
    print(f"batches={args.batches} batch_size={args.batch_size} margin={args.margin}")
    for key in keys:
        print(f"{key}={totals[key] / args.batches:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=123)
    main(parser.parse_args())
