#!/usr/bin/env python3
"""Run one corrected SiT-B/2 BellmanFlow post-training candidate."""

from __future__ import annotations

import argparse

import torch

import long_train_base as base
from bellmanflow_sweep_loss import compute_losses as velocity_losses
from bellmanflow_state_sweep_loss import compute_losses as state_losses
from sit import SiT_models


class StepAwareLoss:
    """Expose optimizer-step position to a microbatch-based shared trainer."""

    def __init__(self, args, initial_step: int):
        self.args = args
        self.microstep = initial_step * args.gradient_accumulation_steps

    def __call__(self, model, ema_model, images, labels, args):
        if args is not self.args:
            raise RuntimeError("Unexpected argument object")
        args.current_step = self.microstep // args.gradient_accumulation_steps
        loss = velocity_losses if args.parameterization == "velocity" else state_losses
        result = loss(model, ema_model, images, labels, args)
        self.microstep += 1
        return result


def parse_args():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--source-checkpoint-sha256", required=True)
    parser.add_argument("--method", choices=["bellmanflow_relax"], required=True)
    parser.add_argument("--parameterization", choices=["velocity", "state"], default="velocity")
    parser.add_argument("--model", choices=list(SiT_models), default="SiT-B/2")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--effective-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--expected-samples", type=int, default=1_281_167)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--bellman-weight", type=float, required=True)
    parser.add_argument("--relax-min-span", type=float, default=0.02)
    parser.add_argument("--relax-start-step", type=int, default=750)
    parser.add_argument("--aux-grad-ratio", type=float, default=0.0)
    parser.add_argument("--max-bellman-weight", type=float, default=1.0)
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
    parser.add_argument("--cfg-omega", type=float, default=1.0)
    parser.add_argument("--cfg-kappa", type=float, default=0.5)
    parser.add_argument("--cfg-min-t", type=float, default=0.0)
    parser.add_argument("--cfg-max-t", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--max-wall-seconds", type=float, default=43200)
    parser.add_argument("--log-steps", type=int, default=1)
    parser.add_argument("--checkpoint-steps", type=int, default=1500)
    parser.add_argument("--resume", default="")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--floor-lr", type=float, default=1e-6)
    parser.add_argument("--eval-steps", type=int, default=6000)
    return parser.parse_args()


if __name__ == "__main__":
    parsed = parse_args()
    initial_step = 0
    if parsed.resume:
        payload = torch.load(parsed.resume, map_location="cpu", weights_only=False)
        initial_step = int(payload["steps"])
        del payload
    base.compute_losses = StepAwareLoss(parsed, initial_step)
    base.train(parsed)
