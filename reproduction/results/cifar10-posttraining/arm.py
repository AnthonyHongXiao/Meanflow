"""Run one Gsunshine post-training arm with the handoff implementation."""
import argparse
from pathlib import Path
import sys

import cifar10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "eval", "run"))
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--train-seed", type=int, default=11)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--nfe", type=int, choices=(1, 2, 4, 6, 8, 10), default=1)
    parser.add_argument("--samples", type=int, default=50000)
    parser.add_argument("--schedule", type=Path)
    args = parser.parse_args()
    if args.lr <= 0 or args.weight < 0:
        parser.error("Use a positive learning rate and a nonnegative weight.")

    cifar10.CONFIG["nfe"] = [1, 2, 4, 6, 8, 10]
    cifar10.CONFIG["new_lr_weight_pairs"] = [[args.lr, args.weight or 0.01]]
    arm = (f"velocity_lr{args.lr:g}_w{args.weight:g}" if args.weight
           else f"meanflow_lr{args.lr:g}")
    sys.argv[1:] = [
        args.action, "--arm", arm, "--output", str(args.output),
        "--steps", str(args.steps), "--train-seed", str(args.train_seed),
        "--eval-seed", str(args.eval_seed), "--nfe", str(args.nfe),
        "--samples", str(args.samples),
    ]
    if args.schedule is not None:
        sys.argv[1:] += ["--schedule", str(args.schedule), "--method", "revised"]
    cifar10.main()


if __name__ == "__main__":
    main()
