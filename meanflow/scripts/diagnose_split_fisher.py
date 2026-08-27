"""Calibrate direct-vs-split Fisher defects on a trained CIFAR MeanFlow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coupling import (  # noqa: E402
    _teacher_endpoints,
    fisher_hellinger_per_sample,
    low_frequency_distribution,
)
from unet import SongUNet  # noqa: E402


def quantiles(values: torch.Tensor) -> str:
    q = torch.quantile(
        values.float(),
        torch.tensor([0.0, 0.25, 0.5, 0.75, 0.9, 1.0], device=values.device),
    )
    return " ".join(f"{x:.8f}" for x in q.tolist())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", choices=["model", "ema", "graph"], default="ema")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--feature-temperature", type=float, default=0.5)
    parser.add_argument("--midpoint", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda")
    model = SongUNet(img_resolution=32, in_channels=3, out_channels=3).to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint[args.weights])
    model.eval().requires_grad_(False)

    all_defects = []
    all_pixel_rms = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(args.batches):
            noise = torch.randn(args.batch_size, 3, 32, 32, device=device)
            direct, split = _teacher_endpoints(
                model, noise, args.midpoint, None, need_split=True
            )
            direct_prob = low_frequency_distribution(
                direct,
                pool_size=args.pool_size,
                temperature=args.feature_temperature,
            )
            split_prob = low_frequency_distribution(
                split,
                pool_size=args.pool_size,
                temperature=args.feature_temperature,
            )
            all_defects.append(fisher_hellinger_per_sample(direct_prob, split_prob))
            all_pixel_rms.append(
                (direct.float() - split.float())
                .square()
                .flatten(1)
                .mean(1)
                .sqrt()
            )

    defects = torch.cat(all_defects)
    pixel_rms = torch.cat(all_pixel_rms)
    print("quantiles=min p25 p50 p75 p90 max")
    print("fisher_hellinger", quantiles(defects))
    print("pixel_rms", quantiles(pixel_rms))
    for temperature in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
        confidence = torch.exp(-defects / temperature)
        print(
            f"confidence_temperature={temperature:.0e} "
            f"mean={confidence.mean().item():.6f} p50={confidence.median().item():.6f}"
        )


if __name__ == "__main__":
    main()
