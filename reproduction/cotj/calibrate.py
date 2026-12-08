"""Build fixed CoTJ schedules from a held-out calibration split."""

import argparse
from pathlib import Path

import torch

from common import ASSETS, ROOT, UPSTREAM, configure_device, sha256, verified_asset, write_json
from cotj.marginal_cotj_sampler import calibrate_marginal_edges, plan_marginal_cotj
from cotj.meanflow_cotj_sampler import calibrate_meanflow_dna, plan_meanflow_cotj


def cifar(args, device):
    from cifar10 import runtime
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import ToTensor

    model, _, _, _ = runtime(args)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.net_ema1.load_state_dict(state["ema"], strict=True)
    net = model.net_ema1.eval()
    source = args.checkpoint or verified_asset("authors_cifar", args.assets)
    data = CIFAR10(args.data, train=False, transform=ToTensor(), download=True)
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(args.seed))
    if args.calibration_samples > len(data):
        raise ValueError("CIFAR test calibration exceeds the number of examples.")
    images = torch.stack([data[i][0] for i in order[:args.calibration_samples].tolist()])
    return net, images.to(device) * 2 - 1, None, "authors_cifar", source


@torch.no_grad()
def imagenet(args, device):
    from torchvision.datasets import ImageFolder
    from torchvision import transforms
    from imagenet.backend import snap_condition, SnapVelocity
    from imagenet.table2 import load, load_ema

    model, backend, source = load(args, device)
    if args.checkpoint:
        load_ema(model, args.checkpoint, source)
    crop = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    data = ImageFolder(args.data, transform=crop)
    if len(data.classes) != 1000 or len(data) != 50000:
        raise ValueError("Supply the ImageNet-1K validation split in 1,000 WNID folders.")
    if args.calibration_samples > len(data):
        raise ValueError("ImageNet calibration exceeds the number of validation examples.")
    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(data), generator=generator)[:args.calibration_samples].tolist()
    images = torch.utils.data.Subset(data, order)
    labels, states = [], []
    is_snap = args.model == "snap-xl2"
    latent_rng = torch.Generator(device=device).manual_seed(args.seed)
    for pixels, y in torch.utils.data.DataLoader(images, batch_size=args.batch_size):
        pixels, y = pixels.to(device), y.to(device)
        if is_snap:
            latent = model.encode(pixels[:, None], snap_condition(model, y))[:, 0]
        else:
            latent = backend.encode(pixels).latent_dist.sample(generator=latent_rng) * 0.18215
        states.append(latent.float())
        labels.append(y)
    net = SnapVelocity(model).eval() if is_snap else model
    return net, torch.cat(states), torch.cat(labels), "sit", args.checkpoint or source


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--model", choices=("cifar", "zhu-b2", "zhu-l2", "snap-xl2"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--calibration-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--nfe", type=int, nargs="+", choices=(1, 2, 4, 6, 8, 10))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.calibration_samples < 2 or args.batch_size < 1:
        parser.error("Calibration needs at least two images and a positive batch size.")
    device = configure_device(args.device)
    torch.manual_seed(args.seed)
    if args.model == "cifar":
        args.workers = 0
        net, clean, labels, interface, checkpoint = cifar(args, device)
        budgets = args.nfe or [1, 2, 4]
    else:
        net, clean, labels, interface, checkpoint = imagenet(args, device)
        budgets = args.nfe or [1, 2, 4, 6, 10]
    batches = clean.split(args.batch_size)
    if labels is not None:
        batches = zip(batches, labels.split(args.batch_size))
    dna = calibrate_meanflow_dna(net, batches, model_interface=interface,
                                 max_samples=len(clean), seed=args.seed)
    edges = calibrate_marginal_edges(net, clean, y=labels, model_interface=interface,
                                     budgets=budgets, batch_size=args.batch_size, seed=args.seed)
    schedules = {}
    for nfe in budgets:
        marginal = plan_marginal_cotj(edges, nfe)
        schedules[str(nfe)] = {
            "uniform": marginal["uniform_times"],
            "endpoint": plan_meanflow_cotj(dna, nfe)["full_times"],
            "marginal": marginal["unconstrained_times"],
            "revised": marginal["full_times"],
        }
    write_json(args.output, dict(model=args.model, checkpoint_sha256=sha256(checkpoint),
                                 calibration_seed=args.seed, schedules=schedules, dna=dna, edges=edges))


if __name__ == "__main__":
    main()
