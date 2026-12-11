"""Select and verify fixed-NFE schedules on the Gsunshine model."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import avg_pool2d, normalize
from torchmetrics.image.fid import FrechetInceptionDistance

import cifar10
from common import ASSETS, ROOT, UPSTREAM, sha256, write_json
from time_grids import candidates, quantile_grid, refine, valid_grid


BUDGETS = (2, 4, 6, 8, 10)


def features(images):
    return torch.cat([avg_pool2d(images, size).flatten(1) / (32 / size)
                      for size in (2, 4, 8)], dim=1)


def calibration(net, device, nfe, count, steps):
    from parameterization import step

    start = time.monotonic()
    rng = torch.Generator(device=device).manual_seed(7001)
    state = torch.randn((count, 3, 32, 32), device=device, generator=rng)
    velocity = cifar10.predict(net)
    nodes = torch.linspace(1, 0, steps + 1, device=device)
    projection = normalize(torch.randn((features(state).shape[1], 64),
                                      device=device, generator=rng), dim=0)
    history = [features(state)]
    defects = []
    for t, r in zip(nodes[:-1], nodes[1:]):
        middle = (t + r) / 2
        direct = step(velocity, state, r.expand(count), t.expand(count), "velocity")
        half = step(velocity, state, middle.expand(count), t.expand(count), "velocity")
        split = step(velocity, half, r.expand(count), middle.expand(count), "velocity")
        defects.append(float((features(direct) - features(split)).square().mean().sqrt()))
        state = split
        history.append(features(state))
    history = torch.stack(history)
    direction = normalize(history.diff(dim=0), dim=-1)
    turns = (direction[1:] - direction[:-1]).norm(dim=-1).mean(dim=1).cpu().numpy()
    curvature = np.r_[turns[0], (turns[1:] + turns[:-1]) / 2, turns[-1]]
    sorted_projections = (history @ projection).sort(dim=1).values
    transport = sorted_projections.diff(dim=0).square().mean(dim=(1, 2)).sqrt().cpu().numpy()
    nodes = nodes.cpu().numpy()
    print(f"Geometry calibration finished in {time.monotonic() - start:.1f}s", flush=True)
    intervals = {"curvature": curvature.tolist(), "feature-defect": defects,
                 "sliced-wasserstein": transport.tolist()}
    grids = {key: quantile_grid(nodes, values, nfe) for key, values in intervals.items()}
    return grids, intervals


def make_metric(native, device):
    from train import get_data_loader

    native.batch_size = cifar10.CONFIG["evaluation_batch_size"]
    loader = get_data_loader(native, is_for_fid=True)
    if len(loader.dataset) != 50000 or loader.drop_last:
        raise ValueError("Expected the complete CIFAR-10 training reference.")
    metric = FrechetInceptionDistance(normalize=True, reset_real_features=False).to(device)
    for images, _ in loader:
        metric.update(images.to(device), real=True)
    return metric


def search(args):
    native_args = SimpleNamespace(assets=ASSETS, upstream=UPSTREAM,
                                  data=ROOT / "data/cifar10", workers=3, device="cuda:0")
    model, native, device, epoch = cifar10.runtime(native_args)
    from models import rng
    net = model.net_ema1.eval()
    digest = cifar10.verified_asset_digest()
    if args.checkpoint:
        net.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["ema"])
        digest = sha256(args.checkpoint)
    geometry, intervals = calibration(net, device, args.nfe, args.pilot, args.path_steps)
    metric = make_metric(native, device)
    batch = native.batch_size
    path = args.output / f"nfe{args.nfe}.json"
    record = dict(model="cifar", checkpoint_sha256=digest, nfe=args.nfe,
                  pilot_seed=7001, pilot_samples=args.pilot, path_steps=args.path_steps,
                  calibration_seconds=None, interval_weights=intervals, evaluations=[],
                  seed_protocol={"screen": 97, "rerank": 101, "holdout": 0})
    if path.exists():
        old = json.loads(path.read_text())
        keys = ("checkpoint_sha256", "nfe", "pilot_samples", "path_steps")
        if any(record[key] != old[key] for key in keys):
            raise ValueError(f"Evaluation checkpoint or protocol changed for {path}")
        record = old
    cache = {(tuple(row["times"]), row["seed"], row["samples"]): row["fid"]
             for row in record["evaluations"]}

    def score(name, grid, seed, count):
        key = grid, seed, count
        if key in cache:
            return cache[key]
        started = time.monotonic()
        metric.reset()
        for offset in range(0, count, batch):
            size = min(batch, count - offset)
            generator = torch.Generator(device=device)
            generator.manual_seed(rng.fold_in(seed, 0, offset // batch, epoch))
            noise = torch.randn((size, 3, 32, 32), device=device, generator=generator)
            result = cifar10.sample(net, noise, args.nfe, "velocity", grid)
            pixels = ((result * 0.5 + 0.5).clamp(0, 1) * 255).floor() / 255
            metric.update(pixels, real=False)
        fid = float(metric.compute())
        if not np.isfinite(fid):
            raise RuntimeError(f"Nonfinite FID for {grid}")
        row = dict(method=name, times=grid, seed=seed, samples=count,
                   fid=fid, wall_seconds=time.monotonic() - started)
        cache[key] = fid
        record["evaluations"].append(row)
        write_json(path, record)
        print(json.dumps(row), flush=True)
        return fid

    coarse = dict(candidates(args.nfe, geometry))
    ranked = [(score(name, grid, 97, args.screen), name, grid) for name, grid in coarse.items()]
    _, best_name, anchor = min(ranked)
    ranked.extend((score("rollout-refine", grid, 97, args.screen),
                   "rollout-refine", grid) for grid in refine(anchor))
    shortlist = {grid: name for _, name, grid in sorted(ranked, reverse=True)}
    ordered = sorted(shortlist, key=lambda grid: cache[grid, 97, args.screen])
    finalists = dict(list((grid, shortlist[grid]) for grid in ordered[:3])
                       + [(grid, name) for name, grid in {"uniform": coarse["uniform"], **geometry}.items()])
    selected = min((score(name, grid, 101, args.rerank), name, grid)
                   for grid, name in finalists.items())
    record["selection"] = dict(zip(("fid", "method", "times"), selected))
    record["coarse_best"] = best_name
    write_json(path, record)
    if args.final:
        confirmation = {"uniform": coarse["uniform"], "selected": selected[2]}
        if not args.final_two:
            confirmation.update(geometry)
        for name, grid in confirmation.items():
            score(name, grid, 0, args.final)


def fixed(args):
    native_args = SimpleNamespace(assets=ASSETS, upstream=UPSTREAM,
                                  data=ROOT / "data/cifar10", workers=3, device="cuda:0")
    model, native, device, epoch = cifar10.runtime(native_args)
    from models import rng
    net = model.net_ema1.eval()
    digest = cifar10.verified_asset_digest()
    if args.checkpoint:
        net.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["ema"])
        digest = sha256(args.checkpoint)
    metric = make_metric(native, device)
    args.output.mkdir(parents=True, exist_ok=True)
    batch = native.batch_size
    for nfe in BUDGETS:
        selection = json.loads((args.fixed / f"nfe{nfe}.json").read_text())["selection"]
        optimized = valid_grid(selection["times"])
        grids = {"rollout": optimized}
        if args.include_uniform:
            grids["uniform"] = valid_grid(np.linspace(1, 0, nfe + 1))
        for name, grid in grids.items():
            result_path = args.output / f"nfe{nfe}-{name}-seed{args.seed}-n{args.samples}.json"
            protocol = dict(checkpoint_sha256=digest, samples=args.samples, real_samples=50000,
                            seed=args.seed, nfe=nfe, schedule=list(grid), sampler=name)
            if result_path.exists():
                if json.loads(result_path.read_text())["protocol"] != protocol:
                    raise ValueError(f"Stale result at {result_path}")
                continue
            start = time.monotonic()
            metric.reset()
            for offset in range(0, args.samples, batch):
                size = min(batch, args.samples - offset)
                generator = torch.Generator(device=device)
                generator.manual_seed(rng.fold_in(args.seed, 0, offset // batch, epoch))
                noise = torch.randn((size, 3, 32, 32), device=device, generator=generator)
                state = cifar10.sample(net, noise, nfe, "velocity", grid)
                pixels = ((state * 0.5 + 0.5).clamp(0, 1) * 255).floor() / 255
                metric.update(pixels, real=False)
            fid = float(metric.compute())
            if not np.isfinite(fid):
                raise RuntimeError(f"Nonfinite FID for NFE {nfe}")
            row = dict(fid=fid, protocol=protocol, wall_seconds=time.monotonic() - start)
            write_json(result_path, row)
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--nfe", type=int, choices=BUDGETS)
    parser.add_argument("--pilot", type=int, default=64)
    parser.add_argument("--path-steps", type=int, default=24)
    parser.add_argument("--screen", type=int, default=2048)
    parser.add_argument("--rerank", type=int, default=8192)
    parser.add_argument("--final", type=int, default=0)
    parser.add_argument("--final-two", action="store_true", help="Confirm uniform and the selected grid only.")
    parser.add_argument("--fixed", type=Path)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--include-uniform", action="store_true")
    args = parser.parse_args()
    if args.fixed and args.nfe:
        parser.error("--fixed evaluates all budgets.")
    if not args.fixed and args.nfe is None:
        parser.error("Choose an NFE for schedule selection.")
    with torch.inference_mode():
        (fixed if args.fixed else search)(args)


if __name__ == "__main__":
    main()
