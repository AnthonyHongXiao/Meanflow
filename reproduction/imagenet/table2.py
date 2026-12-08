"""Table 2 release validation, Arm 1 continuation, and uniform FID-50K."""

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from common import ASSETS, ROOT, UPSTREAM, configure_device, save_checkpoint, sha256, verified_asset, write_json
from imagenet.backend import (
    snap_condition, snap_load, snap_sample, snap_sampling_settings, snap_training_velocity, zhu_load, zhu_sample,
)

CONFIG = json.loads((ROOT / "configs/imagenet.json").read_text())


def load(args, device):
    return snap_load(args, device) if args.model == "snap-xl2" else zhu_load(args, device)


def eval_dir(args, step=None):
    label = "source" if step is None else f"step_{step:06d}"
    return args.output / args.model / label


def metric_file(args, nfe, step=None):
    directory = eval_dir(args, step)
    if args.schedule:
        directory = directory / "cotj" / args.method
    return directory / f"fid_nfe{nfe}_seed{args.eval_seed}_n{args.samples}.json"


def load_ema(model, checkpoint, source):
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if saved["source_sha256"] != sha256(source):
        raise ValueError(f"{checkpoint} was trained from a different source.")
    state = model.state_dict()
    for key, tensor in saved["ema"].items():
        if key not in state or state[key].shape != tensor.shape:
            raise ValueError(f"Unexpected EMA parameter {key} in {checkpoint}")
        state[key] = tensor
    model.load_state_dict(state, strict=True)
    return int(saved["step"])


@torch.inference_mode()
def evaluate(args, device):
    from torch_fidelity.metric_fid import fid_featuresdict_to_statistics, fid_statistics_to_metric
    from torch_fidelity.utils import create_feature_extractor

    model, backend, source = load(args, device)
    checkpoint = args.checkpoint or source
    step = load_ema(model, checkpoint, source) if args.checkpoint else None
    ref_path = verified_asset("adm_reference", args.assets)
    with np.load(ref_path) as data:
        reference = {key: np.asarray(data[key], dtype=np.float64) for key in ("mu", "sigma")}
    extractor = create_feature_extractor("inception-v3-compat", ["2048"], cuda=True).eval().to(device)
    is_snap = args.model == "snap-xl2"
    batch_size = args.eval_batch or (32 if is_snap else 64)
    budgets = args.nfe or ([1, 2] if is_snap else [1])
    protocol = dict(generated_samples=args.samples, seed=args.eval_seed, batch_size=batch_size,
                    sampler=args.method, cfg_scale=1, checkpoint_sha256=sha256(checkpoint),
                    reference_sha256=sha256(ref_path))
    if args.schedule:
        protocol["schedule_sha256"] = sha256(args.schedule)
    for nfe in budgets:
        target = metric_file(args, nfe, step)
        if target.exists():
            if json.loads(target.read_text())["protocol"] != protocol:
                raise ValueError(f"Evaluation protocol differs at {target}")
            continue
        settings = snap_sampling_settings(backend, nfe) if is_snap else None
        schedule = None
        if args.schedule:
            from cotj.schedule import load_schedule

            schedule = load_schedule(args.schedule, args.method, args.model, protocol["checkpoint_sha256"], nfe)
            if is_snap:
                settings.custom_t_steps = schedule
        generator = torch.Generator(device=device).manual_seed(args.eval_seed * 1_000_003)
        features = torch.empty(args.samples, 2048)
        times = []
        if is_snap:
            def count_calls(_module, _inputs, kwargs, _output):
                times.append((float(kwargs["sigma"].reshape(-1)[0]), float(kwargs["sigma_next"].reshape(-1)[0])))
            handle = model.register_forward_hook(count_calls, with_kwargs=True)
        try:
            for start in range(0, args.samples, batch_size):
                end = min(start + batch_size, args.samples)
                if is_snap:
                    times.clear()
                    seeds = list(range(args.eval_seed + start, args.eval_seed + end))
                    pixels = snap_sample(model, settings, seeds, device)
                    grid = np.linspace(1, 0, nfe + 1) if schedule is None else schedule
                    expected = np.stack((grid[:-1], grid[1:]), axis=1)
                    if len(times) != nfe or not np.allclose(times, expected, atol=1e-6):
                        raise RuntimeError(f"Unexpected Snap schedule for NFE={nfe}: {times}")
                else:
                    pixels = zhu_sample(model, backend, nfe, end - start, device, generator, schedule)
                features[start:end] = extractor(pixels)[0].cpu()
                if start % (batch_size * 64) == 0 or end == args.samples:
                    print(args.model, "NFE", nfe, end, "/", args.samples, flush=True)
        finally:
            if is_snap:
                handle.remove()
        stats = fid_featuresdict_to_statistics({"2048": features}, "2048")
        stats = {key: np.asarray(stats[key], dtype=np.float64) for key in ("mu", "sigma")}
        fid = float(fid_statistics_to_metric(stats, reference, False)["frechet_inception_distance"])
        paper = CONFIG["source"].get(args.model, {}).get("paper", {}).get(str(nfe))
        if args.model == "zhu-b2" and nfe == 1:
            paper = 6.17
        row = dict(model=args.model, step=step or 0, nfe=nfe, fid=fid, paper=paper,
                   delta_vs_paper=None if paper is None else fid - paper,
                   protocol=protocol)
        write_json(target, row)
        print(row, flush=True)


def required_baselines(args):
    for nfe in (1, 2) if args.model == "snap-xl2" else (1,):
        file = eval_dir(args) / f"fid_nfe{nfe}_seed{args.eval_seed}_n50000.json"
        if not file.is_file():
            raise FileNotFoundError(f"Measure the 50,000-image release baseline before training: {file}")
        row = json.loads(file.read_text())
        if row["protocol"]["generated_samples"] != 50000 or row["step"] != 0:
            raise ValueError(f"Invalid release baseline {file}")
        print("Release validation", row["model"], "NFE", nfe, "FID", row["fid"],
              "paper", row["paper"], "delta", row["delta_vs_paper"], flush=True)


def image_loader(args):
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    if args.latent_lmdb:
        from imagenet.dataset import LMDBLatentsDataset

        dataset = LMDBLatentsDataset(str(args.data))
    else:
        transform = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(256),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ])
        dataset = datasets.ImageFolder(args.data, transform)
        if len(dataset.classes) != 1000:
            raise ValueError("Expected 1,000 ImageNet-1K WNID class directories.")
    if len(dataset) != 1_281_167:
        raise ValueError(f"Expected 1,281,167 ImageNet-1K training inputs, got {len(dataset):,}")
    generator = torch.Generator()
    return DataLoader(dataset, batch_size=args.microbatch, shuffle=True, generator=generator,
                      drop_last=True, pin_memory=True, num_workers=args.workers), generator


def batches(loader, generator, offset, seed):
    epoch, skip = divmod(offset, len(loader))
    while True:
        generator.manual_seed(seed + epoch)
        torch.manual_seed(seed + epoch)
        for index, batch in enumerate(loader):
            if index >= skip:
                yield batch
        epoch += 1
        skip = 0


def train(args, device):
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    from imagenet.bellmanflow_sweep_loss import compute_losses

    if args.model == "zhu-b2":
        raise ValueError("The B/2 Arm 1 results are already archived.")
    if args.latent_lmdb and args.model == "snap-xl2":
        raise ValueError("Use raw ImageNet training folders for Snap's native VAE and latent normalization.")
    required_baselines(args)
    settings = SimpleNamespace(**CONFIG["arm1"])
    if settings.effective_batch_size % args.microbatch:
        raise ValueError("Microbatch must divide the Arm 1 effective batch of 256.")
    accumulations = settings.effective_batch_size // args.microbatch
    loader, generator = image_loader(args)
    model, backend, source = load(args, device)
    fingerprint = sha256(source)
    eval_batches = [1, 2] if args.model == "snap-xl2" else [1]
    for nfe in eval_batches:
        file = eval_dir(args) / f"fid_nfe{nfe}_seed{args.eval_seed}_n50000.json"
        if json.loads(file.read_text())["protocol"]["checkpoint_sha256"] != fingerprint:
            raise ValueError(f"Release baseline checkpoint mismatch in {file}")
    is_snap = args.model == "snap-xl2"
    if is_snap:
        model.requires_grad_(False)
        velocity = snap_training_velocity(model)
    else:
        model.train()
        velocity = model

    directory = args.output / args.model / "arm1"
    protocol = dict(arm1=vars(settings).copy(), source_sha256=fingerprint, data=str(args.data.resolve()),
                    latent_lmdb=args.latent_lmdb, microbatch=args.microbatch, workers=args.workers)
    manifest = directory / "training.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError(f"Training protocol differs at {directory}")
    write_json(manifest, protocol)
    params = {key: value for key, value in model.named_parameters() if value.requires_grad}
    if not params:
        raise RuntimeError("No trainable ImageNet parameters.")
    ema = {key: parameter.detach().clone() for key, parameter in params.items()}
    opt = torch.optim.Adam(params.values(), lr=settings.learning_rate, betas=tuple(settings.adam_betas), eps=1e-8)
    resume = directory / "last.pt"
    completed = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if state["source_sha256"] != fingerprint:
            raise ValueError("Training resume checkpoint source mismatch.")
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(state["live"][name])
                ema[name].copy_(state["ema"][name])
        opt.load_state_dict(state["optimizer"])
        completed = state["step"]
        del state
    if completed >= args.max_steps:
        print(f"Already trained {completed} optimizer steps.")
        return

    data = batches(loader, generator, completed * accumulations, settings.seed)
    started = time.monotonic()
    for step in range(completed + 1, args.max_steps + 1):
        settings.current_step = step - 1
        opt.zero_grad(set_to_none=True)
        main = bellman = active = 0.0
        for micro in range(accumulations):
            inputs, labels = next(data)
            seed = settings.seed * 1_000_003 + (step - 1) * accumulations + micro
            torch.cuda.manual_seed(seed)
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad():
                if is_snap:
                    clean = model.encode(inputs[:, None], snap_condition(model, labels))[:, 0]
                elif args.latent_lmdb:
                    clean = DiagonalGaussianDistribution(inputs).sample() * 0.18215
                else:
                    clean = backend.encode(inputs).latent_dist.sample() * 0.18215
            if clean.shape != (len(inputs), 4, 32, 32):
                raise ValueError(f"Unexpected ImageNet training latent shape: {clean.shape}")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total, diagnostics, _ = compute_losses(velocity, None, clean.float(), labels, settings)
            (total / accumulations).backward()
            main += diagnostics["main_loss"].item() / accumulations
            bellman += diagnostics["bellman_loss"].item() / accumulations
            active += diagnostics["bellman_active_fraction"].item() / accumulations
        norm = torch.nn.utils.clip_grad_norm_(params.values(), settings.max_grad_norm, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()), list(params.values()), 1 - settings.ema_decay)
        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            row = dict(step=step, meanflow=main, bellman=bellman, active_fraction=active,
                       grad_norm=norm.item(), wall_seconds=time.monotonic() - started)
            with (directory / "loss.jsonl").open("a") as log:
                log.write(json.dumps(row, allow_nan=False) + "\n")
            print(args.model, row, flush=True)
        at_gate = step in CONFIG["training_gates"] or step == args.max_steps
        if at_gate or step % args.save_every == 0:
            state = dict(step=step, source_sha256=fingerprint, ema=ema)
            if at_gate:
                save_checkpoint(directory / f"ema_{step:06d}.pt", state)
            save_checkpoint(resume, dict(**state, live={key: p.detach() for key, p in params.items()},
                                         optimizer=opt.state_dict()))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("baseline", "train", "eval"))
    parser.add_argument("--model", choices=("zhu-b2", "zhu-l2", "snap-xl2"), required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--latent-lmdb", action="store_true")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/imagenet")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--nfe", nargs="+", type=int, choices=CONFIG["uniform_nfe"])
    parser.add_argument("--samples", type=int, default=CONFIG["eval_samples"])
    parser.add_argument("--eval-seed", type=int, default=0, help="Snap uses this as the first native seed.")
    parser.add_argument("--eval-batch", type=int)
    parser.add_argument("--max-steps", type=int, default=CONFIG["training_gates"][-1])
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--method", choices=("uniform", "endpoint", "marginal", "revised"), default="uniform")
    args = parser.parse_args()
    if bool(args.schedule) != (args.method != "uniform") or (args.schedule and args.action == "train"):
        parser.error("Use --schedule with a nonuniform method in baseline or eval.")
    if min(args.samples, args.max_steps, args.microbatch, args.save_every, args.log_every) <= 0:
        parser.error("Sample count, steps, microbatch and save/log frequencies must be positive.")
    if args.action == "train" and (not args.data or args.workers < 1):
        parser.error("Training requires --data and at least one data worker.")
    if (args.action == "eval") != (args.checkpoint is not None):
        parser.error("--checkpoint is required for eval and only accepted by eval.")
    device = configure_device(args.device)
    if device.type != "cuda":
        parser.error("ImageNet training and FID require CUDA.")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.action == "train":
        train(args, device)
    else:
        evaluate(args, device)


if __name__ == "__main__":
    main()
