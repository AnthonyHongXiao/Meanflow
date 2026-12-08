"""Train and evaluate the Gsunshine CIFAR-10 post-training ablation."""

import argparse
import json
from pathlib import Path
import sys
import time

from common import ASSETS, ROOT, UPSTREAM, configure_device, save_checkpoint, sha256, verified_asset, write_json

CONFIG = json.loads((ROOT / "configs/cifar10.json").read_text())


def arms():
    plan = {}
    for origin in ("previous", "new"):
        for lr, weight in CONFIG[f"{origin}_lr_weight_pairs"]:
            for mode in ("velocity", "x_t"):
                name = f"{mode}_lr{lr:g}_w{weight:g}"
                plan[name] = dict(lr=lr, weight=weight, mode=mode, origin=origin)
    for lr in sorted({arm["lr"] for arm in plan.values()}):
        plan[f"meanflow_lr{lr:g}"] = dict(lr=lr, weight=0, mode="velocity", origin="control")
    return plan


def runtime(args):
    import torch

    device = configure_device(args.device)
    source = verified_asset("authors_cifar", args.assets)
    sys.path.insert(0, str(args.upstream / "py-meanflow/meanflow"))
    from models.model_configs import instantiate_model
    from train_arg_parser import get_args_parser

    native = get_args_parser().parse_args([])
    native.use_edm_aug = True
    native.distributed = False
    native.data_path = str(args.data)
    native.num_workers = args.workers
    checkpoint = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    model = instantiate_model(native)
    model.load_state_dict(checkpoint["model"], strict=True)
    epoch = int(checkpoint["epoch"]) + 1
    del model.net_ema, model.net_ema2
    model.net.load_state_dict(model.net_ema1.state_dict(), strict=True)
    return model.to(device), native, device, epoch


def predict(net, condition=None):
    def velocity(z, r, t):
        return net(z, (t, t - r), condition)

    return velocity


def train_arm(args, name, arm, model, native, device):
    import torch
    from models import rng
    from models.time_sampler import sample_two_timesteps
    from train import get_data_loader
    from training.train_loop import augment_pipe

    from loss import bellman_loss
    from parameterization import time_view

    root = args.output / f"train_seed{args.train_seed}" / f"budget_{args.steps}" / name
    final = root / "ema.pt"
    protocol = dict(**arm, steps=args.steps, seed=args.train_seed, batch_size=CONFIG["batch_size"],
                    ema_decay=CONFIG["ema_decay"], min_span=CONFIG["min_span"],
                    source_sha256=verified_asset_digest(), workers=args.workers)
    manifest = root / "training.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError(f"Training protocol differs at {root}")
    write_json(manifest, protocol)
    if final.exists():
        return final

    native.batch_size = CONFIG["batch_size"]
    loader = get_data_loader(native, is_for_fid=False)
    if not len(loader):
        raise ValueError("CIFAR training loader is empty.")
    opt = torch.optim.Adam(model.net.parameters(), lr=arm["lr"], betas=tuple(CONFIG["adam_betas"]))
    resume = root / "last.pt"
    completed = 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        model.net.load_state_dict(saved["model"], strict=True)
        model.net_ema1.load_state_dict(saved["ema"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        completed = saved["step"]
        del saved

    started = time.monotonic()
    while completed < args.steps:
        epoch, offset = divmod(completed, len(loader))
        torch.manual_seed(rng.fold_in(args.train_seed, epoch, "loader"))
        loader.sampler.set_epoch(epoch)
        for index, (images, _) in enumerate(loader):
            if index < offset:
                continue
            step = completed + 1
            images = images.to(device, non_blocking=True) * 2 - 1
            images, condition = rng.augment_with_rng_control(augment_pipe, images, args.train_seed, step)
            torch.manual_seed(rng.fold_in(args.train_seed, step, "main"))
            opt.zero_grad(set_to_none=True)
            model.net.train()
            main = model.forward_with_loss(images, condition)
            main.backward()
            auxiliary = images.new_zeros(())
            eligible = 0.0
            if arm["weight"]:
                model.net.eval()
                torch.manual_seed(rng.fold_in(args.train_seed, step, "bellman"))
                t, r = sample_two_timesteps(native, len(images), device)
                midpoint = r + (t - r) * torch.rand_like(r)
                time = time_view(t, images)
                state = (1 - time) * images + time * torch.randn_like(images)
                auxiliary = bellman_loss(predict(model.net, condition), state, r, t, midpoint,
                                         arm["mode"], CONFIG["min_span"])
                (arm["weight"] * auxiliary).backward()
                eligible = ((t - r) >= CONFIG["min_span"]).float().mean().item()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.net.parameters(), float("inf"), error_if_nonfinite=True)
            if not torch.isfinite(main + auxiliary):
                raise FloatingPointError(f"Nonfinite loss at {name} step {step}")
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(model.net_ema1.parameters()), list(model.net.parameters()),
                                     1 - CONFIG["ema_decay"])
            completed = step
            if step == 1 or step % 25 == 0 or step == args.steps:
                record = dict(step=step, meanflow=main.item(), bellman=auxiliary.item(),
                              grad_norm=grad_norm.item(), eligible_fraction=eligible,
                              session_wall_seconds=time.monotonic() - started)
                with (root / "loss.jsonl").open("a") as log:
                    log.write(json.dumps(record) + "\n")
                print(name, record, flush=True)
            if step == args.steps:
                save_checkpoint(final, dict(ema=model.net_ema1.state_dict(), training=protocol))
                if resume.exists():
                    resume.unlink()
                return final
            if step % args.save_every == 0:
                save_checkpoint(resume, dict(model=model.net.state_dict(), ema=model.net_ema1.state_dict(),
                                             optimizer=opt.state_dict(), step=step))


def verified_asset_digest():
    return json.loads((ROOT / "configs/assets.json").read_text())["authors_cifar"]["sha256"]


def sample(net, noise, nfe, mode, times=None):
    import torch
    from parameterization import state_predictor, step

    call = predict(net)
    if mode == "x_t":
        call = state_predictor(call)
    grid = torch.linspace(1, 0, nfe + 1, device=noise.device, dtype=noise.dtype)
    if times is not None:
        grid = noise.new_tensor(times)
    state = noise
    for t, r in zip(grid[:-1], grid[1:]):
        state = step(call, state, r.expand(len(state)), t.expand(len(state)), mode)
    return state


def evaluate(args, name, checkpoint, mode, model, native, device, epoch):
    import torch
    from models import rng
    from torchmetrics.image.fid import FrechetInceptionDistance
    from train import get_data_loader

    if checkpoint is None:
        output = args.output / "source"
        identity = verified_asset_digest()
    else:
        output = checkpoint.parent
        identity = sha256(checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.net_ema1.load_state_dict(state["ema"], strict=True)
    if args.schedule:
        output = output / "cotj" / args.method
    requested = (args.nfe,) if args.nfe else tuple(CONFIG["nfe"])
    expected = dict(seed=args.eval_seed, generated_samples=args.samples, real_samples=50000,
                    batch_size=CONFIG["evaluation_batch_size"], sampler=args.method,
                    reference="CIFAR-10 train", checkpoint_sha256=identity)
    if args.schedule:
        expected["schedule_sha256"] = sha256(args.schedule)
    remaining = []
    for nfe in requested:
        dest = output / f"fid_nfe{nfe}_seed{args.eval_seed}_n{args.samples}.json"
        if not dest.exists():
            remaining.append((nfe, dest))
        elif json.loads(dest.read_text())["protocol"] != expected:
            raise ValueError(f"FID protocol differs in {dest}")
    if not remaining:
        return

    native.batch_size = CONFIG["evaluation_batch_size"]
    loader = get_data_loader(native, is_for_fid=True)
    if len(loader.dataset) != 50000 or loader.drop_last:
        raise ValueError("Expected the full CIFAR-10 training reference.")
    model.eval()
    metric = FrechetInceptionDistance(normalize=True, reset_real_features=False).to(device)
    rng_devices = [device] if device.type == "cuda" else []
    with torch.inference_mode():
        for images, _ in loader:
            metric.update(images.to(device), real=True)
        for nfe, dest in remaining:
            metric.reset()
            times = None
            if args.schedule:
                from cotj.schedule import load_schedule

                times = load_schedule(args.schedule, args.method, "cifar", identity, nfe)
            generated = 0
            while generated < args.samples:
                count = min(native.batch_size, args.samples - generated)
                with torch.random.fork_rng(devices=rng_devices):
                    torch.manual_seed(rng.fold_in(args.eval_seed, 0, generated // native.batch_size, epoch))
                    noise = torch.randn((count, 3, 32, 32), device=device)
                samples = sample(model.net_ema1, noise, nfe, mode, times)
                pixels = ((samples * 0.5 + 0.5).clamp(0, 1) * 255).floor() / 255
                metric.update(pixels, real=False)
                generated += count
            fid = float(metric.compute())
            result = dict(arm=name, nfe=nfe, fid=fid, protocol=expected)
            write_json(dest, result)
            print(result, flush=True)


def audit(args):
    import torch
    from loss import bellman_loss, bellman_residual

    model, _, device, _ = runtime(args)
    net = model.net_ema1.eval()
    net.requires_grad_(True)
    torch.manual_seed(123)
    z = torch.randn(5, 3, 32, 32, device=device)
    t = z.new_tensor([1, 0.8, 0.4, 0.3, 0.3])
    r = z.new_tensor([0, 0.6, 0.348, 0.29999, 0.3])
    m = r + (t - r) * 0.37
    span = CONFIG["min_span"]
    augment = net.map_augment
    condition = z.new_zeros(len(z), augment.in_features) if augment is not None else None
    call = predict(net, condition)
    loss_velocity = bellman_loss(call, z, r, t, m, "velocity", span)
    loss_state = bellman_loss(call, z, r, t, m, "x_t", span)
    params = [p for p in net.parameters() if p.requires_grad]
    grads_v = torch.autograd.grad(loss_velocity, params, allow_unused=True)
    grads_x = torch.autograd.grad(loss_state, params, allow_unused=True)
    if [g is None for g in grads_v] != [g is None for g in grads_x]:
        raise RuntimeError("The parameterizations reached different model weights.")
    gradients = [(a, b) for a, b in zip(grads_v, grads_x) if a is not None]
    with torch.no_grad():
        diffs = bellman_residual(call, z, r, t, m, "velocity", span)
        diffs -= bellman_residual(call, z, r, t, m, "x_t", span)
        result = dict(velocity_loss=float(loss_velocity), state_loss=float(loss_state),
                      max_velocity_residual_delta=float(diffs[:3].abs().max()),
                      max_gradient_delta=max(float((a - b).abs().max()) for a, b in gradients),
                      uniform_state_parity={n: float((sample(net, z, n, "velocity") -
                                                     sample(net, z, n, "x_t")).abs().max())
                                            for n in CONFIG["nfe"]})
    write_json(args.output / "state_audit.json", result)
    torch.testing.assert_close(loss_state, loss_velocity, atol=1e-6, rtol=1e-4)
    for left, right in gradients:
        torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-3)
    print(result)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["plan", "audit", "baseline", "train", "eval", "run"])
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--data", type=Path, default=ROOT / "data/cifar10")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/cifar10")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--steps", type=int, default=CONFIG["steps"])
    parser.add_argument("--train-seed", type=int, default=CONFIG["training_seed"])
    parser.add_argument("--eval-seed", type=int, default=CONFIG["evaluation_seed"])
    parser.add_argument("--samples", type=int, default=CONFIG["evaluation_samples"])
    parser.add_argument("--nfe", type=int, choices=CONFIG["nfe"])
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--arm", choices=list(arms()), action="append")
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--method", choices=("uniform", "endpoint", "marginal", "revised"), default="uniform")
    args = parser.parse_args()
    if bool(args.schedule) != (args.method != "uniform") or (args.schedule and args.action not in ("baseline", "eval")):
        parser.error("Use --schedule with a nonuniform method in baseline or eval.")
    if min(args.steps, args.samples, args.save_every) <= 0:
        parser.error("steps, samples and save-every must be positive")
    if args.action == "plan":
        print(json.dumps(arms(), indent=2))
        return
    if args.action == "audit":
        audit(args)
        return
    if args.action == "baseline":
        model, native, device, epoch = runtime(args)
        evaluate(args, "source", None, "velocity", model, native, device, epoch)
        return
    for name in args.arm or arms():
        arm = arms()[name]
        model, native, device, epoch = runtime(args)
        checkpoint = args.output / f"train_seed{args.train_seed}" / f"budget_{args.steps}" / name / "ema.pt"
        if args.action in ("train", "run"):
            checkpoint = train_arm(args, name, arm, model, native, device)
        if args.action in ("eval", "run"):
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            evaluate(args, name, checkpoint, arm["mode"], model, native, device, epoch)
        del model


if __name__ == "__main__":
    main()
