"""Initial-FID acceptance, then 12 sequential runs, using all four GPUs per run."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "experiments/bellman_max_4gpu.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grid(config):
    for lr in config["learning_rates"]:
        for weight in config["weights"]:
            yield f"lr{lr:g}_w{weight:g}_s{config['seed']}", lr, weight


def train_command(config, checkpoint, data_path, output, lr, weight, compile=False, resume=None):
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               "--nproc_per_node=4", str(ROOT / "meanflow/train.py")]
    command += ["--data_path", str(data_path), "--output_dir", str(output),
                "--lr", str(lr), "--relax_weight", str(weight),
                "--seed", str(config["seed"]), "--init_weights", config["init_weights"]]
    if resume is None:
        command += ["--init_checkpoint", str(checkpoint)]
    else:
        command += ["--resume", str(resume)]
    for name, value in config["common"].items():
        if value is True:
            command.append("--" + name)
        elif value is not False:
            command.append("--" + name)
            command += [str(item) for item in value] if isinstance(value, list) else [str(value)]
    if not compile:
        command.append("--not_compile")
    return command


def prepare_checkpoint(path, config):
    """Download the exact file linked by upstream demo.ipynb; never choose another EMA."""
    downloaded = not path.exists()
    if downloaded:
        import gdown
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".download.partial")
        if gdown.download(config["checkpoint_url"], str(partial), quiet=False) is None:
            raise RuntimeError("Official checkpoint download failed; provide it with --checkpoint")
        candidate = partial
    else:
        candidate = path
    sys.path.insert(0, str(ROOT / "meanflow"))
    from training.load_and_save import read_checkpoint
    checkpoint = read_checkpoint(candidate)
    prefix = config["init_weights"] + "."
    if not any(key.startswith(prefix) for key in checkpoint["model"]):
        raise ValueError(f"Missing {prefix} weights; refusing to substitute raw/net weights")
    metadata = {"path": str(path), "sha256": sha256(candidate),
                "bytes": candidate.stat().st_size, "source_url": config["checkpoint_url"],
                "init_weights": config["init_weights"], "source_epoch": checkpoint.get("epoch"),
                "downloaded_by_this_run": downloaded}
    if downloaded:
        candidate.replace(path)
    return metadata


def accepted_metrics(path, config, expected_step):
    metrics = json.loads(path.read_text())
    if not math.isfinite(metrics["fid"]) or metrics["fid"] < 0:
        raise ValueError("Invalid FID")
    expected = {"generated_samples": 50000, "real_samples": 50000, "nfe": 1,
                "world_size": 4, "eval_weights": "net_ema", "ema_decay": 0.99995,
                "init_weights": "net_ema1", "eval_seed": config["common"]["eval_seed"],
                "eval_batch_size_per_gpu": config["common"]["eval_batch_size"],
                "step": expected_step, "partial": False}
    for name, value in expected.items():
        if metrics.get(name) != value:
            raise ValueError(f"Metric protocol mismatch: {name}={metrics.get(name)!r}, expected {value!r}")
    if expected_step == 0 and metrics["fid"] >= config["initial_fid_max"]:
        raise ValueError("Initial model did not pass the <2.9 FID gate; do not launch training")
    return metrics


def execute(command, output, resume):
    output.mkdir(parents=True, exist_ok=True)
    print("Running:", shlex.join(command), flush=True)
    start = time.monotonic()
    with (output / "stdout.log").open("a" if resume else "x") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    return time.monotonic() - start


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/meanflow_official.pth")
    parser.add_argument("--data_path", type=Path, default=ROOT / "meanflow/data")
    parser.add_argument("--output_root", type=Path, default=ROOT / "experiments/runs/bellman_max_4gpu")
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"))
    parser.add_argument("--resume", action="store_true", help="Continue an existing identical sweep; never overwrite another experiment.")
    parser.add_argument("--dry_run", action="store_true", help="Print all commands; no downloads, writes or GPU work.")
    parser.add_argument("--download_only", action="store_true", help="Fetch and inspect the official checkpoint without training.")
    parser.add_argument("--compile", action="store_true", help="Opt into GPU compilation after testing on the server.")
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    gpu_ids = [item.strip() for item in args.gpus.split(",")]
    if len(gpu_ids) != 4 or len(set(gpu_ids)) != 4 or not all(gpu_ids):
        parser.error("Exactly four distinct GPU identifiers are required")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    args.checkpoint, args.data_path, args.output_root = (
        args.checkpoint.resolve(), args.data_path.resolve(), args.output_root.resolve())
    initial_dir = args.output_root / "initial_fid"
    initial = train_command(config, args.checkpoint, args.data_path, initial_dir,
                            1e-5, 0.01, args.compile)
    initial += ["--eval_only", "--fid_max", str(config["initial_fid_max"])]
    if args.dry_run:
        print("INITIAL FID GATE (no training):", shlex.join(initial))
        for name, lr, weight in grid(config):
            print(name, shlex.join(train_command(config, args.checkpoint, args.data_path,
                                                args.output_root / name, lr, weight, args.compile)))
        return
    if args.output_root.exists() and not args.resume and not args.download_only:
        raise FileExistsError("Sweep directory already exists; use --resume or choose a new output_root")

    metadata = prepare_checkpoint(args.checkpoint, config)
    if args.download_only:
        print(json.dumps(metadata, indent=2))
        return
    import torch
    if torch.cuda.device_count() != 4:
        raise RuntimeError("This sweep requires four visible GPUs")
    source_files = sorted((ROOT / "meanflow").rglob("*.py"))
    signature = {"config": config, "checkpoint_sha256": metadata["sha256"],
                 "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_files},
                 "data_path": str(args.data_path), "compile": args.compile,
                 "versions": {name: importlib.metadata.version(name) for name in
                              ("torch", "torchvision", "torchmetrics", "torch-fidelity", "numpy")}}
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["signature"] != signature:
            raise ValueError("Config, checkpoint, code or PyTorch changed: use a NEW output_root")
    else:
        manifest_path.write_text(json.dumps({"signature": signature, "checkpoint": metadata}, indent=2) + "\n")

    # No override to skip this gate: resumed sweeps may only reuse verified metrics.
    initial_metrics_path = initial_dir / "metrics.json"
    if not initial_metrics_path.exists():
        execute(initial, initial_dir, args.resume)
    initial_metrics = accepted_metrics(initial_metrics_path, config, expected_step=0)
    print(f"Initial EMA FID accepted: {initial_metrics['fid']:.8f}. Starting Bellman-only sweep.", flush=True)
    results = []
    for name, lr, weight in grid(config):
        output = args.output_root / name
        metrics_path = output / "metrics.json"
        seconds = None
        if not metrics_path.exists():
            if sha256(args.checkpoint) != metadata["sha256"]:
                raise RuntimeError("Initial checkpoint changed during the sweep")
            last = output / "checkpoint-last.pth"
            resume_path = last if args.resume and last.exists() else None
            command = train_command(config, args.checkpoint, args.data_path, output,
                                    lr, weight, args.compile, resume_path)
            seconds = execute(command, output, args.resume)
        metrics = accepted_metrics(metrics_path, config, config["common"]["max_steps"])
        results.append({"run": name, "lr": lr, "weight": weight, "fid": metrics["fid"],
                        "delta_from_initial": metrics["fid"] - initial_metrics["fid"],
                        "train_and_eval_seconds_this_invocation": seconds})
        summary = {"initial": initial_metrics, "completed": len(results), "planned": 12,
                   "results": sorted(results, key=lambda item: item["fid"])}
        (args.output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Completed {name}: FID={metrics['fid']:.8f}", flush=True)


if __name__ == "__main__":
    main()
