"""Shared experiment paths, verified weights, and atomic outputs."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
UPSTREAM = ROOT / "upstream"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_asset(key, assets=ASSETS):
    record = json.loads((ROOT / "configs/assets.json").read_text())[key]
    path = assets / record["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python fetch_assets.py {key}")
    digest = sha256(path)
    if digest != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}: {digest}")
    return path


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def save_checkpoint(path, payload):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def configure_device(name):
    import torch

    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this command.")
    return device
