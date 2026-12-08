"""Keep each ImageNet release's native model and latent representation."""

from importlib.machinery import PathFinder
from importlib.util import module_from_spec
from pathlib import Path
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import verified_asset
from parameterization import destination


def zhu_load(args, device):
    from diffusers import AutoencoderKL
    from imagenet.sit import SiT_models

    asset = "zhu_b2" if args.model == "zhu-b2" else "zhu_l2"
    source = verified_asset(asset, args.assets)
    weights = verified_asset("zhu_vae", args.assets)
    verified_asset("zhu_vae_config", args.assets)
    vae = AutoencoderKL.from_pretrained(weights.parent, local_files_only=True).eval().to(device)
    name = "SiT-B/2" if args.model == "zhu-b2" else "SiT-L/2"
    model = SiT_models[name](input_size=32, num_classes=1000, use_cfg=True,
                             fused_attn=False, qk_norm=False)
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state.get("ema", state), strict=True)
    return model.to(device).eval(), vae, source


def snap_condition(model, labels):
    classes = F.one_hot(labels.clamp(max=999), 1000).float()
    classes = classes * (labels != 1000).unsqueeze(1)
    return model.construct_cond_from_labels(classes)


def snap_load(args, device):
    from fetch_assets import SOURCES
    import subprocess

    source = verified_asset("snap_xl2", args.assets)
    vae = verified_asset("snap_vae", args.assets)
    code = (args.upstream / "alphaflow").resolve()
    revision = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCES["alphaflow"][1]:
        raise ValueError(f"Unexpected Snap code revision: {revision}")
    # Bind the native namespace package so a different installed src
    # package cannot shadow the checkpoint's module paths.
    spec = PathFinder.find_spec("src", [str(code)])
    if spec is None:
        raise ImportError(f"Missing Snap source package in {code}")
    native_src = sys.modules.setdefault("src", module_from_spec(spec))
    if str(code / "src") not in getattr(native_src, "__path__", ()):
        raise ImportError("Run the Snap adapter in a separate process from other src packages.")
    from src.structs import SnapshotConfig
    from src.training.network_utils import load_snapshot

    cfg = SnapshotConfig(snapshot_path=str(source.resolve()),
                         cfg_overwrites={"model": {"autoencoder_ckpt": {"snapshot_path": str(vae.resolve())}}})
    # Snap snapshots contain native Python configuration objects. Verify SHA-256
    # before the upstream loader deserializes them.
    cwd = Path.cwd()
    try:
        os.chdir(code)
        model, _, exp = load_snapshot(cfg, device=device)
        model.cfg.sampling = exp.sampling
    finally:
        os.chdir(cwd)
    if tuple(model.input_shape) != (1, 4, 32, 32):
        raise ValueError(f"Unexpected Snap model shape {model.input_shape}")
    return model.eval(), code, source


class SnapVelocity(torch.nn.Module):
    """Adapt native [B,1,C,H,W], (sigma, sigma_next), and one-hot labels."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, z, r, t, y):
        cond = snap_condition(self.model, y)
        velocity = self.model(z[:, None], sigma=t, sigma_next=r, cond=cond, sc_latents=None)
        if velocity.shape != z[:, None].shape:
            raise ValueError(f"Unexpected Snap output shape {velocity.shape}")
        return velocity[:, 0]


def snap_training_velocity(model):
    from timm.models.vision_transformer import Attention

    # Forward-mode JVP needs elementary attention operations. These switches
    # affect the kernel only. Sampling loads the original network configuration.
    for module in model.model.modules():
        if isinstance(module, Attention):
            module.fused_attn = False
    model.model.float().requires_grad_(True)
    model.eval()
    return SnapVelocity(model)


def snap_sampling_settings(code, nfe):
    from omegaconf import OmegaConf
    from src.structs import EasyDict

    base = OmegaConf.load(code / "configs/sampling/base.yaml")
    flow = OmegaConf.load(code / "configs/sampling/recflow.yaml")
    cfg = EasyDict.init_recursively(OmegaConf.to_container(OmegaConf.merge(base, flow), resolve=True))
    cfg.num_steps = nfe
    cfg.sigma_noise = 1.0
    cfg.enable_trajectory_sampling = True
    if cfg.cfg.scale != 1.0 or cfg.enable_consistency_sampling or cfg.time_shifting != 1.0:
        raise ValueError("Expected native deterministic uniform sampling with one call per edge.")
    return cfg


def snap_sample(model, cfg, seeds, device):
    from src.inference import sample

    labels = torch.tensor([np.random.RandomState(seed).choice(1000) for seed in seeds], device=device)
    cond = snap_condition(model, labels)
    pixels = sample(model, cfg, [seeds], [cond], device=device)
    if pixels.shape != (len(seeds), 1, 256, 256, 3) or pixels.dtype != torch.uint8:
        raise ValueError(f"Unexpected decoded Snap images: {pixels.shape} {pixels.dtype}")
    return pixels[:, 0].permute(0, 3, 1, 2).contiguous().to(device)


def zhu_sample(model, vae, nfe, count, device, generator, times=None):
    z = torch.randn(count, 4, 32, 32, device=device, generator=generator)
    labels = torch.randint(1000, (count,), device=device, generator=generator)
    times = (torch.linspace(1, 0, nfe + 1, device=device) if times is None
             else torch.tensor(times, device=device))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for t, r in zip(times[:-1], times[1:]):
            t_batch, r_batch = t.expand(count), r.expand(count)
            z = destination(z, r_batch, t_batch, model(z, r_batch, t_batch, y=labels).float())
    decoded = vae.decode(z / 0.18125).sample
    return (((decoded + 1) / 2).clamp_(0, 1) * 255).to(torch.uint8)
