"""Frozen ZhuYu B/2, L/2 or XL/2 latent JE. A = early EMA, B = late EMA.

Example: python3 run_pair.py --model XL --early A.pt --late B.pt --h .68 \
    --out trial.json --cross-hop --samples 8 --batch 2 --probes 2
Pass independently exported tensor-only EMA files. No FID or images are produced.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from je_probe import native_edge, observe


def _make_sit(name):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from imagenet.sit import SiT_models
    return SiT_models[f"SiT-{name}/2"](input_size=32, num_classes=1000, use_cfg=True,
                                      fused_attn=False, qk_norm=False, learn_sigma=(name == "XL"))


def _load(path, name, device):
    digest = hashlib.sha256()
    with path.open("rb") as fd:
        for block in iter(lambda: fd.read(1024 * 1024), b""):
            digest.update(block)
        fd.seek(0)
        payload = torch.load(fd, weights_only=True, map_location="cpu")
    state = payload.get("ema", payload) if isinstance(payload, dict) else None
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(x) for x in state.values()):
        raise ValueError("provide a plain tensor state dictionary or a tensor dictionary under ema")
    net = _make_sit(name)
    net.load_state_dict(state, strict=True)
    return net.float().requires_grad_(False).eval().to(device), digest.hexdigest()


def _report(x):
    return dict(mean=x.mean().item(), median=x.quantile(.5).item(), p90=x.quantile(.9).item())


def _paired(x):
    return dict(mean=x.mean().item(), se=(x.std(unbiased=True) / len(x)**.5).item())


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    nets, hashes = {}, {}
    for key, path in (("A", args.early), ("B", args.late)):
        nets[key], hashes[key] = _load(path, args.model, args.device)

    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    z = torch.randn(args.samples, 4, 32, 32, generator=rng, device="cpu", dtype=torch.float32)
    y = torch.randint(1000, (args.samples,), generator=rng, device="cpu")
    arms = ("AA", "BB", "AB", "BA") if args.cross_hop else ("AA", "BB")
    raw, scores, closure = {}, {}, {}
    for arm in arms:
        parts = []
        for start in range(0, len(z), args.batch):
            end = min(start + args.batch, len(z))
            labels = y[start:end].to(args.device)

            def edge(x, t, r):
                # The first model also supplies the one-step comparator.
                model = nets[arm[0] if t == 1. else arm[1]]
                return native_edge(lambda a, b, c: model(a, b, c, y=labels))(x, t, r)

            parts.append(observe(edge, z[start:end].to(args.device), args.h,
                                 sample_ids=range(start, end), seed=args.probe_seed, probes=args.probes))
        rows = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        rows["gap"] = rows["je_two"] - rows["je_one"]
        lhs = rows["je_two"]
        rhs = rows["je_one"] + rows["je_residual"] + rows["cross"]
        torch.testing.assert_close(lhs, rhs, rtol=1e-8, atol=1e-10)
        closure[arm] = (lhs - rhs).abs().max().item()
        raw[arm] = rows
        scores[arm] = {k: _report(x) for k, x in rows.items()}

    contrasts = {"BB-AA": {"BB": 1, "AA": -1}}
    if args.cross_hop:
        contrasts.update({"BA-AA": {"BA": 1, "AA": -1}, "AB-AA": {"AB": 1, "AA": -1},
                          "BB-BA-AB+AA": {"BB": 1, "BA": -1, "AB": -1, "AA": 1}})
    paired = {}
    for key, weights in contrasts.items():
        paired[key] = {k: _paired(sum(w * raw[a][k] for a, w in weights.items()))
                       for k in raw["AA"]}
    return dict(model=args.model, h=args.h, device=args.device, torch=str(torch.__version__),
                samples=args.samples, batch=args.batch, seed=args.seed, probe_seed=args.probe_seed,
                probes=args.probes, sha256=hashes, space="latent", d_out=4096, precision="fp32",
                arms=scores, paired=paired, max_abs_closure=closure)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=("B", "L", "XL"))
    for key in ("early", "late", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--h", type=float, required=True)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=800121)
    p.add_argument("--probe-seed", type=int, default=800073)
    p.add_argument("--probes", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cross-hop", action="store_true")
    args = p.parse_args(argv)
    if not 0 < args.h < 1 or args.samples < 2 or min(args.batch, args.probes) < 1:
        p.error("require 0 < h < 1, at least 2 samples and positive batch and probe counts")
    if args.out.exists():
        p.error("output already exists; provide a new path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(run(args), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as fd:
        fd.write(data + "\n")


if __name__ == "__main__":
    main()
