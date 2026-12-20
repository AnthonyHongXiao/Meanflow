"""Evaluate frozen CIFAR-10 XT grids on the previously selected seed 67.

Run from reproduction/ with the same local checkpoint layout as in selection.json.
The one-step grid and EMA are identical to the archived one-step result.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import math
import time

import cifar10
from common import ASSETS, UPSTREAM, ROOT, write_json, sha256
from geometric_rollout import Schedule, rollout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = json.loads(args.selection.read_bytes())["models"]
    source = json.loads(args.frozen.read_bytes())
    records = source["x_t"]["results"] if isinstance(source, dict) else source
    frozen = {v["nfe"]: v for v in records}
    assert len(records) == 4 and set(frozen) == {1, 2, 4, 6}
    for n, epoch in ((6, 9), (2, 8), (4, 10), (1, 4)):
        v = frozen[n]
        spec = models[f"x_t-e{epoch:02d}"]
        assert spec["arm"] == v["arm"] == "x_t" and spec["epoch"] == v["epoch"] == epoch
        assert v["sha256"] == spec["sha256"] == sha256(spec["checkpoint"])
        assert v["samples"] == 50000 and set(v["fid"]) == {"2237", "2621"}
        assert len(v["times"]) == n + 1
        Schedule(tuple(v["times"]), v["initial_std"])
    print("Verified all four XT checkpoints and schedules", flush=True)

    import torch
    from torchmetrics.image.fid import FrechetInceptionDistance
    torch.cuda.set_per_process_memory_fraction(0.13, 0)
    cfg = SimpleNamespace(assets=ASSETS, upstream=UPSTREAM, data=ROOT/"data/cifar10",
                          workers=2, device="cuda:0")
    model, native, device, base_epoch = cifar10.runtime(cfg)
    from models import rng
    from train import get_data_loader
    assert base_epoch == 14350
    net = model.net_ema1.eval()
    native.batch_size = 128
    loader = get_data_loader(native, is_for_fid=True)
    assert len(loader.dataset) == 50000 and not loader.drop_last
    metric = FrechetInceptionDistance(normalize=True, reset_real_features=False).to(device)
    gen = torch.Generator(device=device)
    rows = []
    with torch.inference_mode():
        for images, _ in loader:
            metric.update(images.to(device), real=True)
        print("Reference ready", time.time(), flush=True)
        for n in (6, 2, 4):
            v = frozen[n]
            epoch = v["epoch"]
            key = {k: v[k] for k in ("nfe", "arm", "epoch", "sha256", "times", "initial_std", "samples")}
            key.update(seed=67)
            checkpoint = models[f"x_t-e{epoch:02d}"]["checkpoint"]
            result = args.out / f"nfe-{n}.json"
            if result.exists():
                row = json.loads(result.read_bytes())
                assert all(row[k] == val for k, val in key.items()) and 0 < row["fid"] < 100
                rows.append(row)
                continue
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            assert payload["epoch"] == epoch
            net.load_state_dict(payload["ema"], strict=True)
            del payload
            path = Schedule(tuple(v["times"]), v["initial_std"])
            print("Start", n, path, time.time(), flush=True)
            metric.reset()
            start = time.monotonic()
            for offset in range(0, 50000, 128):
                gen.manual_seed(rng.fold_in(67, 0, offset // 128, base_epoch))
                noise = torch.randn((min(128, 50000 - offset), 3, 32, 32), device=device, generator=gen)
                pixels = ((rollout(net, noise, path)*.5 + .5).clamp(0, 1)*255).floor()/255
                metric.update(pixels, real=False)
                if (offset+128) % 6400 == 0:
                    torch.cuda.synchronize()
                    print("Generated", n, offset+128, round(time.monotonic()-start, 2), flush=True)
            fid = float(metric.compute())
            assert 0 < fid < 100 and math.isfinite(fid)
            row = dict(**key, fid=fid)
            write_json(result, row)
            rows.append(row)
            print("Scored", n, fid, time.monotonic()-start, flush=True)
    write_json(args.out / "results.json", sorted(rows, key=lambda x: x["nfe"]))
    print("Complete", time.time(), flush=True)


if __name__ == "__main__":
    main()
