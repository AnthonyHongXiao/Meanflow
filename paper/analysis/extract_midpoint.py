"""Extract raw screens at the intersection of all three model-time grids."""
from pathlib import Path
from decimal import Decimal as D
import csv
import json
import sys

steps = (6000, 12000, 18000, 24000)
models = ("B/2", "L/2", "XL/2")

def extract(root):
    def load(path):
        return json.loads((root / path).read_text(), parse_float=D)["arms"]
    early = load("xt-ten/current.json")
    later = load("progress/verified-windows.json")
    data = {}
    for model in models:
        key = model.split("/")[0].lower() + "_imf_xt_w1_p50"
        config = early[key]
        assert (config["p"], config["lr"], config["weight"]) == (D("0.5"), D("3e-6"), D("0.1"))
        def screens(a):
            out = {}
            for ev in a["eval"]:
                if ev["nfe"] != 2 or ev["step"] not in steps:
                    continue
                assert ev["step"] not in out
                s = out[ev["step"]] = {}
                for row in ev["screen"]:
                    t,h,r = row["grid"]
                    assert t == 1 and r == 0 and 0 < h < 1 and h not in s
                    assert (row["seed"], row["samples"]) == (19, 8192)
                    s[h] = row["fid"], row["seed"], row["samples"]
            return out
        a = screens(config)
        if model == "L/2":
            b = screens(later[key])
            assert sorted(a) == list(steps[:-1]) and all(a[k] == b[k] for k in a)
            a = b
        assert sorted(a) == list(steps)
        data[model] = a
    hs = sorted(set.intersection(*(set(rec) for m in data.values() for rec in m.values())))
    assert hs == list(map(D, "0.12 0.20 0.25 0.35 0.50 0.68".split()))
    for model in models:
        get = lambda step,h: data[model][step][h][0]
        diff = lambda step,h: get(step,h) - get(6000,h)
        gains = [diff(24000,h) for h in hs]
        gaps = [diff(step,hs[0]) - diff(step,hs[4]) for step in steps]
        print(model, "24k minus 6k", *gains)
        print(model, "baseline-adjusted contrast", *gaps)
        for step in steps:
            for h in hs:
                yield model, step, f"{h:.2f}", *data[model][step][h]

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Pass the directory containing xt-ten and progress as the only argument")
    rows = list(extract(Path(sys.argv[1])))
    assert len(rows) == 72
    with (Path(__file__).resolve().parents[1] / "data" / "midpoint_screen.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(("model","step","h","fid","seed","samples"))
        w.writerows(rows)
