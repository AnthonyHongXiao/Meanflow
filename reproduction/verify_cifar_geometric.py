"""Replay candidate selection and verify CIFAR-10 FID records without loading EMA weights."""
from pathlib import Path
from statistics import mean, stdev
import json
import math
from cifar_geometric_eval import EPOCHS, HOLDOUT, Schedule, calibrate, fixed_six

BASE = Path(__file__).resolve().parent / "results/cifar10-posttraining"
ARCHIVE = BASE / "metrics/cifar-geometric-rollout"
DEFAULT = BASE / "geometric-nfe1246/scored.json"


def verify(records, complete=True):
    specs = json.loads((ARCHIVE / "selection.json").read_bytes())["models"]
    original = json.loads((ARCHIVE / "final-result.json").read_bytes())["rows"]
    assert set(records) == set(EPOCHS)
    result = {}
    for arm, bundle in records.items():
        scores = {}
        for x in bundle["scores"]:
            n = x["nfe"]
            assert EPOCHS[arm][n] == x["epoch"] and arm == x["arm"]
            assert specs[f"{arm}-e{x['epoch']:02d}"]["sha256"] == x["sha256"]
            p = Schedule(tuple(x["times"]), x["initial_std"])
            assert len(p.times) == n + 1 and 0 < x["fid"] < 100 and math.isfinite(x["fid"])
            key = (p, x["seed"], x["samples"])
            assert key not in scores
            scores[key] = x["fid"]
        seen = set()
        def score(path, seed, count):
            seen.add((path, seed, count))
            return scores[(path, seed, count)]
        if complete:
            assert [r["nfe"] for r in bundle["results"]] == [1, 2, 4, 6]
        for r in bundle["results"]:
            n = r["nfe"]
            assert r["samples"] == 50000 and r["arm"] == arm and r["epoch"] == EPOCHS[arm][n]
            assert r["sha256"] == specs[f"{arm}-e{r['epoch']:02d}"]["sha256"]
            if n in (2, 4):
                path, count = calibrate(n, score)
                assert count == {2:11, 4:25}[n] == r["screened_now"]
            elif n == 6:
                path = fixed_six({"rows": original}, arm)
            else:
                path = Schedule((1., 0.))
            assert path == Schedule(tuple(r["times"]), r["initial_std"])
            vals = [score(path,s,50000) for s in HOLDOUT]
            assert r["fid"] == {str(s):v for s,v in zip(HOLDOUT,vals)}
            assert mean(vals) == r["mean"] and stdev(vals) == r["sd"]
            if n == 6:
                [ref] = [v for v in original if v["arm"] == arm and v["method"] == "compact"]
                print(arm,"six-step differences vs archive", [v-ref["fid"][str(s)] for s,v in zip(HOLDOUT,vals)])
            result[n,arm] = vals
        if complete:
            assert seen == set(scores)
    for n in (1,2,4,6):
        if all((n,arm) in result for arm in EPOCHS):
            xt,vt = result[n,"x_t"],result[n,"velocity"]
            d = [x-y for x,y in zip(xt,vt)]
            print(f"NFE={n} XT={mean(xt):.6f} VT={mean(vt):.6f} XT-VT={mean(d):+.6f} paired sd={stdev(d):.6f} XT wins={sum(x<0 for x in d)}/{len(d)}")
    return result


if __name__ == "__main__":
    verify(json.loads(DEFAULT.read_bytes()))
