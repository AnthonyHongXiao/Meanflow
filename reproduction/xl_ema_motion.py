"""CPU-only distance from release EMA on parameters used by native iMF XL/2 inference."""
import os
os.environ.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
from pathlib import Path
import json
import math
import numpy as np
from flax.training import checkpoints
from flax.traverse_util import flatten_dict

D, N, X = (Path(os.environ[k]) for k in ("D", "N", "X"))
origin = 1000800

def weights(tree):
    return {k: np.asarray(v) for k, v in flatten_dict(tree).items()
            if k[1] not in {f"v_heads_{i}" for i in range(8)}}

def compare(step, path):
    ckpt = checkpoints.restore_checkpoint(str(path.absolute()), target=None)
    assert int(ckpt.get("step", step)) == step
    ema = weights(ckpt["ema_params"])
    assert ema.keys() == ema0.keys() == raw0.keys()
    del ckpt
    retention = .9999 ** (step-origin)
    moments = np.zeros(6)
    for k in sorted(ema0):
        start = ema0[k].astype(np.float64).ravel()
        gap = raw0[k].astype(np.float64).ravel() - start
        move = ema[k].astype(np.float64).ravel() - start
        residual = move - (1-retention)*gap
        moments += [start @ start, gap @ gap, move @ move, move @ gap,
                    residual @ residual, start.size]
    assert np.isfinite(moments).all()
    size, g, m, dot, r, count = moments
    return dict(step=step, parameters=int(count), retained_release_ema=retention,
                ema_move_relative_to_release_norm=math.sqrt(m/size),
                initial_gap_relative_to_release_norm=math.sqrt(g/size),
                cosine_move_vs_initial_gap=dot/math.sqrt(m*g),
                projection_on_initial_gap=dot/g,
                frozen_online_move_norm_over_actual=(1-retention)*math.sqrt(g/m),
                residual_norm_over_actual=math.sqrt(r/m))

release = checkpoints.restore_checkpoint(str(D/"iMF-XL-2-full"), target=None)
assert int(release["step"]) == origin
ema0, raw0 = weights(release["ema_params"]), weights(release["params"])
del release
rows = [compare(1005804, N/"I-XL/ema/1005804/checkpoint_1005804"),
        compare(1029237, X/"I-XL/checkpoint_1029237")]
print(json.dumps(rows, allow_nan=False))
