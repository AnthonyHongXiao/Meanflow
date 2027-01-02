"""Separate initial EMA catch-up from the weighted online updates in iMF XL/2.

Run alongside score_XL_epoch.py. CPU by default. Evaluation files are separate
from the original training run and its extension decisions.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

N = Path(__file__).resolve().parent
D = N.parent
ROOT = N / "XL-ema-control"
BASE = 1000800
DECAY = .9999
RELEASE = "d4dde967d5d5dc31ac90cc9e2b9d474b16054c4c163bd12db834c82eef21f8d2"
SCORER = "4aa11b4feca688924ea3ba29f237c78ea35f53f8b24efa97d620b65bd4dbad68"
MODES = ("frozen_online", "update_only")


def build(initial, online, current, steps):
    """Use the same offset for both parts, and round once to the EMA dtype."""
    import numpy as np
    assert steps > 0 and initial.shape == online.shape == current.shape
    assert initial.dtype == online.dtype == current.dtype == np.float32
    start = initial.astype(np.float64)
    offset = (1 - DECAY**steps) * (online.astype(np.float64) - start)
    a = (start + offset).astype(initial.dtype)
    b = (current.astype(np.float64) - offset).astype(initial.dtype)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return a, b


def digest(flat):
    import numpy as np
    h = hashlib.sha256()
    for key in sorted(flat):
        h.update("/".join(key).encode())
        h.update(np.ascontiguousarray(flat[key]).view(np.uint8))
    return h.hexdigest()


def evaluate(mode, epoch, nfe, score):
    assert mode in MODES and nfe in (1, 2) and epoch in (1, 7, 10)
    assert (not score) or epoch in (7, 10)
    if not score:
        os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    assert Path.cwd() == D
    assert hashlib.sha256((N / "score_XL_epoch.py").read_bytes()).hexdigest() == SCORER
    import jax
    import numpy as np
    from flax.traverse_util import flatten_dict, unflatten_dict
    from flax.training import checkpoints
    import score_XL_epoch as native
    assert native.SEED == 99 and native.TRAIN_BS == 256 and native.EP == 5004
    read_native = native.load
    destination = ROOT / mode
    reference = N / "I-XL" / "native-fid" / f"epoch-{epoch:02d}" / f"nfe-{nfe}" / "score.json"

    def load(size, k):
        assert size == "XL" and k == epoch
        model, ema, step, actual_sha = read_native(size, k)
        assert step == BASE + 5004*k
        info = json.loads(reference.read_bytes())
        assert info["step"] == step and info["ema_sha256"] == actual_sha
        assert info["nfe"] == nfe and info["samples"] == 50000 and info["seed"] == 99
        assert info["grid"] == ([1, 0] if nfe == 1 else [1, .5, 0])
        with jax.default_device(jax.devices("cpu")[0]):
            state = checkpoints.restore_checkpoint(str(D / "iMF-XL-2-full"), target=None)
            assert int(state["step"]) == BASE
            initial = flatten_dict(state["ema_params"])
            online = flatten_dict(state["params"])
            del state
            current = flatten_dict(ema)
            assert digest(initial) == RELEASE and initial.keys() == online.keys() == current.keys()
            result = {}
            worst_error = 0.
            for key, value in initial.items():
                x, w, y = map(np.asarray, (value, online[key], current[key]))
                left, right = build(x, w, y, step-BASE)
                error = np.max(np.abs(left.astype("float64") - x + right - y))
                worst_error = max(worst_error, float(error))
                assert error <= 2*np.finfo(x.dtype).eps * max(1., np.abs(x).max(), np.abs(y).max(),
                                                              np.abs(left).max(), np.abs(right).max())
                result[key] = left if mode == MODES[0] else right
            sha = digest(result)
            assert sha not in (RELEASE, actual_sha)
            audit = dict(mode=mode, step=step, decay=DECAY, released=RELEASE, actual=actual_sha,
                         derived=sha, online=digest(online), max_reconstruction_error=worst_error,
                         coefficient=1 - DECAY**(step-BASE), diagnostic_only=True)
            print(json.dumps(audit, allow_nan=False), flush=True)
            if score:
                out = destination / f"epoch-{epoch:02d}" / f"nfe-{nfe}"
                out.mkdir(parents=True, exist_ok=True)
                provenance = out / "construction.json"
                if provenance.exists():
                    assert json.loads(provenance.read_bytes()) == audit
                else:
                    provenance.write_text(json.dumps(audit, indent=2) + "\n")
            return model, unflatten_dict(result), step, sha

    native.load = load
    native.resultroot = lambda size, k: destination
    sys.argv = [sys.argv[0], "XL", str(epoch), str(nfe)] + (["--score"] if score else [])
    native.main()


if __name__ == "__main__":
    assert len(sys.argv) in (4, 5) and (len(sys.argv) == 4 or sys.argv[4] == "--score")
    evaluate(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), len(sys.argv) == 5)
