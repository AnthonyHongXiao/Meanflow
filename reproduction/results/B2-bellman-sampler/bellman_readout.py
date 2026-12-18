"""Offline per-channel Bellman regression. Online sampling never runs a teacher."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import torch

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

def identity(checkpoint_sha256, grid, protocol):
    g = list(map(float, grid))
    if len(g) < 2 or g[0] != 1 or g[-1] != 0 or not all(t > r for t, r in zip(g, g[1:])):
        raise ValueError("a strictly decreasing grid from 1 to 0 is required")
    if not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in checkpoint_sha256):
        raise ValueError("use the SHA-256 of the actual checkpoint file")
    if not isinstance(protocol, str) or not protocol.strip():
        raise ValueError("protocol must identify the inference configuration")
    return dict(checkpoint_sha256=checkpoint_sha256, grid=g, protocol=protocol)

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()

def _flat(x):
    # Channels precede the spatial axes in both BCHW and BTCHW.
    if x.ndim not in (4, 5):
        raise ValueError("expected BCHW or BTCHW")
    return x.movedim(-3, 0).reshape(x.shape[-3], -1).double()

@torch.inference_mode()
def fit(batches, checkpoint_sha256, grid, protocol, *, ridge=.001, alpha=.5):
    """batches yields (state, F) pairs. F is bound to the labels for that batch.
    Use the uncorrected trajectory for all calibration inputs, as in Snap XL/2.
    """
    key = identity(checkpoint_sha256, grid, protocol)
    if not (0 < ridge < 1 and 0 < alpha <= 1):
        raise ValueError("invalid regularization or strength")
    stats = None
    count = 0
    for x, F in batches:
        if stats is None:
            stats = torch.zeros(len(grid)-1, x.shape[-3], 3, 3, device=x.device,
                                dtype=torch.float64)
        count += x.shape[0]
        for j, (t, r) in enumerate(zip(grid, grid[1:])):
            m = (t + r) / 2
            y = F(x, t, r)
            two = F(F(x, t, m), m, r)
            z = torch.stack([_flat(y), _flat(x), _flat(two.float()-y.float())], -1)
            stats[j] += z.mT @ z
            x = y
    if not count:
        raise ValueError("empty calibration set")
    g = stats.cpu()
    a = g[..., :2, :2]
    reg = ridge * torch.diag_embed(a.diagonal(dim1=-2, dim2=-1).clamp_min(1e-24))
    coef = torch.linalg.solve(a + reg, g[..., :2, 2:]).squeeze(-1)
    if not torch.isfinite(coef).all():
        raise ValueError("non-finite fit")
    return dict(key=key, samples=count, alpha=alpha, ridge=ridge,
                format="bellman-channel-v1", coefficients=coef.tolist())

class Readout:
    """Construct once for a bound model. Use lookup() for inference, not trial()."""
    def __init__(self, fitted, device):
        if fitted["format"] != "bellman-channel-v1":
            raise ValueError("unknown readout")
        self.key = fitted["key"]
        alpha = fitted["alpha"]
        c = torch.tensor(fitted["coefficients"], dtype=torch.float32)
        if not (0 < alpha <= 1 and c.ndim == 3 and c.shape[-1] == 2
                and len(c) == len(self.key["grid"])-1 and torch.isfinite(c).all()):
            raise ValueError("invalid coefficients")
        self.weights = (alpha*c).to(device)

    def check(self, grid, device):
        if list(grid) != self.key["grid"] or device != self.weights.device:
            raise ValueError("readout device or grid mismatch")

    def delta(self, index, x, y):
        w = self.weights[index]
        if x.shape != y.shape or x.ndim not in (4, 5) or x.shape[-3] != len(w):
            raise ValueError("incompatible state or channels")
        return w[:, 0, None, None]*y + w[:, 1, None, None]*x

    def apply(self, index, x, y):
        return y + self.delta(index, x, y).to(y.dtype)

    def velocity(self, index, x, v):
        # Native Snap hook, applied before its time update.
        t, r = self.key['grid'][index:index+2]
        y = x - (t-r)*v.to(x.dtype)
        return v - self.delta(index, x, y).to(v.dtype)/(t-r)

def trial(fitted, checkpoint_sha256, grid, protocol, device):
    """Explicit opt-in for controlled evaluations, including unvalidated fits."""
    if identity(checkpoint_sha256, grid, protocol) != fitted["key"]:
        raise ValueError("checkpoint, grid or protocol mismatch")
    return Readout(fitted, device)

def passed(fitted, pairs):
    """Three paired 50K scores, all improved, mean gain >= 0.01."""
    if len(pairs) != 3 or {v["seed"] for v in pairs} != {0, 103, 211}:
        return False
    count = 50176 if fitted["key"]["protocol"].startswith("zhu8-") else 50000
    gains = []
    for v in pairs:
        if v["fit_hash"] != fingerprint(fitted) or v["samples"] != count:
            return False
        a, b = v["base"], v["corrected"]
        if not (math.isfinite(a) and math.isfinite(b) and a > b > 0):
            return False
        gains.append(a-b)
    return mean(gains) >= .01

def lookup(checkpoint_sha256, grid, protocol, device, directory=None):
    """Returns None on unseen configurations. Never use another model's weights."""
    key = identity(checkpoint_sha256, grid, protocol)
    directory = Path(directory) if directory else Path(__file__).parent/"validated"
    path = directory/(fingerprint(key)+".json")
    if not path.is_file():
        return None
    obj = json.loads(path.read_text(encoding="utf8"))
    if not passed(obj["fit"], obj["pairs"]):
        raise ValueError("unverified result in registry")
    return trial(obj["fit"], checkpoint_sha256, grid, protocol, device)
