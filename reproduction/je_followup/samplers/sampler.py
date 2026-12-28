"""Frozen two-call sampling. Projection and input gradients are needed only in calibration."""
from pathlib import Path
import json
import torch
from qcb import edge, split
from geometry import calibrate

def time_grid(frozen,method='W2'):
    """For archive metrics use the matching checkpoint's frozen.json. W2, FR or QC."""
    if isinstance(frozen,(str,Path)):
        frozen=json.loads(Path(frozen).read_text())
    m=frozen['methods'][method]
    if len(m['power'])!=frozen['bins']:
        raise ValueError("incomplete calibration")
    h=split([float(x)**.25 for x in m['power']])
    if not 0<h<1 or abs(m['h']-h)>1.e-8:
        raise ValueError("inconsistent h")
    return [1.,h,0.]

def fit(net):
    """Offline fit of all three clocks for a new compatible ImageNet SiT."""
    if not all(p.dtype==torch.float32 and not p.requires_grad for p in net.parameters() if p.is_floating_point()):
        raise ValueError('freeze floating weights and convert to float32')
    dev=next(net.parameters()).device
    if net.training or torch.is_inference_mode_enabled() or torch.is_autocast_enabled():
        raise ValueError('use eval mode without autocast or inference_mode')
    if dev.type=='cuda' and (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
        raise ValueError('disable TF32 before fitting')
    return calibrate(net,dev)[0]

@torch.no_grad()
def two_step(net,z,y,grid):
    if net.training or len(grid)!=3 or grid[0]!=1 or grid[-1]!=0 or not 0<grid[1]<1:
        raise ValueError('expected frozen eval mode and [1, h, 0]')
    h=float(grid[1])
    return edge(net,edge(net,z,y,1.,h),y,h,0.)
