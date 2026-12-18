"""Inference entry points for new validations and the two archived native protocols."""
from pathlib import Path
import json
from functools import lru_cache
import torch
import bellman_readout as br
from bellman_sampler import sample

@lru_cache(maxsize=1)
def _archive():
    return json.loads((Path(__file__).parent/'reference'/'legacy.json').read_text())

def bind(checkpoint, grid, protocol, device, directory=None):
    """Resolve once, after loading the checkpoint, outside the batch loop.
    Returns a function accepting a state transition F and one batch of noise.
    Unknown configurations use the original sampler.
    """
    grid=tuple(grid)
    key=br.digest(checkpoint)
    correction=br.lookup(key,grid,protocol,device,directory)
    def generate(F,noise):
        return sample(F,noise,grid,readout=correction)
    generate.corrected=correction is not None
    return generate

def snap_hook(checkpoint,grid,device):
    """Opt-in for the exact archived Snap CFG model on native one/two-step grids.
    Call the returned function on (edge_index, x, raw_velocity) before native update.
    """
    a=_archive()['snap_xl_bellman_fit.json']
    grid=list(grid)
    if grid not in ([1.,0.],[1.,.5,0.]):
        raise ValueError("Snap archive only supports native one or two steps")
    key=br.identity(a['checkpoint_sha256'],grid,'snap-cfg-native')
    obj=dict(key=key,alpha=.5,format='bellman-channel-v1',
             coefficients=[a['unshrunk_coefficients'][f'{t:.2f}_{r:.2f}'] for t,r in zip(grid,grid[1:])])
    r=br.trial(obj,br.digest(checkpoint),grid,key['protocol'],device)
    def apply(index,x,velocity):
        if x.ndim!=5 or x.shape[1:3]!=(1,4) or index<0 or index>=len(grid)-1:
            raise ValueError("unexpected Snap latent or step")
        return r.velocity(index,x,velocity)
    return apply

def gs_cifar(checkpoint,device):
    """Opt-in for the archived Gsunshine CIFAR-10 v1 EMA1, NFE=1 only."""
    a=_archive()['authors_cifar_bellman.json']
    grid=[1.,0.]
    key=br.identity(a['input_sha256'],grid,'gs-cifar-ema1')
    assert a['selected_weight']==1
    obj=dict(key=key,alpha=1.,format='bellman-channel-v1',
             coefficients=[a['coefficients_at_weight_1']])
    q=br.trial(obj,br.digest(checkpoint),grid,key['protocol'],device)
    @torch.inference_mode()
    def generate(net,noise):
        if net.training or noise.dtype!=torch.float32 or noise.shape[1:]!=(3,32,32):
            raise ValueError("expected CIFAR EMA1 eval mode and float32 BCHW noise")
        t=noise.new_ones(len(noise))
        return q.apply(0,noise,noise-net(noise,(t,t),aug_cond=None))
    return generate
