import torch

import torch.nn as nn

from models.ema import init_ema, update_ema_net
from loss import TwoStepRelaxLoss
from sampler import sample_transitions


class MeanFlow(nn.Module):
    def __init__(self, arch, args, net_configs):
        super(MeanFlow, self).__init__()
        self.net = arch(**net_configs)
        self.args = args
        self.param = args.param
        self.loss_fn = TwoStepRelaxLoss(args)

        # Put this in a buffer so that it gets included in the state dict
        self.register_buffer("num_updates", torch.tensor(0))
        
        self.net_ema = init_ema(self.net, arch(**net_configs), args.ema_decay)

        # maintain extra ema nets
        self.ema_decays = args.ema_decays
        for i, ema_decay in enumerate(self.ema_decays):
            self.add_module(f"net_ema{i + 1}", init_ema(self.net, arch(**net_configs), ema_decay))

    def update_ema(self):
        self.num_updates += 1
        num_updates = self.num_updates

        update_ema_net(self.net, self.net_ema, num_updates, period=getattr(self.args, "ema_period", 16))

        # update extra ema
        for i in range(len(self.ema_decays)):
            update_ema_net(self.net, self._modules[f"net_ema{i + 1}"], num_updates,
                           period=getattr(self.args, "ema_period", 16))

    def forward(self, z, r, t, y=None, *, net=None, aug_cond=None):
        if y is not None:
            raise ValueError("The official CIFAR-10 backbone is unconditional; pass y=None")
        network = self.net if net is None else net
        return network(z, (t.reshape(-1), (t - r).reshape(-1)), aug_cond)

    def forward_with_loss(self, x, aug_cond=None, return_logs=False, relax_denominator=None):
        loss, logs = self.loss_fn(
            lambda z, r, t, y: self.forward(z, r, t, y, aug_cond=aug_cond), x,
            relax_denominator=relax_denominator,
        )
        return (loss, logs) if return_logs else loss
    
    def sample(self, samples_shape, net=None, device=None, num_steps=1, time_steps=None, noise=None):
        net = net if net is not None else self.net_ema                

        if device is None:
            device = next(net.parameters()).device
        e = torch.randn(samples_shape, dtype=torch.float32, device=device) if noise is None else noise
        return sample_transitions(
            lambda z, r, t, y: self.forward(z, r, t, y, net=net),
            e, num_steps=num_steps, time_steps=time_steps, param=self.param,
        )
