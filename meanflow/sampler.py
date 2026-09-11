"""One or multiple transfers with explicit descending times and exact NFE."""

import math
import torch
from parametrization import model_output_to_state


def resolve_schedule(num_steps=1, time_steps=None):
    if time_steps is None:
        if not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        return [1.0 - i / num_steps for i in range(num_steps + 1)]
    times = [float(t) for t in time_steps]
    if len(times) < 2 or times[0] != 1.0 or times[-1] != 0.0:
        raise ValueError("time_steps must start at 1 and end at 0")
    if any(not math.isfinite(t) for t in times) or any(a <= b for a, b in zip(times, times[1:])):
        raise ValueError("time_steps must be finite and strictly decreasing")
    return times


@torch.no_grad()
def sample_transitions(model, noise, y=None, cfg_scale=1.0, num_steps=1,
                   time_steps=None, param="velocity"):
    if cfg_scale != 1.0:
        raise ValueError("Official CIFAR-10 model is unconditional; CFG requires a conditional backbone")
    times = resolve_schedule(num_steps, time_steps)
    z = noise
    for t, r in zip(times, times[1:]):
        ts = z.new_full((z.shape[0],), t)
        rs = z.new_full((z.shape[0],), r)
        z = model_output_to_state(z, rs, ts, model(z, rs, ts, y), param)
    return z
