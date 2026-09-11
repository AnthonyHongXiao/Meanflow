"""Empirical time-grid search using the supplied CoTj edge-cost formula.

Reference: UnicomAI/CoTj utils.py, c7b3e9221895d91a4748f938fd3393643886439e.
This is an independent, endpoint-constrained DP implementation. Unlike that
code's virtual endpoints, we require exactly NFE edges from 1 to 0; appending
endpoints after a free-endpoint search can silently exceed the NFE budget.
"""

import numpy as np
import torch
from parametrization import predict_state_at_r


def shortest_schedule(dna, t_grid, num_steps):
    """Return (descending times, surrogate cost), with exactly num_steps calls."""
    grid = np.asarray(t_grid, dtype=np.float64)
    dna = np.asarray(dna, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or dna.shape != grid.shape:
        raise ValueError("dna and t_grid must be nonempty matching vectors")
    if (not np.isfinite(grid).all() or not np.isfinite(dna).all() or
            (dna < 0).any() or grid[0] <= 0 or grid[-1] != 1 or (np.diff(grid) <= 0).any()):
        raise ValueError("grid must increase in (0,1] and end at 1; dna must be finite and nonnegative")
    if not isinstance(num_steps, int) or not 1 <= num_steps <= len(grid):
        raise ValueError("num_steps must be an integer from 1 to grid_size")
    # Increasing graph: 0 -> ... -> 1; reverse the optimal path to sample.
    times = np.concatenate(([0.0], grid))
    n = len(times)
    cost = np.full((num_steps + 1, n), np.inf)
    parent = np.full((num_steps + 1, n), -1, dtype=int)
    cost[0, 0] = 0.0
    for steps in range(1, num_steps + 1):
        for j in range(steps, n):
            candidates = cost[steps - 1, :j] + dna[j - 1] * ((times[j] - times[:j]) / times[j])**2
            i = int(np.argmin(candidates))
            cost[steps, j], parent[steps, j] = candidates[i], i
    path, j = [n - 1], n - 1
    for steps in range(num_steps, 0, -1):
        j = parent[steps, j]
        path.append(j)
    return times[path].tolist(), float(cost[num_steps, -1])


@torch.no_grad()
def estimate_node_costs(model, probe_x0, t_grid, param="velocity", n_noise=4,
                        batch_size=32, seed=1234):
    """Mean per-image L2 reconstruction error, with common probe noises.

    Inputs are clean calibration images in [-1,1]. Model must be in eval mode.
    Seed/noises are independent of generation and unchanged across grid times.
    """
    if n_noise < 1 or batch_size < 1 or probe_x0.shape[0] == 0:
        raise ValueError("Need nonempty probes and positive n_noise/batch_size")
    device = probe_x0.device
    values = []
    for t in t_grid:
        if not 0 < float(t) <= 1:
            raise ValueError("Probe times must lie in (0,1]")
        generator = torch.Generator(device=device).manual_seed(seed)
        acc = 0.0
        for _ in range(n_noise):
            for x in probe_x0.split(batch_size):
                noise = torch.randn(x.shape, device=device, dtype=x.dtype, generator=generator)
                ts = x.new_full((len(x),), float(t))
                rs = torch.zeros_like(ts)
                z = (1 - float(t)) * x + float(t) * noise
                reconstructed = predict_state_at_r(model, z, rs, ts, param=param)
                acc += (reconstructed - x).float().flatten(1).norm(dim=1).double().sum().item()
        values.append(acc / (n_noise * len(probe_x0)))
    return values


def compute_schedule(model, probe_x0, num_steps, grid_size=32, **kwargs):
    if grid_size < 1:
        raise ValueError("grid_size must be positive")
    t_grid = np.linspace(1 / grid_size, 1, grid_size)
    dna = estimate_node_costs(model, probe_x0, t_grid, **kwargs)
    schedule, cost = shortest_schedule(dna, t_grid, num_steps)
    return schedule, {"t_grid": t_grid.tolist(), "dna": dna, "surrogate_cost": cost,
                      "nfe": len(schedule) - 1}
