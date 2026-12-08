"""CoTJ time planning from one-jump marginal distribution discrepancies.

For each edge t -> r, compare the distribution reached by one native MeanFlow
jump from q_t with q_r. Both reference marginals come from clean data and
Gaussian noise. Compare sorted projections using empirical sliced W2. Each
edge starts at a fresh reference state at t, independent of other jumps.

Use clean float tensors in model coordinates. Select the schedule from the
edge table before evaluating complete generations on independent noise.
"""

from __future__ import annotations

import math

import torch

from cotj.meanflow_cotj_sampler import (
    _positive_integer,
    predict_meanflow_state,
    shortest_path_fixed_steps,
)


def _uniform_times(num_steps):
    return [i / num_steps for i in range(num_steps, -1, -1)]


@torch.no_grad()
def calibrate_marginal_edges(
    model, clean, *, y=None, model_interface="sit", budgets=(1, 2, 4, 6, 10),
    grid_size=30, num_projections=128, batch_size=64, seed=20261203,
):
    """Measure one fixed edge table shared by all requested NFE budgets."""
    grid_size = _positive_integer(grid_size, "grid_size")
    num_projections = _positive_integer(num_projections, "num_projections")
    batch_size = _positive_integer(batch_size, "batch_size")
    if clean.ndim < 2 or len(clean) < 2 or not clean.is_floating_point():
        raise ValueError("Pass at least two clean floating-point samples")
    if not bool(torch.isfinite(clean).all()):
        raise ValueError("Calibration samples must be finite")
    if y is not None and (y.shape != (len(clean),) or y.device != clean.device):
        raise ValueError("Labels must match the clean batch and device")

    # Include every uniform path so its cost is measured on the very same graph.
    times = {i / grid_size for i in range(grid_size + 1)}
    for budget in budgets:
        times.update(_uniform_times(_positive_integer(budget, "budget")))
    nodes = sorted(times, reverse=True)

    clean = clean.float()
    rng = torch.Generator(device=clean.device).manual_seed(seed)
    noise = torch.randn(clean.shape, device=clean.device, generator=rng, dtype=torch.float32)
    directions = torch.randn(
        clean[0].numel(), num_projections, device=clean.device, generator=rng,
        dtype=torch.float32,
    )
    directions = torch.nn.functional.normalize(directions, dim=0)

    def project(states):
        return states.float().flatten(1) @ directions

    # Projections are linear in the input, so compute the reference projections
    # once and interpolate those. Sorting removes any pairing by sample index.
    clean_projected, noise_projected = project(clean), project(noise)
    reference = [((1 - r) * clean_projected + r * noise_projected).sort(dim=0).values
                 for r in nodes]
    rows = []
    for i, t in enumerate(nodes[:-1]):
        x_t = (1 - t) * clean + t * noise
        row = []
        for j in range(i + 1, len(nodes)):
            r = nodes[j]
            projected_batches = []
            for start in range(0, len(clean), batch_size):
                part = slice(start, start + batch_size)
                output = predict_meanflow_state(
                    model, x_t[part], r, t, y=None if y is None else y[part],
                    model_interface=model_interface,
                )
                projected_batches.append(project(output))
            sorted_output = torch.cat(projected_batches).sort(dim=0).values
            row.append((sorted_output - reference[j]).square().mean().sqrt())
        rows.append(torch.stack(row))

    weights = [[0.0] * len(nodes) for _ in nodes]
    for i, row in enumerate(rows):
        weights[i][i + 1:] = row.cpu().tolist()
    if any(not math.isfinite(w) for row in weights for w in row):
        raise FloatingPointError("Calibration produced a non-finite edge weight")
    return {
        "kind": "meanflow_sliced_wasserstein_edges_v1",
        "times": nodes,
        "weights": weights,
        "seed": seed,
        "num_samples": len(clean),
        "num_projections": num_projections,
        "num_edges": len(nodes) * (len(nodes) - 1) // 2,
    }


def plan_marginal_cotj(edge_table, num_steps):
    """Minimize the sum of marginal distances and report the uniform control."""
    num_steps = _positive_integer(num_steps, "num_steps")
    nodes, weights = edge_table["times"], edge_table["weights"]
    if len(nodes) < 2 or nodes[0] != 1 or nodes[-1] != 0 or any(
        not a > b for a, b in zip(nodes, nodes[1:])
    ):
        raise ValueError("Time nodes must decrease strictly from 1 to 0")
    if len(weights) != len(nodes) or any(
        len(row) != len(nodes) or any(not math.isfinite(w) or w < 0 for w in row)
        for row in weights
    ):
        raise ValueError("Expected a square table of finite, nonnegative weights")

    index = {t: i for i, t in enumerate(nodes)}
    uniform_times = _uniform_times(num_steps)
    try:
        uniform_path = [index[t] for t in uniform_times]
    except KeyError as error:
        raise ValueError("Include this NFE in the calibration budgets") from error

    def path_cost(path):
        return sum(weights[i][j] for i, j in zip(path, path[1:]))

    path = shortest_path_fixed_steps(nodes, weights, num_steps)
    uniform_cost = path_cost(uniform_path)
    cost = path_cost(path)
    if uniform_cost <= cost:
        path, cost = uniform_path, uniform_cost
    return {
        "nfe": num_steps,
        "full_times": [nodes[i] for i in path],
        "uniform_times": uniform_times,
        "transition_cost": cost,
        "uniform_cost": uniform_cost,
    }
