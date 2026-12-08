"""CoTJ-style planning with native MeanFlow interval predictions.

    x_hat_r = x_t - (t-r) * u_theta(x_t, r, t)       # includes r=0
    C(t) = E[||x_hat_0((1-t)*x_0 + t*noise, t) - x_0||^2]
    W(t, r) = C(t) * ((t-r)/t)^2

The last formula is the requested planning surrogate. It is not assumed to
equal the actual error of every learned MeanFlow transition.

Calibrate separately for each checkpoint/dataset, then plan once per budget::

    dna = calibrate_meanflow_dna(model, calibration_batches,
                                model_interface="cifar", max_samples=1024)
    plan = plan_meanflow_cotj(dna, num_steps=6)
    samples = meanflow_cotj_sampler(model, noise, num_steps=6,
                                   full_times=plan["full_times"],
                                   model_interface="cifar")

``calibration_batches`` yields clean tensors or (clean tensors, class labels).
CIFAR tensors must already be in [-1, 1]; ImageNet tensors must already be
VAE-scaled clean latents in the model's coordinates. This module does not
perform image preprocessing or VAE encoding. Both DNA and plans are ordinary
JSON-serializable dictionaries. Calibration is offline; sampling makes exactly
one forward call per edge, with no teacher rollout, memory, or output filter.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Mapping, Sequence

import torch


def _positive_integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _planning_times(values):
    times = [float(t) for t in values]
    if not times or not all(math.isfinite(t) and 0 < t <= 1 for t in times):
        raise ValueError("DNA times must be finite and lie in (0, 1]")
    if any(a >= b for a, b in zip(times, times[1:])) or times[-1] != 1.0:
        raise ValueError("DNA times must increase strictly and end at exactly 1")
    return times


def _time_batch(value, state):
    time = torch.as_tensor(value, device=state.device, dtype=torch.float32)
    if time.ndim == 0:
        time = time.expand(state.shape[0])
    if time.shape != (state.shape[0],) or not bool(torch.isfinite(time).all()):
        raise ValueError("Expected one finite time per sample")
    return time


@torch.no_grad()
def predict_meanflow_state(model, state, r, t, *, y=None, model_interface="sit"):
    """Predict x_hat_r using the interval (r,t), including destination r=0.

    ``sit`` calls model(state, r, t, y=y).
    ``cifar`` calls Zhu Yu's unconditional SongUNet with noise_labels_r/t.
    ``authors_cifar`` calls the authors' EMA network with (t, t-r).
    """
    if model.training:
        raise ValueError("Set model.eval() before calibration or sampling")
    if state.ndim < 2 or state.shape[0] == 0 or not state.is_floating_point():
        raise ValueError("Expected a nonempty batch of floating-point states")
    r, t = _time_batch(r, state), _time_batch(t, state)
    if not bool(((0 <= r) & (r <= t) & (t <= 1)).all()):
        raise ValueError("Times must satisfy 0 <= r <= t <= 1")
    if y is not None and (y.shape != (state.shape[0],) or y.device != state.device):
        raise ValueError("Class labels must match the batch and state device")
    if model_interface == "sit":
        target = model.module if hasattr(model, "module") else model
        if y is None and getattr(target, "num_classes", 0) > 0:
            raise ValueError("Pass class labels for the class-conditional SiT")
        velocity = model(state, r, t, y=y)
    elif model_interface == "cifar":
        if y is not None:
            raise ValueError("The cifar interface is unconditional; omit y")
        velocity = model(state, noise_labels_r=r, noise_labels_t=t)
    elif model_interface == "authors_cifar":
        if y is not None:
            raise ValueError("The authors' CIFAR network is unconditional; omit y")
        velocity = model(state, (t, t - r), aug_cond=None)
    else:
        raise ValueError("Unknown MeanFlow model interface")
    if not isinstance(velocity, torch.Tensor) or velocity.shape != state.shape:
        raise ValueError("The model must return an interval-average velocity tensor")
    gap = (t - r).reshape(state.shape[0], *([1] * (state.ndim - 1)))
    return state - gap * velocity


@torch.no_grad()
def calibrate_meanflow_dna(
    model,
    batches: Iterable,
    *,
    times: Sequence[float] | None = None,
    model_interface="sit",
    max_samples=1024,
    seed=20261201,
    metadata: Mapping | None = None,
):
    """Measure C(t) from native MeanFlow predictions with destination r=0.

    Use an independent calibration split/noise seed, not FID confirmation
    samples. Each clean example uses the same noise at every calibration time.
    CIFAR dataset class labels, if present in a batch tuple, are ignored.
    The dedicated noise generator leaves the global RNG stream unchanged.
    The caller can use autocast around this function, as for normal inference.
    """
    if model.training:
        raise ValueError("Set model.eval() before calibration")
    max_samples = _positive_integer(max_samples, "max_samples")
    if model_interface not in ("sit", "cifar", "authors_cifar"):
        raise ValueError("Unknown MeanFlow model interface")
    times = _planning_times(times if times is not None else [i / 100 for i in range(1, 101)])
    parameter = next(model.parameters(), None)
    buffer = next(model.buffers(), None)
    model_device = parameter.device if parameter is not None else (
        buffer.device if buffer is not None else None
    )
    generator = None
    error_sums = torch.zeros(len(times), dtype=torch.float64)
    count = calls = 0
    for batch in batches:
        if count >= max_samples:
            break
        clean, labels = batch if isinstance(batch, (tuple, list)) else (batch, None)
        if not isinstance(clean, torch.Tensor) or clean.ndim < 2:
            raise ValueError("Calibration batches must contain clean tensors")
        clean = clean[: max_samples - count].to(device=model_device, dtype=torch.float32)
        if clean.shape[0] == 0:
            continue
        if not bool(torch.isfinite(clean).all()):
            raise ValueError("Calibration examples contain non-finite values")
        if model_interface in ("cifar", "authors_cifar"):
            labels = None
        elif labels is not None:
            labels = labels[: clean.shape[0]].to(device=clean.device)
        if generator is None:
            generator = torch.Generator(device=clean.device).manual_seed(seed)
        noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
        batch_errors = []
        for t in times:
            state = (1 - t) * clean + t * noise
            predicted_clean = predict_meanflow_state(
                model, state, 0.0, t, y=labels, model_interface=model_interface
            )
            error = (predicted_clean.float() - clean).square().flatten(1).sum(1)
            batch_errors.append(error.double().sum())
            calls += 1
        error_sums += torch.stack(batch_errors).cpu()
        count += clean.shape[0]
    if count == 0:
        raise ValueError("No calibration examples were supplied")
    dna = (error_sums / count).tolist()
    if not all(math.isfinite(c) for c in dna):
        raise FloatingPointError("Non-finite calibration error")
    return {
        "kind": "meanflow_endpoint_dna_v1",
        "times": times,
        "dna": dna,
        "model_interface": model_interface,
        "calibration": {
            "definition": "E[||x_t - t*u(x_t,0,t) - x_0||^2]",
            "reduction": "sum_features_mean_examples",
            "seed": int(seed),
            "num_samples": count,
            "model_calls": calls,
            "nfe_per_example": len(times),
            "metadata": dict(metadata or {}),
        },
    }


def shortest_path_fixed_steps(nodes, weights, num_steps):
    """Return node indices for the cheapest path with exactly num_steps edges."""
    num_steps = _positive_integer(num_steps, "num_steps")
    size = len(nodes)
    if num_steps >= size:
        raise ValueError("NFE cannot exceed the number of source times")
    costs = [[math.inf] * size for _ in range(num_steps + 1)]
    previous = [[None] * size for _ in range(num_steps + 1)]
    costs[0][0] = 0.0
    for step in range(1, num_steps + 1):
        for j in range(step, size):
            for i in range(step - 1, j):
                candidate = costs[step - 1][i] + weights[i][j]
                if candidate < costs[step][j]:
                    costs[step][j] = candidate
                    previous[step][j] = i
    path, current = [size - 1], size - 1
    for step in range(num_steps, 0, -1):
        current = previous[step][current]
        if current is None:
            raise RuntimeError("No path exists for the requested NFE")
        path.append(current)
    return list(reversed(path))


def plan_meanflow_cotj(dna: Mapping, num_steps: int):
    """Minimize sum W(t,r) with exactly num_steps edges from 1 to 0.

    This is the original super-node cost with source time fixed at 1:
    the last edge costs W(t,0)=C(t), and initial credit -C(1) is constant.
    Excluding that constant when searching cannot change the optimal path.
    """
    times = _planning_times(dna["times"])
    errors = [float(c) for c in dna["dna"]]
    if len(errors) != len(times) or not all(math.isfinite(c) and c >= 0 for c in errors):
        raise ValueError("Supply one finite nonnegative DNA error per time")
    num_steps = _positive_integer(num_steps, "num_steps")
    if num_steps > len(times):
        raise ValueError("NFE cannot exceed the number of calibration times")
    nodes, errors = list(reversed(times)) + [0.0], list(reversed(errors))
    weights = [[0.0] * len(nodes) for _ in nodes]
    for i, t in enumerate(nodes[:-1]):
        for j in range(i + 1, len(nodes)):
            weights[i][j] = errors[i] * ((t - nodes[j]) / t) ** 2
    path = shortest_path_fixed_steps(nodes, weights, num_steps)
    edge_costs = [weights[i][j] for i, j in zip(path, path[1:])]
    cost = sum(edge_costs)
    return {
        "kind": "meanflow_cotj_fixed_endpoints_v1",
        "nfe": num_steps,
        "full_times": [nodes[i] for i in path],
        "edge_costs": edge_costs,
        "transition_cost": cost,
        "graph_cost": cost - errors[0],
    }


@torch.no_grad()
def meanflow_cotj_sampler(
    model, latents, y=None, cfg_scale=1.0, num_steps=None,
    parameterization="velocity", *, full_times, model_interface="sit",
):
    """Execute a frozen CoTJ schedule with one native MeanFlow call per edge.

    The signature also fits evaluate_paired_multinfe.meanflow_state_sampler
    when bound with functools.partial(full_times=plan['full_times']).
    Guidance is fixed at 1, matching the paired November experiments.
    """
    if cfg_scale != 1.0 or parameterization != "velocity":
        raise ValueError("This sampler expects raw average velocity and cfg_scale=1")
    times = [float(t) for t in full_times]
    if len(times) < 2 or times[0] != 1.0 or times[-1] != 0.0:
        raise ValueError("The schedule must start at exactly 1 and end at exactly 0")
    if not all(math.isfinite(t) for t in times) or any(a <= b for a, b in zip(times, times[1:])):
        raise ValueError("Schedule times must be finite and strictly decreasing")
    if num_steps is not None and _positive_integer(num_steps, "num_steps") != len(times) - 1:
        raise ValueError("The schedule edge count must equal the requested NFE")
    state = latents
    for t, r in zip(times, times[1:]):
        state = predict_meanflow_state(
            model, state, r, t, y=y, model_interface=model_interface
        )
    return state
