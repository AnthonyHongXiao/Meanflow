"""Trusted multilevel refinement for MeanFlow interval maps.

The direct model call defines the approximate flow map

    F(z_t; r, t) = z_t - (t - r) u(z_t, r, t).

We compare frozen-teacher rollouts with one, two, and four uniform
subintervals.  The 2-vs-4 defect is used to decide whether the refined
rollout is converging before it is allowed to supervise the online model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

import torch


Tensor = torch.Tensor


@dataclass(frozen=True)
class MultilevelConfig:
    enabled: bool = True
    probability: float = 0.15
    warmup_steps: int = 20_000
    ramp_steps: int = 20_000
    weight: float = 0.10
    min_gap: float = 0.05
    gate: str = "soft"
    gate_margin: float = 0.6931471805599453  # log(2): require d1/d2 > 2
    gate_temperature: float = 0.25
    gate_threshold: float = 0.5
    eps: float = 1e-6
    adaptive_p: float = 1.0
    adaptive_c: float = 1e-3
    normalization: str = "conditional"
    target: str = "y4"
    order_min: float = 0.25
    order_max: float = 4.0
    richardson_clip: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        if self.weight < 0.0:
            raise ValueError("weight must be non-negative")
        if self.min_gap < 0.0:
            raise ValueError("min_gap must be non-negative")
        if self.gate not in {"soft", "hard", "none"}:
            raise ValueError("gate must be one of: soft, hard, none")
        if self.normalization not in {"conditional", "mass"}:
            raise ValueError("normalization must be one of: conditional, mass")
        if self.target not in {"y4", "richardson"}:
            raise ValueError("target must be one of: y4, richardson")


def _batch_view(values: Tensor, ndim: int) -> Tensor:
    return values.reshape(values.shape[0], *([1] * (ndim - 1)))


def _batch_rms(values: Tensor, eps: float = 0.0) -> Tensor:
    flat = values.float().reshape(values.shape[0], -1)
    return (flat.square().mean(dim=1) + eps).sqrt()


def _slice_kwargs(
    kwargs: Mapping[str, Any], indices: Tensor, batch_size: int
) -> Dict[str, Any]:
    sliced: Dict[str, Any] = {}
    for key, value in kwargs.items():
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == batch_size:
            sliced[key] = value.index_select(0, indices)
        else:
            sliced[key] = value
    return sliced


@torch.no_grad()
def rollout_endpoint(
    model: torch.nn.Module,
    z_t: Tensor,
    r: Tensor,
    t: Tensor,
    num_substeps: int,
    model_kwargs: Mapping[str, Any] | None = None,
) -> Tensor:
    """Apply a frozen average-velocity model from ``t`` backward to ``r``."""
    if num_substeps < 1:
        raise ValueError("num_substeps must be at least one")

    kwargs = {} if model_kwargs is None else dict(model_kwargs)
    state = z_t
    gap = t - r
    for index in range(num_substeps):
        step_t = t - gap * (index / num_substeps)
        step_r = t - gap * ((index + 1) / num_substeps)
        velocity = model(state, step_r, step_t, **kwargs)
        state = state - _batch_view(step_t - step_r, state.ndim) * velocity
    return state


def refinement_weight(config: MultilevelConfig, global_step: int) -> float:
    if not config.enabled or global_step < config.warmup_steps:
        return 0.0
    if config.ramp_steps <= 0:
        return config.weight
    progress = min(1.0, (global_step - config.warmup_steps + 1) / config.ramp_steps)
    return config.weight * progress


def should_compute_refinement(
    config: MultilevelConfig, global_step: int, device: torch.device
) -> bool:
    if refinement_weight(config, global_step) == 0.0:
        return False
    if config.probability >= 1.0:
        return True
    return bool(torch.rand((), device=device) < config.probability)


def _gate_from_defects(d1: Tensor, d2: Tensor, config: MultilevelConfig) -> Tensor:
    if config.gate == "none":
        return torch.ones_like(d1)

    log_ratio = torch.log(d1 + config.eps) - torch.log(d2 + config.eps)
    if config.gate == "hard":
        return (log_ratio > config.gate_margin).to(d1.dtype)
    return torch.sigmoid(
        (log_ratio - config.gate_margin) / config.gate_temperature
    )


def _richardson_target(
    y2: Tensor,
    y4: Tensor,
    estimated_order: Tensor,
    config: MultilevelConfig,
) -> Tensor:
    order = estimated_order.clamp(config.order_min, config.order_max)
    denominator = torch.pow(2.0, order) - 1.0
    correction = (y4 - y2) / _batch_view(denominator, y4.ndim)

    # Keep extrapolation an ablation, not a source of unbounded targets.
    base_norm = _batch_rms(y4 - y2, config.eps)
    correction_norm = _batch_rms(correction, config.eps)
    max_norm = config.richardson_clip * base_norm
    scale = torch.minimum(
        torch.ones_like(correction_norm), max_norm / (correction_norm + config.eps)
    )
    return y4 + _batch_view(scale, y4.ndim) * correction


def multilevel_refinement_loss(
    *,
    student_velocity: Tensor,
    teacher_model: torch.nn.Module,
    z_t: Tensor,
    r: Tensor,
    t: Tensor,
    model_kwargs: Mapping[str, Any] | None,
    config: MultilevelConfig,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Compute gated 1/2/4 refinement loss and detached diagnostics.

    Only the direct endpoint made from ``student_velocity`` carries gradients.
    All rollout endpoints and the gate are frozen teacher quantities.
    """
    batch_size = z_t.shape[0]
    gap = t - r
    eligible = torch.nonzero(gap >= config.min_gap, as_tuple=False).flatten()

    zero = student_velocity.sum() * 0.0
    if eligible.numel() == 0:
        metrics = {
            "refinement_loss": zero.detach(),
            "defect_1_2": zero.detach(),
            "defect_2_4": zero.detach(),
            "gate_mean": zero.detach(),
            "gate_pass_rate": zero.detach(),
            "estimated_order": zero.detach(),
            "eligible_fraction": zero.detach(),
        }
        return zero, metrics

    kwargs = _slice_kwargs(model_kwargs or {}, eligible, batch_size)
    z = z_t.index_select(0, eligible)
    r_e = r.index_select(0, eligible)
    t_e = t.index_select(0, eligible)
    gap_e = gap.index_select(0, eligible)
    student_u = student_velocity.index_select(0, eligible)

    # Each endpoint starts from the same on-path z_t.  This is essential: the
    # defects measure interval refinement, not differences in initial states.
    y1 = rollout_endpoint(teacher_model, z, r_e, t_e, 1, kwargs)
    y2 = rollout_endpoint(teacher_model, z, r_e, t_e, 2, kwargs)
    y4 = rollout_endpoint(teacher_model, z, r_e, t_e, 4, kwargs)

    scale = gap_e.clamp_min(config.eps)
    d1 = _batch_rms(y1 - y2) / scale
    d2 = _batch_rms(y2 - y4) / scale
    estimated_order = torch.log2((d1 + config.eps) / (d2 + config.eps))
    gate = _gate_from_defects(d1, d2, config).detach()

    target = y4
    if config.target == "richardson":
        target = _richardson_target(y2, y4, estimated_order, config)
    target = target.detach()

    student_endpoint = z - _batch_view(gap_e, z.ndim) * student_u
    normalized_error = (student_endpoint - target) / _batch_view(scale, z.ndim)
    error_sq = normalized_error.float().reshape(eligible.numel(), -1).square().mean(1)
    if config.adaptive_p > 0.0:
        adaptive = 1.0 / (error_sq.detach() + config.adaptive_c).pow(config.adaptive_p)
    else:
        adaptive = torch.ones_like(error_sq)

    effective_weight = gate * adaptive
    weighted_error = effective_weight * error_sq
    if config.normalization == "mass":
        # Preserve the gate's confidence mass. Rejected/uncertain examples
        # reduce the auxiliary update instead of renormalizing a tiny trusted
        # subset back to full strength.
        loss = weighted_error.mean()
    else:
        # Conditional risk over trusted examples (legacy behavior).
        loss = weighted_error.sum() / gate.sum().clamp_min(config.eps)

    metrics = {
        "refinement_loss": loss.detach(),
        "defect_1_2": d1.mean().detach(),
        "defect_2_4": d2.mean().detach(),
        "gate_mean": gate.mean().detach(),
        "gate_pass_rate": (gate >= config.gate_threshold).float().mean().detach(),
        "estimated_order": estimated_order.clamp(-8.0, 8.0).mean().detach(),
        "eligible_fraction": torch.as_tensor(
            eligible.numel() / batch_size, device=z_t.device, dtype=torch.float32
        ),
    }
    return loss, metrics
