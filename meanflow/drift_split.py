"""Bellman path relaxation for interval-conditioned MeanFlow.

For every sampled interval ``r < t`` the online network predicts the shortcut
edge ``t -> r``.  A frozen EMA teacher evaluates a small time DAG containing
several candidate intermediate nodes ``k``.  The edge cost is the squared
reference-normalized reconstruction error, so the two-edge Bellman cost is

    C(t, r; k) = c(t, k) + c(k, r).

The minimum-cost path supplies either a diagnostic importance weight for the
original MeanFlow target (the default) or, for legacy ablations, a composed
average-velocity distillation target.  Edge scoring is deliberately
teacher-forced at the intermediate reference state: it makes costs independent
and additive, which is required for a meaningful shortest-path relaxation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Tuple

import torch


Tensor = torch.Tensor


@dataclass(frozen=True)
class DriftSplitConfig:
    enabled: bool = True
    probability: float = 0.125
    warmup_steps: int = 2_000
    ramp_steps: int = 4_000
    weight: float = 0.50
    min_gap: float = 0.05
    gate: str = "soft"
    trust_margin: float = 0.0
    gate_temperature: float = 0.05
    midpoint_min: float = 0.20
    midpoint_max: float = 0.80
    num_candidates: int = 4
    selection: str = "hard"
    selection_temperature: float = 0.01
    objective: str = "reweight"
    rank_weight: float = 0.25
    align_weight: float = 1.0
    path_gate: bool = True
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        if self.weight < 0.0:
            raise ValueError("weight must be non-negative")
        if self.min_gap < 0.0:
            raise ValueError("min_gap must be non-negative")
        if self.gate not in {"soft", "hard", "none"}:
            raise ValueError("gate must be soft, hard, or none")
        if self.gate_temperature <= 0.0:
            raise ValueError("gate_temperature must be positive")
        if not 0.0 < self.midpoint_min <= self.midpoint_max < 1.0:
            raise ValueError("midpoint fractions must lie strictly inside (0, 1)")
        if self.num_candidates < 1:
            raise ValueError("num_candidates must be at least one")
        if self.selection not in {"hard", "soft"}:
            raise ValueError("selection must be hard or soft")
        if self.selection_temperature <= 0.0:
            raise ValueError("selection_temperature must be positive")
        if self.objective not in {"distill", "reweight"}:
            raise ValueError("objective must be distill or reweight")


def _batch_view(values: Tensor, ndim: int) -> Tensor:
    return values.reshape(values.shape[0], *([1] * (ndim - 1)))


def _batch_rms(values: Tensor, eps: float = 0.0) -> Tensor:
    flat = values.float().reshape(values.shape[0], -1)
    return (flat.square().mean(dim=1) + eps).sqrt()


def _slice_kwargs(
    kwargs: Mapping[str, Any], indices: Tensor, batch_size: int
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in kwargs.items():
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == batch_size:
            result[key] = value.index_select(0, indices)
        else:
            result[key] = value
    return result


def _repeat_kwargs(
    kwargs: Mapping[str, Any], repeats: int, batch_size: int
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in kwargs.items():
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == batch_size:
            expanded = value.unsqueeze(1).expand(
                batch_size, repeats, *value.shape[1:]
            )
            result[key] = expanded.reshape(batch_size * repeats, *value.shape[1:])
        else:
            result[key] = value
    return result


def _reference_states(
    clean: Tensor,
    noise: Tensor,
    times: Tensor,
    path_type: str,
) -> Tensor:
    """Return reference interpolant states for a ``[batch, candidates]`` grid."""
    coefficient_shape = (*times.shape, *([1] * (clean.ndim - 1)))
    time = times.reshape(coefficient_shape)
    if path_type == "linear":
        alpha, sigma = 1.0 - time, time
    elif path_type == "cosine":
        alpha = torch.cos(time * math.pi / 2)
        sigma = torch.sin(time * math.pi / 2)
    else:
        raise ValueError("path_type must be linear or cosine")
    return alpha * clean.unsqueeze(1) + sigma * noise.unsqueeze(1)


def _candidate_fractions(config: DriftSplitConfig, reference: Tensor) -> Tensor:
    if config.num_candidates == 1:
        midpoint = 0.5 * (config.midpoint_min + config.midpoint_max)
        return reference.new_tensor([midpoint])
    return torch.linspace(
        config.midpoint_min,
        config.midpoint_max,
        config.num_candidates,
        device=reference.device,
        dtype=reference.dtype,
    )


def drift_split_weight(config: DriftSplitConfig, global_step: int) -> float:
    if not config.enabled or global_step < config.warmup_steps:
        return 0.0
    if config.ramp_steps <= 0:
        return config.weight
    progress = min(1.0, (global_step - config.warmup_steps + 1) / config.ramp_steps)
    return config.weight * progress


def should_compute_drift_split(
    config: DriftSplitConfig, global_step: int, device: torch.device
) -> bool:
    del device
    if drift_split_weight(config, global_step) == 0.0:
        return False
    if config.probability <= 0.0:
        return False
    if config.probability >= 1.0:
        return True
    # Deterministic cadence preserves the random stream in paired ablations.
    period = max(1, round(1.0 / config.probability))
    active = max(1, round(config.probability * period))
    return global_step % period < active


@torch.no_grad()
def split_teacher_endpoint(
    teacher_model: torch.nn.Module,
    z_t: Tensor,
    r: Tensor,
    k: Tensor,
    t: Tensor,
    model_kwargs: Mapping[str, Any],
) -> Tensor:
    """Legacy rollout helper retained for diagnostics and compatibility."""
    u_tk = teacher_model(z_t, k, t, **model_kwargs)
    z_k = z_t - _batch_view(t - k, z_t.ndim) * u_tk
    u_kr = teacher_model(z_k, r, k, **model_kwargs)
    return z_k - _batch_view(k - r, z_t.ndim) * u_kr


def _trust_gate(advantage: Tensor, config: DriftSplitConfig) -> Tensor:
    if config.gate == "none":
        return torch.ones_like(advantage)
    centered = advantage - config.trust_margin
    if config.gate == "hard":
        return (centered > 0.0).to(advantage.dtype)
    return torch.sigmoid(centered / config.gate_temperature)


def _select_path(
    candidate_cost: Tensor,
    candidate_velocity: Tensor,
    config: DriftSplitConfig,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Select the Bellman minimizer and return target, cost, index, entropy."""
    best_index = candidate_cost.argmin(dim=1)
    if config.selection == "hard":
        weights = torch.nn.functional.one_hot(
            best_index, num_classes=config.num_candidates
        ).to(candidate_cost.dtype)
    else:
        weights = torch.softmax(
            -candidate_cost / config.selection_temperature, dim=1
        )

    velocity_weights = weights.reshape(
        weights.shape[0], weights.shape[1], *([1] * (candidate_velocity.ndim - 2))
    )
    selected_velocity = (velocity_weights * candidate_velocity).sum(dim=1)
    selected_cost = (weights * candidate_cost).sum(dim=1)
    entropy = -(weights * weights.clamp_min(config.eps).log()).sum(dim=1)
    if config.num_candidates > 1:
        entropy = entropy / math.log(config.num_candidates)
    else:
        entropy = torch.zeros_like(entropy)
    return selected_velocity, selected_cost, best_index, entropy


def drift_gated_split_loss(
    *,
    student_velocity: Tensor,
    teacher_model: torch.nn.Module,
    z_t: Tensor,
    z_r_reference: Tensor,
    clean_reference: Tensor,
    noise_reference: Tensor,
    path_type: str,
    r: Tensor,
    t: Tensor,
    model_kwargs: Mapping[str, Any] | None,
    config: DriftSplitConfig,
) -> Tuple[Tensor, Dict[str, Tensor], Tensor]:
    """Evaluate the best two-edge Bellman path for the direct MeanFlow edge.

    All candidate edge costs are computed from reference states.  Consequently
    ``c(t,k) + c(k,r)`` is an additive cost on a fixed training-time DAG rather
    than an endpoint error from a path-dependent rollout.  In ``reweight``
    mode the returned emphasis changes only the weight of the exact MeanFlow
    loss; the selected teacher velocity is never used as a regression target.
    """
    batch_size = z_t.shape[0]
    gap = t - r
    eligible = torch.nonzero(gap >= config.min_gap, as_tuple=False).flatten()
    zero = student_velocity.sum() * 0.0
    emphasis = torch.zeros(batch_size, device=z_t.device, dtype=torch.float32)
    metric_names = (
        "drift_split_loss",
        "drift_rank_loss",
        "drift_align_loss",
        "direct_ref_error",
        "split_ref_error",
        "teacher_direct_ref_error",
        "teacher_advantage",
        "path_advantage",
        "drift_gate_mean",
        "drift_gate_pass_rate",
        "drift_student_pass_rate",
        "drift_path_pass_rate",
        "drift_eligible_fraction",
        "bellman_path_cost",
        "bellman_path_entropy",
        "bellman_best_fraction",
        "bellman_candidate_spread",
        "bellman_emphasis_mean",
        "bellman_emphasis_active_mean",
    )
    if eligible.numel() == 0:
        return zero, {name: zero.detach() for name in metric_names}, emphasis

    kwargs = _slice_kwargs(model_kwargs or {}, eligible, batch_size)
    z = z_t.index_select(0, eligible)
    z_ref = z_r_reference.index_select(0, eligible)
    clean = clean_reference.index_select(0, eligible)
    noise = noise_reference.index_select(0, eligible)
    r_e = r.index_select(0, eligible)
    t_e = t.index_select(0, eligible)
    gap_e = gap.index_select(0, eligible)
    student_u = student_velocity.index_select(0, eligible)
    local_batch = eligible.numel()

    fractions = _candidate_fractions(config, r_e)
    k = r_e[:, None] + gap_e[:, None] * fractions[None, :]
    z_k_reference = _reference_states(clean, noise, k, path_type)

    repeats = config.num_candidates
    flat_kwargs = _repeat_kwargs(kwargs, repeats, local_batch)
    state_shape = z.shape[1:]
    z_t_flat = z[:, None].expand(local_batch, repeats, *state_shape).reshape(
        local_batch * repeats, *state_shape
    )
    z_k_flat = z_k_reference.reshape(local_batch * repeats, *state_shape)
    r_flat = r_e[:, None].expand_as(k).reshape(-1)
    t_flat = t_e[:, None].expand_as(k).reshape(-1)
    k_flat = k.reshape(-1)

    with torch.no_grad():
        u_tk = teacher_model(z_t_flat, k_flat, t_flat, **flat_kwargs).reshape(
            local_batch, repeats, *state_shape
        )
        u_kr = teacher_model(z_k_flat, r_flat, k_flat, **flat_kwargs).reshape(
            local_batch, repeats, *state_shape
        )

        dt_tk = t_e[:, None] - k
        dt_kr = k - r_e[:, None]
        coefficient_shape = (local_batch, repeats, *([1] * len(state_shape)))
        dt_tk_view = dt_tk.reshape(coefficient_shape)
        dt_kr_view = dt_kr.reshape(coefficient_shape)
        gap_view = gap_e.reshape(
            local_batch, 1, *([1] * len(state_shape))
        )

        endpoint_tk = z[:, None] - dt_tk_view * u_tk
        endpoint_kr = z_k_reference - dt_kr_view * u_kr
        edge_tk_error = _batch_rms(
            (endpoint_tk - z_k_reference).reshape(local_batch * repeats, *state_shape)
        ).reshape(local_batch, repeats) / dt_tk.clamp_min(config.eps)
        edge_kr_error = _batch_rms(
            (endpoint_kr - z_ref[:, None]).reshape(local_batch * repeats, *state_shape)
        ).reshape(local_batch, repeats) / dt_kr.clamp_min(config.eps)

        # Fixed two-edge budget: no hop penalty is needed and costs are directly
        # comparable across candidate intermediate nodes.
        candidate_cost = edge_tk_error.square() + edge_kr_error.square()
        candidate_velocity = (
            dt_tk_view * u_tk + dt_kr_view * u_kr
        ) / gap_view.clamp_min(config.eps)
        selected_u, selected_cost, best_index, entropy = _select_path(
            candidate_cost, candidate_velocity, config
        )

        teacher_direct_u = teacher_model(z, r_e, t_e, **kwargs)

    selected_endpoint = z - _batch_view(gap_e, z.ndim) * selected_u
    student_endpoint = z - _batch_view(gap_e, z.ndim) * student_u
    teacher_direct_endpoint = z - _batch_view(gap_e, z.ndim) * teacher_direct_u
    scale = gap_e.clamp_min(config.eps)
    direct_error = _batch_rms(student_endpoint - z_ref) / scale
    selected_error = _batch_rms(selected_endpoint - z_ref) / scale
    teacher_direct_error = _batch_rms(teacher_direct_endpoint - z_ref) / scale

    student_advantage = direct_error - selected_error
    path_advantage = teacher_direct_error - selected_error
    student_gate = _trust_gate(student_advantage.detach(), config).detach()
    path_gate = (
        _trust_gate(path_advantage.detach(), config).detach()
        if config.path_gate
        else torch.ones_like(student_gate)
    )
    gate = student_gate * path_gate

    rank_margin = student_advantage - config.trust_margin
    rank_loss = (path_gate * torch.relu(rank_margin).square()).mean()
    align_per_sample = (student_u.float() - selected_u.float()).reshape(
        local_batch, -1
    ).square().mean(1)
    align_loss = (gate * align_per_sample).mean()
    if config.objective == "distill":
        loss = config.rank_weight * rank_loss + config.align_weight * align_loss
    else:
        # Preserve the original MeanFlow target.  Bellman comparison only
        # allocates additional weight to intervals for which the best teacher
        # path beats both the teacher shortcut and the online shortcut.
        loss = zero

    hard_fraction = fractions.index_select(0, best_index)
    candidate_spread = candidate_cost.max(1).values - candidate_cost.min(1).values
    pass_mask = student_advantage.detach() > config.trust_margin
    path_pass_mask = path_advantage.detach() > config.trust_margin
    if config.path_gate:
        pass_mask = pass_mask & path_pass_mask

    trusted_count = pass_mask.float().sum()
    # Binary relaxation is intentionally conservative: once the path has won
    # both comparisons, give that interval one additional unit of the exact
    # MeanFlow loss.  Using the noisy magnitude of the winning advantage here
    # recreates a winner's-curse bias and made early stress tests too sparse.
    local_emphasis = pass_mask.float()
    emphasis.index_copy_(0, eligible, local_emphasis.float())
    active_emphasis_mean = (
        local_emphasis.sum() / trusted_count.clamp_min(1.0)
    )

    metrics = {
        "drift_split_loss": loss.detach(),
        "drift_rank_loss": rank_loss.detach(),
        "drift_align_loss": align_loss.detach(),
        "direct_ref_error": direct_error.mean().detach(),
        "split_ref_error": selected_error.mean().detach(),
        "teacher_direct_ref_error": teacher_direct_error.mean().detach(),
        "teacher_advantage": student_advantage.mean().detach(),
        "path_advantage": path_advantage.mean().detach(),
        "drift_gate_mean": gate.mean().detach(),
        "drift_gate_pass_rate": pass_mask.float().mean().detach(),
        "drift_student_pass_rate": (
            student_advantage.detach() > config.trust_margin
        ).float().mean(),
        "drift_path_pass_rate": (
            path_pass_mask.float().mean()
            if config.path_gate
            else torch.ones((), device=z.device, dtype=torch.float32)
        ),
        "drift_eligible_fraction": torch.as_tensor(
            local_batch / batch_size, device=z.device, dtype=torch.float32
        ),
        "bellman_path_cost": selected_cost.mean().detach(),
        "bellman_path_entropy": entropy.mean().detach(),
        "bellman_best_fraction": hard_fraction.mean().detach(),
        "bellman_candidate_spread": candidate_spread.mean().detach(),
        "bellman_emphasis_mean": local_emphasis.mean().detach(),
        "bellman_emphasis_active_mean": active_emphasis_mean.detach(),
    }
    return loss, metrics, emphasis.detach()
