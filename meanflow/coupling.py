"""Image-aware minibatch couplings for MeanFlow.

The marginal distributions are never changed: the module only chooses a
one-to-one pairing between an independently sampled data minibatch and prior
minibatch.  Besides the usual squared-Euclidean OT cost, it supports angular
geometry and two EMA-teacher costs defined on a low-frequency statistical
representation of images.

``teacher_fisher`` compares the data with the teacher's one-step prediction.
``split_fisher`` additionally compares the teacher's direct and two-segment
predictions.  Their Fisher--Rao disagreement controls how much the assignment
trusts the teacher instead of the fixed geometric cost.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, Mapping, Tuple

import torch
import torch.nn.functional as F


Tensor = torch.Tensor


@dataclass(frozen=True)
class CouplingConfig:
    method: str = "ot"
    cost: str = "euclidean"
    normalize_cost: bool = False
    fisher_base_cost: str = "angular"
    fisher_warmup_steps: int = 1_000
    fisher_ramp_steps: int = 1_000
    fisher_probability: float = 1.0
    fisher_alpha: float = 0.5
    fisher_confidence_temperature: float = 0.25
    fisher_feature_temperature: float = 0.5
    fisher_pool_size: int = 8
    fisher_midpoint: float = 0.5
    fisher_consistency_weight: float = 0.0
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.method not in {"independent", "ot"}:
            raise ValueError("coupling method must be independent or ot")
        valid_costs = {"euclidean", "angular", "teacher_fisher", "split_fisher"}
        if self.cost not in valid_costs:
            raise ValueError(f"coupling cost must be one of {sorted(valid_costs)}")
        if self.fisher_base_cost not in {"euclidean", "angular"}:
            raise ValueError("fisher_base_cost must be euclidean or angular")
        if self.fisher_warmup_steps < 0 or self.fisher_ramp_steps < 0:
            raise ValueError("Fisher warmup and ramp steps must be non-negative")
        if not 0.0 <= self.fisher_probability <= 1.0:
            raise ValueError("fisher_probability must be in [0, 1]")
        if not 0.0 <= self.fisher_alpha <= 1.0:
            raise ValueError("fisher_alpha must be in [0, 1]")
        if self.fisher_confidence_temperature <= 0.0:
            raise ValueError("fisher_confidence_temperature must be positive")
        if self.fisher_feature_temperature <= 0.0:
            raise ValueError("fisher_feature_temperature must be positive")
        if self.fisher_pool_size <= 0:
            raise ValueError("fisher_pool_size must be positive")
        if not 0.0 < self.fisher_midpoint < 1.0:
            raise ValueError("fisher_midpoint must lie strictly between 0 and 1")
        if self.fisher_consistency_weight < 0.0:
            raise ValueError("fisher_consistency_weight must be non-negative")


@dataclass
class SplitFisherContext:
    """Frozen teacher targets needed by the optional consistency loss."""

    active: bool = False
    teacher_split_endpoint: Tensor | None = None
    confidence: Tensor | None = None
    schedule: float = 0.0


def _flatten_float(values: Tensor) -> Tensor:
    return values.detach().float().reshape(values.shape[0], -1)


def _squared_euclidean_cost(left: Tensor, right: Tensor) -> Tensor:
    """Return pairwise squared Euclidean cost without a large broadcast."""
    left_flat = _flatten_float(left)
    right_flat = _flatten_float(right)
    cost = (
        left_flat.square().sum(dim=1, keepdim=True)
        + right_flat.square().sum(dim=1).unsqueeze(0)
        - 2.0 * left_flat @ right_flat.transpose(0, 1)
    )
    return cost.clamp_min_(0.0)


def _angular_cost(left: Tensor, right: Tensor, eps: float = 1e-6) -> Tensor:
    """Angular distance between flattened samples."""
    left_flat = F.normalize(_flatten_float(left), dim=1, eps=eps)
    right_flat = F.normalize(_flatten_float(right), dim=1, eps=eps)
    cosine = left_flat @ right_flat.transpose(0, 1)
    return torch.acos(cosine.clamp(-1.0 + eps, 1.0 - eps))


def _geometric_cost(left: Tensor, right: Tensor, name: str, eps: float) -> Tensor:
    if name == "euclidean":
        return _squared_euclidean_cost(left, right)
    if name == "angular":
        return _angular_cost(left, right, eps)
    raise ValueError(f"unsupported geometric cost: {name}")


def low_frequency_distribution(
    images: Tensor,
    *,
    pool_size: int,
    temperature: float,
    eps: float = 1e-6,
) -> Tensor:
    """Map images to a positive low-frequency statistical representation.

    Adaptive average pooling removes high-frequency pixel noise.  Per-sample
    centering/scaling makes the representation insensitive to global contrast,
    and softmax maps it to the probability simplex on which Fisher--Rao
    geometry is defined.
    """
    size = min(pool_size, images.shape[-2], images.shape[-1])
    features = F.adaptive_avg_pool2d(images.float().clamp(-1.5, 1.5), (size, size))
    features = features.reshape(features.shape[0], -1)
    features = features - features.mean(dim=1, keepdim=True)
    scale = features.square().mean(dim=1, keepdim=True).add(eps).sqrt()
    logits = features / (scale * temperature)
    return torch.softmax(logits, dim=1)


def fisher_rao_pairwise_cost(left_prob: Tensor, right_prob: Tensor, eps: float = 1e-6) -> Tensor:
    """Squared categorical Fisher--Rao geodesic distance.

    With the square-root embedding, ``d_FR(p,q) = 2 acos(<sqrt(p),sqrt(q)>)``.
    """
    left_root = left_prob.clamp_min(eps).sqrt()
    right_root = right_prob.clamp_min(eps).sqrt()
    affinity = left_root @ right_root.transpose(0, 1)
    angle = torch.acos(affinity.clamp(0.0, 1.0 - eps))
    return 4.0 * angle.square()


def fisher_hellinger_per_sample(left_prob: Tensor, right_prob: Tensor) -> Tensor:
    """Stable chordal Fisher--Rao surrogate used for backpropagation."""
    affinity = (left_prob.clamp_min(0.0).sqrt() * right_prob.clamp_min(0.0).sqrt()).sum(1)
    return (2.0 - 2.0 * affinity).clamp_min(0.0)


def _normalize_for_mixing(cost: Tensor, eps: float) -> Tensor:
    return cost / cost.detach().mean().clamp_min(eps)


def fisher_schedule(config: CouplingConfig, global_step: int) -> float:
    if config.cost not in {"teacher_fisher", "split_fisher"}:
        return 0.0
    if global_step < config.fisher_warmup_steps:
        return 0.0
    if config.fisher_ramp_steps <= 0:
        return 1.0
    return min(
        1.0,
        (global_step - config.fisher_warmup_steps + 1) / config.fisher_ramp_steps,
    )


def should_compute_fisher(config: CouplingConfig, global_step: int) -> bool:
    """Use a deterministic cadence without advancing the training RNG."""
    if fisher_schedule(config, global_step) == 0.0 or config.fisher_probability <= 0.0:
        return False
    if config.fisher_probability >= 1.0:
        return True
    period = max(1, round(1.0 / config.fisher_probability))
    active = max(1, round(config.fisher_probability * period))
    return global_step % period < active


def _batch_view(values: Tensor, ndim: int) -> Tensor:
    return values.reshape(values.shape[0], *([1] * (ndim - 1)))


@torch.no_grad()
def _teacher_endpoints(
    teacher_model: torch.nn.Module,
    prior: Tensor,
    midpoint: float,
    model_kwargs: Mapping[str, Any] | None,
    need_split: bool,
) -> Tuple[Tensor, Tensor | None]:
    """Return teacher direct 1->0 and optional composed 1->k->0 endpoints."""
    batch = prior.shape[0]
    zeros = torch.zeros(batch, device=prior.device, dtype=torch.float32)
    ones = torch.ones_like(zeros)
    middle = torch.full_like(zeros, midpoint)
    kwargs = dict(model_kwargs or {})

    direct_u = teacher_model(prior, zeros, ones, **kwargs)
    direct = prior - direct_u
    if not need_split:
        return direct, None

    upper_u = teacher_model(prior, middle, ones, **kwargs)
    z_middle = prior - _batch_view(ones - middle, prior.ndim) * upper_u
    lower_u = teacher_model(z_middle, zeros, middle, **kwargs)
    split = z_middle - _batch_view(middle, prior.ndim) * lower_u
    return direct, split


@torch.no_grad()
def couple_prior_to_data_with_context(
    data: Tensor,
    prior: Tensor,
    config: CouplingConfig,
    *,
    teacher_model: torch.nn.Module | None = None,
    global_step: int = 0,
    model_kwargs: Mapping[str, Any] | None = None,
) -> Tuple[Tensor, Dict[str, Tensor], SplitFisherContext]:
    """Pair prior samples to data order and return split-teacher context."""
    if data.shape[0] != prior.shape[0]:
        raise ValueError("data and prior minibatches must have equal size")

    zero = torch.zeros((), device=data.device, dtype=torch.float32)
    default_metrics = {
        "ot_cost": zero,
        "independent_cost": zero,
        "ot_relative_gain": zero,
        "ot_solve_ms": zero,
        "coupling_base_cost": zero,
        "coupling_fisher_cost": zero,
        "coupling_fisher_schedule": zero,
        "coupling_fisher_alpha": zero,
        "coupling_fisher_confidence": zero,
        "coupling_fisher_defect": zero,
        "coupling_fisher_active": zero,
    }
    if config.method == "independent":
        return prior, default_metrics, SplitFisherContext()

    started = time.perf_counter()
    base_name = (
        config.cost
        if config.cost in {"euclidean", "angular"}
        else config.fisher_base_cost
    )
    base_cost = _geometric_cost(data, prior, base_name, config.eps)
    cost = base_cost
    fisher_cost = torch.zeros_like(base_cost)
    schedule = fisher_schedule(config, global_step)
    active = should_compute_fisher(config, global_step)
    confidence = torch.zeros(prior.shape[0], device=prior.device, dtype=torch.float32)
    mix = torch.zeros_like(confidence)
    defect = torch.zeros_like(confidence)
    split_endpoint = None

    if active:
        if teacher_model is None:
            raise ValueError(f"{config.cost} coupling requires teacher_model")
        direct_endpoint, split_endpoint = _teacher_endpoints(
            teacher_model,
            prior,
            config.fisher_midpoint,
            model_kwargs,
            need_split=config.cost == "split_fisher",
        )
        data_prob = low_frequency_distribution(
            data,
            pool_size=config.fisher_pool_size,
            temperature=config.fisher_feature_temperature,
            eps=config.eps,
        )
        direct_prob = low_frequency_distribution(
            direct_endpoint,
            pool_size=config.fisher_pool_size,
            temperature=config.fisher_feature_temperature,
            eps=config.eps,
        )
        fisher_cost = fisher_rao_pairwise_cost(data_prob, direct_prob, config.eps)
        if config.cost == "teacher_fisher":
            confidence = torch.ones_like(confidence)
            mix = torch.full_like(confidence, schedule)
        else:
            assert split_endpoint is not None
            split_prob = low_frequency_distribution(
                split_endpoint,
                pool_size=config.fisher_pool_size,
                temperature=config.fisher_feature_temperature,
                eps=config.eps,
            )
            defect = fisher_hellinger_per_sample(direct_prob, split_prob)
            confidence = torch.exp(
                -defect / config.fisher_confidence_temperature
            ).clamp(0.0, 1.0)
            mix = schedule * config.fisher_alpha * confidence

        base_normalized = _normalize_for_mixing(base_cost, config.eps)
        fisher_normalized = _normalize_for_mixing(fisher_cost, config.eps)
        # Matrices use data rows and prior columns; confidence is prior-wise.
        cost = (1.0 - mix.unsqueeze(0)) * base_normalized + mix.unsqueeze(0) * fisher_normalized

    if config.normalize_cost:
        cost = cost / cost.max().clamp_min(config.eps)

    # SciPy's assignment solver rejects NaN/Inf entries.  This should not be
    # reached in normal training, but a transient non-finite teacher output
    # should fail soft at the coupling boundary instead of killing a long run.
    cost = torch.nan_to_num(cost, nan=1.0e6, posinf=1.0e6, neginf=0.0)

    from scipy.optimize import linear_sum_assignment

    row_indices, column_indices = linear_sum_assignment(cost.cpu().numpy())
    row = torch.as_tensor(row_indices, device=data.device, dtype=torch.long)
    column = torch.as_tensor(column_indices, device=data.device, dtype=torch.long)
    permutation = torch.empty(data.shape[0], device=data.device, dtype=torch.long)
    permutation[row] = column

    independent_cost = cost.diagonal().mean()
    ot_cost = cost[row, column].mean()
    relative_gain = (independent_cost - ot_cost) / independent_cost.clamp_min(config.eps)
    solve_ms = torch.as_tensor(
        (time.perf_counter() - started) * 1000.0,
        device=data.device,
        dtype=torch.float32,
    )
    selected_base = base_cost[row, column].mean()
    selected_fisher = (
        fisher_cost[row, column].mean() if active else zero
    )
    metrics = {
        "ot_cost": ot_cost.detach(),
        "independent_cost": independent_cost.detach(),
        "ot_relative_gain": relative_gain.detach(),
        "ot_solve_ms": solve_ms,
        "coupling_base_cost": selected_base.detach(),
        "coupling_fisher_cost": selected_fisher.detach(),
        "coupling_fisher_schedule": torch.as_tensor(schedule, device=data.device),
        "coupling_fisher_alpha": mix.mean().detach(),
        "coupling_fisher_confidence": confidence.mean().detach(),
        "coupling_fisher_defect": defect.mean().detach(),
        "coupling_fisher_active": torch.as_tensor(float(active), device=data.device),
    }
    context = SplitFisherContext(
        active=active and config.cost == "split_fisher" and split_endpoint is not None,
        teacher_split_endpoint=(
            split_endpoint.index_select(0, permutation).detach()
            if split_endpoint is not None
            else None
        ),
        confidence=(
            confidence.index_select(0, permutation).detach() if active else None
        ),
        schedule=schedule,
    )
    return prior.index_select(0, permutation), metrics, context


@torch.no_grad()
def couple_prior_to_data(
    data: Tensor,
    prior: Tensor,
    config: CouplingConfig,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Compatibility wrapper for geometric coupling callers."""
    paired, metrics, _ = couple_prior_to_data_with_context(data, prior, config)
    return paired, metrics
