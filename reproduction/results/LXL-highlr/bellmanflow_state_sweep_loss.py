"""State-parameterized BellmanFlow objective for official SiT-B/2 weights.

The checkpoint remains a strict-load-compatible raw average-velocity network.
Every public prediction is converted exactly to the destination state
S(z_t, r, t) = z_t - (t-r) u_raw(z_t, r, t). Both the local target and
detached-online two-hop relaxation are optimized in state space.
"""

from __future__ import annotations

import torch
from torch.func import jvp

from parametrization import batch_view, call_public_model, raw_network_output_to_public


VALID_METHODS = ("bellmanflow_relax",)


def sample_official_times(args, batch_size: int, device: torch.device):
    samples = torch.randn(batch_size, 2, device=device)
    samples = torch.sigmoid(samples * args.time_sigma + args.time_mu)
    samples, _ = torch.sort(samples, dim=1)
    r, t = samples[:, 0], samples[:, 1]
    diagonal = torch.rand(batch_size, device=device) >= args.ratio_r_not_equal_t
    return torch.where(diagonal, t, r), t


def apply_label_dropout(labels: torch.Tensor, probability: float, num_classes: int):
    labels = labels.clone()
    dropped = torch.zeros(labels.shape[0], device=labels.device, dtype=torch.bool)
    if probability > 0:
        dropped = torch.rand(labels.shape[0], device=labels.device) < probability
        labels[dropped] = num_classes
    return labels, dropped


def _guided_path_velocity(model, z_t, velocity, labels, dropped, t, args):
    cfg_mask = (t >= args.cfg_min_t) & (t <= args.cfg_max_t) & (~dropped)
    if not bool(cfg_mask.any().item()):
        return velocity
    indices = torch.where(cfg_mask)[0]
    cfg_z = z_t.index_select(0, indices)
    cfg_t = t.index_select(0, indices)
    cfg_y = labels.index_select(0, indices)
    cfg_velocity = velocity.index_select(0, indices)
    with torch.no_grad():
        combined = model(
            torch.cat([cfg_z, cfg_z]),
            torch.cat([cfg_t, cfg_t]),
            torch.cat([cfg_t, cfg_t]),
            y=torch.cat([cfg_y, torch.full_like(cfg_y, args.num_classes)]),
        )
        conditional, unconditional = combined.chunk(2)
        cfg_value = (
            args.cfg_omega * cfg_velocity
            + args.cfg_kappa * conditional
            + (1.0 - args.cfg_omega - args.cfg_kappa) * unconditional
        )
    guided = velocity.clone()
    guided.index_copy_(0, indices, cfg_value)
    return guided


@torch.no_grad()
def two_hop_online_state_target(model, z_t, labels, r, t):
    """Compose public state maps t -> s -> r with the detached online model."""
    midpoint = r + (t - r) * torch.rand_like(r)
    first_state, first_raw = call_public_model(model, z_t, midpoint, t, labels, "state")
    composed_state, second_raw = call_public_model(
        model, first_state, r, midpoint, labels, "state"
    )
    return {
        "midpoint": midpoint,
        "first_state": first_state,
        "composed_state": composed_state,
        "edge_raw_velocity_gap": (first_raw.float() - second_raw.float()).abs().mean(),
    }


def compute_losses(model, _ema_model, images, labels, args):
    if args.method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}")
    if args.parameterization != "state":
        raise ValueError("This objective requires public destination-state output")
    if args.relax_min_span < 0 or args.relax_start_step < 0:
        raise ValueError("Relaxation span/start must be nonnegative")
    if args.bellman_weight < 0:
        raise ValueError("BellmanFlow relaxation requires a nonnegative weight")
    if not hasattr(args, "current_step"):
        raise ValueError("The trainer must set current_step")

    batch = images.shape[0]
    labels, dropped = apply_label_dropout(labels, args.cfg_prob, args.num_classes)
    r, t = sample_official_times(args, batch, images.device)
    r_view, t_view = batch_view(r, images), batch_view(t, images)
    gap = t_view - r_view
    noise = torch.randn_like(images)
    z_t = (1.0 - t_view) * images + t_view * noise
    path_velocity = _guided_path_velocity(
        model, z_t, noise - images, labels, dropped, t, args
    )

    def public_state(z, target_r, source_t):
        raw = model(z, target_r, source_t, y=labels)
        return raw_network_output_to_public(z, target_r, source_t, raw, "state")

    with torch.no_grad():
        public_primal, path_derivative = jvp(
            public_state,
            (z_t, r, t),
            (path_velocity, torch.zeros_like(r), torch.ones_like(t)),
        )
    live_state, _live_raw = call_public_model(model, z_t, r, t, labels, "state")
    main_target = (public_primal - gap * path_derivative).detach()
    squared = (live_state.float() - main_target.float()).square().flatten(1).sum(1)
    if args.weighting == "adaptive":
        adaptive_denominator = (squared.detach() + args.norm_eps).pow(args.adaptive_p)
        main = (squared / adaptive_denominator).mean()
    else:
        adaptive_denominator = torch.ones_like(squared)
        main = squared.mean()

    two_hop = two_hop_online_state_target(model, z_t, labels, r, t)
    eligible = t - r > args.relax_min_span
    started = int(args.current_step) >= int(args.relax_start_step)
    selected = eligible & started
    state_gap = live_state.float() - two_hop["composed_state"].float()
    relax_per_sample = state_gap.square().flatten(1).mean(1)
    relax = (relax_per_sample * selected.float()).mean()
    eligible_count = eligible.float().sum().clamp_min(1.0)
    eligible_relax_mean = (relax_per_sample * eligible.float()).sum() / eligible_count
    configured_weight = float(args.bellman_weight)
    total = main + configured_weight * relax

    selected_view = batch_view(selected.float(), state_gap)
    selected_elements = (selected.float().sum() * state_gap[0].numel()).clamp_min(1.0)
    mean_abs_gap = (state_gap.detach().abs() * selected_view).sum() / selected_elements
    zero = main.detach() * 0.0
    eligible_fraction = eligible.float().mean().detach()
    selected_fraction = selected.float().mean().detach()
    diagnostics = {
        "loss": total.detach(), "main_loss": main.detach(),
        "bellman_loss": relax.detach(),
        "eligible_bellman_loss": eligible_relax_mean.detach(),
        "weighted_bellman_loss": configured_weight * relax.detach(),
        "configured_bellman_weight": total.detach().new_tensor(configured_weight),
        "effective_bellman_weight": total.detach().new_tensor(configured_weight),
        "jvp_norm": path_derivative.float().square().mean().sqrt().detach(),
        "state_pseudo_target_delta": (live_state.detach().float() - main_target.float()).abs().mean(),
        "teacher_gap": mean_abs_gap.detach(), "map_composition_error": mean_abs_gap.detach(),
        "path_velocity_gap": two_hop["edge_raw_velocity_gap"].detach(),
        "valid_fraction": eligible_fraction,
        "teacher_eligible_fraction": eligible_fraction,
        "teacher_selected_fraction": selected_fraction,
        "teacher_online_fraction": selected_fraction, "teacher_ema_fraction": zero,
        "relax_started": total.detach().new_tensor(float(started)),
        "adaptive_weight_mean": adaptive_denominator.reciprocal().mean().detach(),
        "adaptive_weight_min": adaptive_denominator.reciprocal().min().detach(),
        "adaptive_weight_max": adaptive_denominator.reciprocal().max().detach(),
        "main_grad_norm": zero, "raw_bellman_grad_norm": zero,
        "projected_bellman_grad_norm": zero, "raw_grad_cos": zero,
        "projected_grad_cos": zero, "gradient_conflict": zero,
        "applied_aux_grad_ratio": zero,
        "bellman_active_fraction": selected_fraction,
        "one_step_error": mean_abs_gap.detach(), "two_step_error": zero,
    }
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite state BellmanFlow loss")
    return total, diagnostics, (main, relax)
