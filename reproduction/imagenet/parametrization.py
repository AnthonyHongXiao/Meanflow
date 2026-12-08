"""Checkpoint-compatible velocity and destination-state parameterizations.

The official SiT checkpoint always stores a network whose raw tensor is an
interval-average velocity.  A state-parameterized arm exposes the exact same
weights through the public destination map

    S(z_t, r, t) = z_t - (t-r) u_raw(z_t, r, t).

Keeping the adapter outside ``SiT`` makes the official checkpoint strict-load
compatible and keeps sampling unchanged after fine-tuning.
"""

from __future__ import annotations

import torch


VALID_PARAMETERIZATIONS = ("velocity", "state")


def batch_view(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Broadcast one scalar time per sample over a latent tensor."""
    value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    if value.ndim == 0 or value.numel() == 1:
        value = value.reshape(1).expand(reference.shape[0])
    if value.shape != (reference.shape[0],):
        raise ValueError(
            f"Expected one time per sample, got {tuple(value.shape)} for "
            f"batch {reference.shape[0]}"
        )
    return value.reshape(value.shape[0], *([1] * (reference.ndim - 1)))


def average_velocity_to_state(
    z_t: torch.Tensor,
    target_r: torch.Tensor,
    source_t: torch.Tensor,
    average_velocity: torch.Tensor,
) -> torch.Tensor:
    """Return the destination state ``z_r = z_t - (t-r)u``."""
    if z_t.shape != average_velocity.shape:
        raise ValueError("z_t and average_velocity must have identical shapes")
    gap = batch_view(source_t, z_t) - batch_view(target_r, z_t)
    return z_t - gap * average_velocity


def model_output_to_state(
    z_t: torch.Tensor,
    target_r: torch.Tensor,
    source_t: torch.Tensor,
    model_output: torch.Tensor,
    parameterization: str,
) -> torch.Tensor:
    """Interpret a public model output as the state reached at ``target_r``."""
    if parameterization == "state":
        if z_t.shape != model_output.shape:
            raise ValueError("z_t and state output must have identical shapes")
        return model_output
    if parameterization == "velocity":
        return average_velocity_to_state(z_t, target_r, source_t, model_output)
    raise ValueError(f"Unsupported parameterization: {parameterization}")


def raw_network_output_to_public(
    z_t: torch.Tensor,
    target_r: torch.Tensor,
    source_t: torch.Tensor,
    raw_velocity: torch.Tensor,
    parameterization: str,
) -> torch.Tensor:
    """Expose an official raw-velocity network as velocity or destination state."""
    if parameterization == "velocity":
        return raw_velocity
    if parameterization == "state":
        return average_velocity_to_state(z_t, target_r, source_t, raw_velocity)
    raise ValueError(f"Unsupported parameterization: {parameterization}")


def call_public_model(
    model,
    z_t: torch.Tensor,
    target_r: torch.Tensor,
    source_t: torch.Tensor,
    labels: torch.Tensor,
    parameterization: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(public_output, raw_velocity)`` from an official SiT network."""
    raw_velocity = model(z_t, target_r, source_t, y=labels)
    public_output = raw_network_output_to_public(
        z_t, target_r, source_t, raw_velocity, parameterization
    )
    return public_output, raw_velocity
