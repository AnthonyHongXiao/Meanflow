"""Detached online two-hop Bellman regularization in velocity units."""

import torch

from parameterization import destination, scaled_endpoint_residual, state_predictor, time_view


def bellman_residual(predict_velocity, state, r, t, midpoint, parameterization, min_span):
    if min_span <= 0:
        raise ValueError("min_span must be positive.")
    predict_state = state_predictor(predict_velocity)
    if parameterization == "x_t":
        direct = predict_state(state, r, t)
        with torch.no_grad():
            middle = predict_state(state, midpoint, t)
            composed = predict_state(middle, r, midpoint)
        return scaled_endpoint_residual(direct, composed, r, t, min_span)

    if parameterization != "velocity":
        raise ValueError(f"Unknown parameterization {parameterization}")
    direct = predict_velocity(state, r, t)
    with torch.no_grad():
        first = predict_velocity(state, midpoint, t)
        middle = destination(state, midpoint, t, first)
        second = predict_velocity(middle, r, midpoint)
        span = time_view(t - r, state).clamp_min(min_span)
        composed = (time_view(t - midpoint, state) * first +
                    time_view(midpoint - r, state) * second) / span
    return direct - composed


def bellman_loss(predict_velocity, state, r, t, midpoint, parameterization, min_span):
    residual = bellman_residual(predict_velocity, state, r, t, midpoint, parameterization, min_span)
    eligible = (t - r) >= min_span
    return (residual.square().flatten(1).mean(1) * eligible).mean()
