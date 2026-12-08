"""Destination-state coordinates for an interval-average velocity checkpoint."""

import torch


def time_view(time, state):
    if time.shape != (state.shape[0],):
        raise ValueError("Expected times of shape [batch].")
    return time.reshape(-1, *([1] * (state.ndim - 1)))


def destination(state, r, t, velocity):
    if state.shape != velocity.shape:
        raise ValueError("State and average velocity must have identical shapes.")
    return state - time_view(t - r, state) * velocity


def scaled_endpoint_residual(direct, composed, r, t, min_span):
    span = time_view(t - r, direct)
    # The mask is shared with the velocity branch. The clamp is used only on
    # discarded short spans and keeps diagonal examples finite.
    return (composed - direct) / span.clamp_min(min_span)


def step(predict, state, r, t, parameterization="velocity"):
    if parameterization == "velocity":
        return destination(state, r, t, predict(state, r, t))
    if parameterization == "x_t":
        return predict(state, r, t)
    raise ValueError(f"Unknown parameterization {parameterization}")


def state_predictor(predict_velocity):
    def predict(state, r, t):
        return destination(state, r, t, predict_velocity(state, r, t))

    return predict
