"""Small helpers for the velocity-output network's state transition."""

import torch


def batch_view(time, z):
    """Broadcast one time per sample; (B,) becomes (B, 1, 1, 1) for images."""
    time = torch.as_tensor(time, device=z.device, dtype=z.dtype)
    if time.numel() == 1:
        time = time.expand(z.shape[0])
    return time.reshape(z.shape[0], *([1] * (z.ndim - 1)))


def model_output_to_state(z, r, t, model_output, param="velocity"):
    """Convert predicted average velocity into the state z - (t-r) * velocity."""
    if param != "velocity":
        raise ValueError("Only velocity-output models are supported")
    return z - (batch_view(t, z) - batch_view(r, z)) * model_output


def predict_state_at_r(model, z, r, t, y=None, param="velocity"):
    """Call model(z, r, t, y), then convert its velocity output to a state."""
    return model_output_to_state(z, r, t, model(z, r, t, y), param)
