"""Shared (z, r, t, y) interface; the official U-Net embeds (t, t-r)."""

import torch


def batch_view(time, z):
    """Reshape one time per sample so it broadcasts over the sample dimensions.

    For images, ``z`` has shape ``(B, C, H, W)`` and ``time`` normally has
    shape ``(B,)``. The returned tensor has shape ``(B, 1, 1, 1)``, so each
    sample's time is applied to all of that sample's channels and pixels. A
    scalar time is expanded to all ``B`` samples first.
    """
    time = torch.as_tensor(time, device=z.device, dtype=z.dtype)
    if time.numel() == 1:
        time = time.expand(z.shape[0])
    return time.reshape(z.shape[0], *([1] * (z.ndim - 1)))


def model_output_to_state(z, r, t, model_output, param="velocity"):
    """Convert a model's raw output into its predicted state at time ``r``.

    ``z`` is the state at the later time ``t``. ``model_output`` is the tensor
    returned by ``model(z, r, t, y)`` and has the same shape as ``z``. Its
    meaning is determined by ``param``:

    - ``velocity``: ``model_output`` is the predicted average velocity
      ``u_theta(z, r, t)``. Multiply it by the interval length ``t-r`` to get
      the predicted displacement, then subtract that displacement from ``z``.
    - ``state``: ``model_output`` already represents the predicted state at
      time ``r``.
    """
    if param == "velocity":
        # z_hat_r = z_t - (t-r) * u_theta(z_t, r, t)
        return z - (batch_view(t, z) - batch_view(r, z)) * model_output
    if param == "state":
        # In state parametrization, model_output is already z_hat_r.
        return model_output
    raise ValueError(f"Unknown parametrization: {param}")


def predict_state_at_r(model, z, r, t, y=None, param="velocity"):
    """Run the model once and return its predicted state at time ``r``.

    This is a convenience wrapper for two operations:

    1. ``model_output = model(z, r, t, y)`` obtains the model's raw output.
    2. ``model_output_to_state(...)`` interprets it according to ``param``.

    The returned tensor is ``z_hat_r``, a prediction of the earlier state; it
    is not necessarily the reference ``z_r`` constructed from training data.
    """
    model_output = model(z, r, t, y)
    return model_output_to_state(z, r, t, model_output, param)
