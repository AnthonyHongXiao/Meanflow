"""MeanFlow main loss + max-based velocity-error relaxation.

The network returns velocity, not state. The two-step teacher is the current
network evaluated without gradients. Inputs and outputs have shape (B, C, H, W);
the times passed to the network have shape (B,).
"""

import math

import torch
import torch.distributed as dist

from models.time_sampler import sample_two_timesteps


class TwoStepRelaxLoss:
    """Keep the existing training interface; all loss formulas are in __call__."""

    def __init__(self, args):
        self.args = args
        self.relax_weight = args.relax_weight
        self.min_gap = args.relax_min_gap
        if args.param != "velocity":
            raise ValueError("This MeanFlow loss requires --param velocity")
        if not math.isfinite(self.relax_weight) or self.relax_weight < 0:
            raise ValueError("relax_weight must be finite and nonnegative")
        if not math.isfinite(self.min_gap) or self.min_gap < 0:
            raise ValueError("relax_min_gap must be finite and nonnegative")

    def __call__(self, model, x0, y=None, relax_denominator=None):
        if x0.ndim != 4 or x0.shape[0] == 0:
            raise ValueError("x0 must be a nonempty image batch with shape (B, C, H, W)")
        B, C, H, W = x0.shape
        device = x0.device

        # 1. Sample noise and times, in the original MeanFlow sampling order.
        noise = torch.randn_like(x0)
        t, r = sample_two_timesteps(self.args, B, device)
        t_ = t.view(B, 1, 1, 1)
        r_ = r.view(B, 1, 1, 1)
        z_t = (1 - t_) * x0 + t_ * noise
        v_ref = noise - x0

        def u_func(z, r, t):
            return model(z, r, t, y)

        devices = [device.index] if x0.is_cuda else []
        with torch.autocast(device.type, enabled=False):
            # 2. MeanFlow main loss. r is fixed in the JVP: tangent = (v_ref, 0, 1).
            # Restore RNG after JVP so u_pred uses the same dropout masks.
            # Only the ordinary u_pred forward needs a backward graph.
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                _, du_dt = torch.func.jvp(
                    u_func,
                    (z_t, r, t),
                    (v_ref, torch.zeros_like(r), torch.ones_like(t)),
                )
            u_pred = u_func(z_t, r, t)
            meanflow_target = (v_ref - (t_ - r_) * du_dt).detach()

            squared_error = (u_pred - meanflow_target).float().square().sum(dim=(1, 2, 3))
            adaptive_weight = (squared_error.detach() + self.args.norm_eps) ** self.args.norm_p
            main_loss = (squared_error / adaptive_weight).mean()

            relax_loss = torch.zeros((), device=device, dtype=main_loss.dtype)
            active_fraction = torch.zeros_like(relax_loss)
            if self.relax_weight > 0:
                # 3. Student: direct t -> r velocity, compared with noise - x0.
                dist_t2r = (u_pred - v_ref).abs()

                # 4. Teacher: current network, no gradients, random m in [r, t].
                # Isolate teacher randomness from the main training RNG stream.
                with torch.random.fork_rng(devices=devices), torch.no_grad():
                    m = r + (t - r) * torch.rand_like(r)
                    m_ = m.view(B, 1, 1, 1)

                    u_t2m = u_func(z_t, m, t)
                    z_t2m = z_t - (t_ - m_) * u_t2m
                    u_m2r = u_func(z_t2m, r, m)

                    dist_t2m = (u_t2m - v_ref).abs()
                    dist_m2r = (u_m2r - v_ref).abs()
                    dist_update = torch.maximum(dist_t2m, dist_m2r)

                    # Tighter alternative: accumulated two-step velocity error.
                    # It is recorded here, NOT used in the current max version.
                    # h = t_ - r_
                    # h_safe = torch.where(h > 0, h, torch.ones_like(h))
                    # e1 = u_t2m - v_ref
                    # e2 = u_m2r - v_ref
                    # dist_update = (((t_ - m_) * e1 + (m_ - r_) * e2) / h_safe).abs()
                    # For r < t, this is <= torch.maximum(e1.abs(), e2.abs()).

                # 5. ShortDF-style linear hinge: penalize only excess error.
                # No square, no (t-r)^2 weight, and no added margin.
                valid = (t - r > self.min_gap).view(B, 1, 1, 1)
                relax_mask = (dist_t2r > dist_update) & valid
                relax_error = relax_mask.to(u_pred.dtype) * (dist_t2r - dist_update)

                # Average over ALL pixels of valid samples, not only active pixels.
                # Clamp handles batches where every t=r (relax_error is then zero).
                if relax_denominator is None:
                    valid_elements = valid.sum() * C * H * W
                    world_size = 1
                    if dist.is_available() and dist.is_initialized():
                        world_size = dist.get_world_size()
                        dist.all_reduce(valid_elements, op=dist.ReduceOp.SUM)
                    # Gradients are averaged across ranks by train_loop.py.
                    # W * local_sum / global_count gives the global valid-pixel mean.
                    relax_denominator = valid_elements.clamp_min(1) / world_size
                relax_loss = relax_error.sum() / relax_denominator
                active_fraction = relax_mask.sum() / relax_denominator

            # 6. Return a differentiable total and detached values for logging.
            weighted_relax_loss = self.relax_weight * relax_loss
            total_loss = main_loss + weighted_relax_loss
            loss_dict = {
                "loss": total_loss.detach(),
                "main_loss": main_loss.detach(),
                "relax_loss": relax_loss.detach(),
                "weighted_relax_loss": weighted_relax_loss.detach(),
                "relax_active_fraction": active_fraction.detach(),
            }
        return total_loss, loss_dict
