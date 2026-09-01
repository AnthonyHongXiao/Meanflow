"""MeanFlow with the three Bellman objectives used in the final CIFAR-10 study."""

# ### %%%% FINAL MATCHED RESULT LEDGER (2026-09-01)
# The losses below are the mean of each seed's last 20 logged updates.  Time is
# training wall time per seed for 12,000 post-training steps.  FID/IS use 50,176
# generated one-step samples (50,000 requested) and seeds 11, 12, and 13.
#
# | method     | main_w | relax_w | total_loss | main_loss | relax_loss | hours | FID v | IS ^   |
# |------------|-------:|--------:|-----------:|----------:|-----------:|------:|------:|-------:|
# | MeanFlow   | 1.000  | 0.000   | 5.497599   | 5.497599  | 0.000000   | 1.365 | 5.7847| 8.8475 |
# | Bellman1.0 | 1.000  | 0.125   | 5.498002   | 5.497459  | 0.000542   | 1.845 | 5.7972| 8.8435 |
# | Bellman2.0 | 1.000  | 5.000   | 5.527933   | 5.505476  | 0.022457   | 2.345 | 5.7258| 8.8530 |
# | Bellman3.0 | 1.000  | 7.500   | 5.546128   | 5.512389  | 0.033739   | 3.005 | 5.6728| 8.8584 |
#
# Bellman 3.0 improved paired FID by 0.1119 versus MeanFlow and by 0.0531
# versus Bellman 2.0, winning all three seeds.  These are step-matched, not
# compute-matched, results; the larger Bellman objectives cost more per update.

import numpy as np
import torch
from torch.func import jvp


def _batch_view(values, ndim):
    return values.reshape(values.shape[0], *([1] * (ndim - 1)))


def _unwrap(model):
    return model.module if hasattr(model, "module") else model


def shortdf_relaxation(
    dist_t2r,
    dist_m2r,
    edge_m2t,
    margin,
    *,
    target_mix=0.0,
):
    """Apply an entry-wise Bellman relaxation before spatial reduction.

    ``dist_m2r`` and ``edge_m2t`` may have a leading candidate dimension.
    A single candidate exactly reproduces Bellman 2.0.  Multiple candidates
    use a confidence-corrected minimum: ``min + mix * (max - min)``.
    """
    # ### %%%% BELLMAN 2/3 CORE: stop gradients through every teacher target.
    # ReLU is the genuine ShortDF non-negative path update.  Crucially, the
    # following comparisons stay entry-wise; no MSE or spatial mean is taken
    # until after the dominance mask has selected violating tensor entries.
    candidates = torch.relu(dist_m2r.detach() + edge_m2t.detach())
    if candidates.ndim == dist_t2r.ndim:
        candidates = candidates.unsqueeze(0)
    # ### %%%% BELLMAN 3.0 CHANGE: robustly combine two stratified path targets.
    # Bellman 2.0 has one candidate, so min=max and this is exactly a no-op.
    # Bellman 3.0 uses min + 0.25*(max-min), retaining most of the best-path
    # benefit without trusting a noisy hard minimum completely.
    candidate_min = candidates.amin(dim=0)
    candidate_max = candidates.amax(dim=0)
    target_disagreement = candidate_max - candidate_min
    dist_update = candidate_min + target_mix * target_disagreement + margin
    relax_mask = dist_t2r > dist_update
    relax = relax_mask.float() * (dist_t2r - dist_update)
    return relax.mean(), {
        "relax_mask_rate": relax_mask.float().mean().detach(),
        "dist_t2r": dist_t2r.mean().detach(),
        "dist_m2r": dist_m2r.mean().detach(),
        "edge_m2t": edge_m2t.mean().detach(),
        "dist_update": dist_update.mean().detach(),
        "target_disagreement": target_disagreement.mean().detach(),
    }


class MeanFlowRelaxLoss:
    """Original MeanFlow main loss plus a selectable Bellman relaxation.

    ``bellman1`` is the old complete two-step EMA rollout comparison.
    ``bellman2`` is the genuine ShortDF live-EMA + delayed-graph decomposition.
    ``bellman3`` adds two stratified targets and a confidence correction; its
    periodic graph refresh is implemented in :mod:`train`.
    """

    def __init__(
        self,
        path_type="linear",
        weighting="adaptive",
        time_sampler="logit_normal",
        time_mu=-2.0,
        time_sigma=2.0,
        ratio_r_not_equal_t=0.75,
        adaptive_p=0.75,
        main_weight=1.0,
        relax_weight=1.0,
        relax_margin=1e-4,
        bellman_version="bellman2",
        bellman_midpoints=1,
        bellman_target_mix=0.25,
    ):
        self.path_type = path_type
        self.weighting = weighting
        self.time_sampler = time_sampler
        self.time_mu = time_mu
        self.time_sigma = time_sigma
        self.ratio_r_not_equal_t = ratio_r_not_equal_t
        self.adaptive_p = adaptive_p
        self.main_weight = main_weight
        self.relax_weight = relax_weight
        self.relax_margin = relax_margin
        if bellman_version not in {"bellman1", "bellman2", "bellman3"}:
            raise ValueError("unknown Bellman version")
        if bellman_midpoints < 1:
            raise ValueError("bellman_midpoints must be positive")
        if not 0.0 <= bellman_target_mix <= 1.0:
            raise ValueError("bellman_target_mix must be in [0, 1]")
        self.bellman_version = bellman_version
        self.bellman_midpoints = bellman_midpoints
        self.bellman_target_mix = bellman_target_mix

    def interpolant(self, time):
        if self.path_type == "linear":
            return 1.0 - time, time, -1.0, 1.0
        if self.path_type == "cosine":
            alpha = torch.cos(time * np.pi / 2)
            sigma = torch.sin(time * np.pi / 2)
            d_alpha = -np.pi / 2 * torch.sin(time * np.pi / 2)
            d_sigma = np.pi / 2 * torch.cos(time * np.pi / 2)
            return alpha, sigma, d_alpha, d_sigma
        raise ValueError(f"unknown path_type: {self.path_type}")

    def sample_time_steps(self, batch_size, device):
        if self.time_sampler == "uniform":
            samples = torch.rand(batch_size, 2, device=device)
        elif self.time_sampler == "logit_normal":
            samples = torch.randn(batch_size, 2, device=device)
            samples = torch.sigmoid(samples * self.time_sigma + self.time_mu)
        else:
            raise ValueError(f"unknown time_sampler: {self.time_sampler}")
        samples, _ = torch.sort(samples, dim=1)
        r, t = samples[:, 0], samples[:, 1]
        equal = torch.rand(batch_size, device=device) < 1.0 - self.ratio_r_not_equal_t
        return torch.where(equal, t, r), t

    def main_loss(self, model, z_t, r, t, v_t):
        """Compute the unchanged original MeanFlow identity objective."""
        u_t2r = model(z_t, r, t)

        def interval_fn(z, r_arg, t_arg):
            return _unwrap(model)(z, r_arg, t_arg)

        with torch.no_grad():
            _, du_dt = jvp(
                interval_fn,
                (z_t, r, t),
                (v_t, torch.zeros_like(r), torch.ones_like(t)),
            )
        target_t2r = v_t - _batch_view(t - r, z_t.ndim) * du_dt
        error = u_t2r - target_t2r.detach()
        squared = error.float().flatten(1).square().sum(1)
        if self.weighting == "adaptive":
            weights = 1.0 / (squared.detach() + 1e-3).pow(self.adaptive_p)
            loss = (weights * squared).mean()
        else:
            loss = squared.mean()
        return loss, u_t2r, error.float().square().mean().detach()

    def _sample_midpoints(self, r, t, count, device_index):
        """Stratify candidate splits without perturbing the training RNG."""
        # ### %%%% BELLMAN 3.0 CHANGE: one sample per equal-width time stratum.
        # Forking RNG ensures that changing the number of Bellman candidates
        # does not silently change the data/noise stream used by MeanFlow.
        devices = [device_index] if device_index is not None else []
        with torch.random.fork_rng(devices=devices):
            unit = torch.rand(count, *r.shape, device=r.device)
        strata = torch.arange(count, device=r.device, dtype=r.dtype)
        strata = strata.reshape(count, *([1] * r.ndim))
        fractions = (strata + unit) / count
        return r.unsqueeze(0) + fractions * (t - r).unsqueeze(0)

    @torch.no_grad()
    def bellman1_target(self, teacher_model, z_t, z_r, r, t):
        """Bellman 1.0: compare against complete EMA two-step rollouts."""
        devices = [z_t.device.index] if z_t.is_cuda else []
        midpoints = self._sample_midpoints(
            r, t, self.bellman_midpoints, devices[0] if devices else None
        )
        targets = []
        # ### %%%% BELLMAN 1.0 (OLD): recursively roll the same teacher over
        # t->m and m->r, then compare the complete endpoint error with the
        # student's direct t->r error.  This near-tied, nonstationary target was
        # the principal failure found by the experiments.
        for m in midpoints:
            gap_t2m = _batch_view(t - m, z_t.ndim)
            gap_m2r = _batch_view(m - r, z_t.ndim)
            z_t2m = z_t - gap_t2m * teacher_model(z_t, m, t)
            z_t2m2r = z_t2m - gap_m2r * teacher_model(z_t2m, r, m)
            targets.append((z_t2m2r - z_r).abs())
        target_stack = torch.stack(targets)
        return target_stack, torch.zeros_like(target_stack)

    @torch.no_grad()
    def shortdf_target(self, graph_model, ema_model, z_t, z_r, r, t):
        """Bellman 2/3: truth-anchored continuation plus path edge."""
        devices = [z_t.device.index] if z_t.is_cuda else []
        count = 1 if self.bellman_version == "bellman2" else self.bellman_midpoints
        midpoints = self._sample_midpoints(
            r, t, count, devices[0] if devices else None
        )

        gap_t2r = _batch_view(t - r, z_t.ndim)
        # ### %%%% BELLMAN 2.0 MAIN CHANGE: split the target across two teachers.
        # The delayed graph model estimates the path-edge correction while the
        # live EMA estimates only the truth-anchored remaining segment.  This
        # avoids Bellman 1.0's complete recursively rolled-out teacher target.
        graph_u_t2r = graph_model(z_t, r, t)
        graph_z_t2r = z_t - gap_t2r * graph_u_t2r
        distances, edges = [], []
        for m in midpoints:
            gap_m2r = _batch_view(m - r, z_t.ndim)
            z_m = z_r + gap_m2r * graph_u_t2r
            z_t2m = graph_z_t2r + gap_m2r * graph_u_t2r

            graph_z_m2r = z_m - gap_m2r * graph_model(z_m, r, m)
            graph_z_t2m2r = z_t2m - gap_m2r * graph_model(z_t2m, r, m)
            # ### %%%% Keep absolute error entry-wise as requested.  The signed
            # difference of absolute errors is ShortDF's graph edge m->t.
            error_m2r = (graph_z_m2r - z_r).abs()
            error_t2m2r = (graph_z_t2m2r - z_r).abs()
            edges.append(error_t2m2r - error_m2r)

            ema_z_m2r = z_m - gap_m2r * ema_model(z_m, r, m)
            distances.append((ema_z_m2r - z_r).abs())
        return torch.stack(distances), torch.stack(edges)

    def __call__(self, model, images, *, ema_model=None, graph_model=None):
        r, t = self.sample_time_steps(images.shape[0], images.device)
        noise = torch.randn_like(images)
        alpha_t, sigma_t, d_alpha_t, d_sigma_t = self.interpolant(
            _batch_view(t, images.ndim)
        )
        z_t = alpha_t * images + sigma_t * noise
        v_t = d_alpha_t * images + d_sigma_t * noise

        main_raw, u_t2r, main_mse = self.main_loss(model, z_t, r, t, v_t)
        main_loss = self.main_weight * main_raw

        zero = main_loss * 0.0
        relax_raw = zero
        metrics = {
            "relax_mask_rate": zero.detach(),
            "dist_t2r": zero.detach(),
            "dist_m2r": zero.detach(),
            "edge_m2t": zero.detach(),
            "dist_update": zero.detach(),
            "target_disagreement": zero.detach(),
        }
        if self.relax_weight > 0:
            if ema_model is None:
                raise ValueError("ema_model is required when relax_weight > 0")
            if self.bellman_version != "bellman1" and graph_model is None:
                raise ValueError("graph_model is required for Bellman 2/3")
            alpha_r, sigma_r, _, _ = self.interpolant(_batch_view(r, images.ndim))
            z_r = alpha_r * images + sigma_r * noise
            z_t2r = z_t - _batch_view(t - r, images.ndim) * u_t2r
            # ### %%%% The direct student distance is L1 per tensor entry.  Do
            # not reduce it before shortdf_relaxation builds the dominance mask.
            dist_t2r = (z_t2r - z_r).abs()
            # ### %%%% This is the single clean switch among all three versions.
            if self.bellman_version == "bellman1":
                teacher_model = graph_model if graph_model is not None else ema_model
                dist_m2r, edge_m2t = self.bellman1_target(
                    teacher_model, z_t, z_r, r, t
                )
            else:
                dist_m2r, edge_m2t = self.shortdf_target(
                    graph_model, ema_model, z_t, z_r, r, t
                )
            target_mix = (
                self.bellman_target_mix
                if dist_m2r.shape[0] > 1
                else 0.0
            )
            relax_raw, metrics = shortdf_relaxation(
                dist_t2r,
                dist_m2r,
                edge_m2t,
                self.relax_margin,
                target_mix=target_mix,
            )

        # ### %%%% The printed losses are already weighted so their sum equals
        # total_loss exactly: total = main_weight*main_raw + relax_weight*relax_raw.
        relax_loss = self.relax_weight * relax_raw
        return {
            "total_loss": main_loss + relax_loss,
            "main_loss": main_loss,
            "relax_loss": relax_loss,
            "main_mse": main_mse,
            **metrics,
        }
