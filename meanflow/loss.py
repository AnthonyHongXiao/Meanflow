"""MeanFlow objectives with minibatch OT and teacher/student refinement."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import numpy as np
import torch
from torch.func import jvp

from coupling import (
    CouplingConfig,
    couple_prior_to_data_with_context,
    fisher_hellinger_per_sample,
    low_frequency_distribution,
)
from drift_split import (
    DriftSplitConfig,
    drift_gated_split_loss,
    drift_split_weight,
    should_compute_drift_split,
)
from multilevel import (
    MultilevelConfig,
    multilevel_refinement_loss,
    refinement_weight,
    should_compute_refinement,
)


Tensor = torch.Tensor


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def _batch_view(values: Tensor, ndim: int) -> Tensor:
    return values.reshape(values.shape[0], *([1] * (ndim - 1)))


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


class MDCMeanFlowLoss:
    """Base MeanFlow/iMF loss plus multilevel defect-controlled distillation.

    ``objective='meanflow'`` reproduces the differential MeanFlow target.
    ``objective='imf'`` uses the network-independent velocity-space regression
    form and an instantaneous-velocity boundary loss.
    """

    def __init__(
        self,
        path_type: str = "linear",
        weighting: str = "adaptive",
        time_sampler: str = "logit_normal",
        time_mu: float = -2.0,
        time_sigma: float = 2.0,
        ratio_r_not_equal_t: float = 0.75,
        adaptive_p: float = 1.0,
        adaptive_c: float = 1e-3,
        label_dropout_prob: float = 0.1,
        cfg_omega: float = 1.0,
        cfg_kappa: float = 0.0,
        cfg_min_t: float = 0.0,
        cfg_max_t: float = 1.0,
        objective: str = "meanflow",
        imf_velocity_weight: float = 1.0,
        coupling: CouplingConfig | None = None,
        drift_split: DriftSplitConfig | None = None,
        multilevel: MultilevelConfig | None = None,
    ) -> None:
        if path_type not in {"linear", "cosine"}:
            raise ValueError("path_type must be linear or cosine")
        if weighting not in {"uniform", "adaptive"}:
            raise ValueError("weighting must be uniform or adaptive")
        if time_sampler not in {"uniform", "logit_normal"}:
            raise ValueError("time_sampler must be uniform or logit_normal")
        if objective not in {"meanflow", "imf"}:
            raise ValueError("objective must be meanflow or imf")

        self.path_type = path_type
        self.weighting = weighting
        self.time_sampler = time_sampler
        self.time_mu = time_mu
        self.time_sigma = time_sigma
        self.ratio_r_not_equal_t = ratio_r_not_equal_t
        self.adaptive_p = adaptive_p
        self.adaptive_c = adaptive_c
        self.label_dropout_prob = label_dropout_prob
        self.cfg_omega = cfg_omega
        self.cfg_kappa = cfg_kappa
        self.cfg_min_t = cfg_min_t
        self.cfg_max_t = cfg_max_t
        self.objective = objective
        self.imf_velocity_weight = imf_velocity_weight
        self.coupling = coupling or CouplingConfig(method="independent")
        self.drift_split = drift_split or DriftSplitConfig(enabled=False)
        self.multilevel = multilevel or MultilevelConfig(enabled=False)

    def interpolant(self, time: Tensor) -> Tuple[Tensor, Tensor, Tensor | float, Tensor | float]:
        if self.path_type == "linear":
            return 1.0 - time, time, -1.0, 1.0

        alpha = torch.cos(time * np.pi / 2)
        sigma = torch.sin(time * np.pi / 2)
        d_alpha = -np.pi / 2 * torch.sin(time * np.pi / 2)
        d_sigma = np.pi / 2 * torch.cos(time * np.pi / 2)
        return alpha, sigma, d_alpha, d_sigma

    def sample_time_steps(self, batch_size: int, device: torch.device) -> Tuple[Tensor, Tensor]:
        if self.time_sampler == "uniform":
            samples = torch.rand(batch_size, 2, device=device)
        else:
            samples = torch.randn(batch_size, 2, device=device)
            samples = torch.sigmoid(samples * self.time_sigma + self.time_mu)

        samples, _ = torch.sort(samples, dim=1)
        r, t = samples[:, 0], samples[:, 1]
        equal_mask = torch.rand(batch_size, device=device) >= self.ratio_r_not_equal_t
        r = torch.where(equal_mask, t, r)
        return r, t

    def _drop_labels(
        self, model: torch.nn.Module, kwargs: Mapping[str, Any], batch_size: int
    ) -> Tuple[Dict[str, Any], Tensor]:
        kwargs = dict(kwargs)
        device = next(_unwrap(model).parameters()).device
        unconditional = torch.zeros(batch_size, dtype=torch.bool, device=device)
        labels = kwargs.get("y")
        if labels is None or self.label_dropout_prob <= 0.0:
            return kwargs, unconditional

        labels = labels.clone()
        num_classes = _unwrap(model).num_classes
        unconditional = torch.rand(batch_size, device=labels.device) < self.label_dropout_prob
        labels[unconditional] = num_classes
        kwargs["y"] = labels
        return kwargs, unconditional

    @torch.no_grad()
    def _guided_velocity_target(
        self,
        model: torch.nn.Module,
        z_t: Tensor,
        r: Tensor,
        t: Tensor,
        v_path: Tensor,
        kwargs: Mapping[str, Any],
        unconditional: Tensor,
    ) -> Tensor:
        labels = kwargs.get("y")
        if labels is None:
            return v_path

        cfg_mask = (
            (t >= self.cfg_min_t)
            & (t <= self.cfg_max_t)
            & (~unconditional)
        )
        indices = torch.nonzero(cfg_mask, as_tuple=False).flatten()
        if indices.numel() == 0:
            return v_path

        local_kwargs = _slice_kwargs(kwargs, indices, z_t.shape[0])
        local_labels = local_kwargs["y"]
        num_classes = _unwrap(model).num_classes
        z = z_t.index_select(0, indices)
        time = t.index_select(0, indices)

        doubled_kwargs = dict(local_kwargs)
        doubled_kwargs["y"] = torch.cat(
            [local_labels, torch.full_like(local_labels, num_classes)], dim=0
        )
        velocities = model(
            torch.cat([z, z], dim=0),
            torch.cat([time, time], dim=0),
            torch.cat([time, time], dim=0),
            **doubled_kwargs,
        )
        v_cond, v_uncond = velocities.chunk(2, dim=0)
        v_cfg = (
            self.cfg_omega * v_path.index_select(0, indices)
            + self.cfg_kappa * v_cond
            + (1.0 - self.cfg_omega - self.cfg_kappa) * v_uncond
        )
        result = v_path.clone()
        result.index_copy_(0, indices, v_cfg)
        return result

    def _adaptive_terms(self, error: Tensor) -> Tuple[Tensor, Tensor]:
        squared = error.float().reshape(error.shape[0], -1).square().sum(dim=1)
        if self.weighting == "adaptive":
            weights = 1.0 / (squared.detach() + self.adaptive_c).pow(self.adaptive_p)
        else:
            weights = torch.ones_like(squared)
        return weights * squared, error.float().square().mean()

    def __call__(
        self,
        model: torch.nn.Module,
        images: Tensor,
        model_kwargs: Mapping[str, Any] | None = None,
        *,
        teacher_model: torch.nn.Module | None = None,
        global_step: int = 0,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        kwargs, unconditional = self._drop_labels(
            model, model_kwargs or {}, images.shape[0]
        )
        batch_size = images.shape[0]
        device = images.device
        r, t = self.sample_time_steps(batch_size, device)
        gap = _batch_view(t - r, images.ndim)

        noise = torch.randn_like(images)
        noise, coupling_metrics, fisher_context = couple_prior_to_data_with_context(
            images,
            noise,
            self.coupling,
            teacher_model=teacher_model,
            global_step=global_step,
            # Current image experiments are unconditional.  A conditional
            # variant must construct class-specific couplings before passing
            # label kwargs to the teacher.
            model_kwargs=None,
        )
        alpha, sigma, d_alpha, d_sigma = self.interpolant(
            _batch_view(t, images.ndim)
        )
        z_t = alpha * images + sigma * noise
        v_path = d_alpha * images + d_sigma * noise
        alpha_r, sigma_r, _, _ = self.interpolant(_batch_view(r, images.ndim))
        z_r_reference = alpha_r * images + sigma_r * noise
        v_target = self._guided_velocity_target(
            model, z_t, r, t, v_path, kwargs, unconditional
        ).detach()

        # Gradient-enabled direct interval prediction.  It is reused by the
        # refinement loss, so the new objective needs no extra student call.
        u = model(z_t, r, t, **kwargs)
        raw_model = _unwrap(model)

        auxiliary_loss = u.sum() * 0.0
        auxiliary_mse = auxiliary_loss.detach()
        if self.objective == "imf":
            v_pred = model(z_t, t, t, **kwargs)
            tangent_velocity = v_pred.detach()
        else:
            v_pred = None
            tangent_velocity = v_target

        def interval_fn(z: Tensor, r_arg: Tensor, t_arg: Tensor) -> Tensor:
            return raw_model(z, r_arg, t_arg, **kwargs)

        # Forward-mode AD still computes the input directional derivative under
        # no_grad, while avoiding an unnecessary backward graph through the
        # frozen regression target.
        with torch.no_grad():
            _, du_dt = jvp(
                interval_fn,
                (z_t, r, t),
                (tangent_velocity, torch.zeros_like(r), torch.ones_like(t)),
            )

        if self.objective == "imf":
            effective_velocity = u + gap * du_dt.detach()
            base_terms, base_mse = self._adaptive_terms(
                effective_velocity - v_target
            )
            auxiliary_terms, auxiliary_mse = self._adaptive_terms(v_pred - v_target)
            base_terms = base_terms + self.imf_velocity_weight * auxiliary_terms
            auxiliary_loss = auxiliary_terms.mean()
        else:
            u_target = v_target - gap * du_dt
            base_terms, base_mse = self._adaptive_terms(u - u_target.detach())

        base_loss = base_terms.mean()

        refinement = u.sum() * 0.0
        refinement_metrics = {
            "refinement_loss": refinement.detach(),
            "defect_1_2": refinement.detach(),
            "defect_2_4": refinement.detach(),
            "gate_mean": refinement.detach(),
            "gate_pass_rate": refinement.detach(),
            "estimated_order": refinement.detach(),
            "eligible_fraction": refinement.detach(),
        }
        ref_lambda = refinement_weight(self.multilevel, global_step)
        branch = teacher_model is not None and should_compute_refinement(
            self.multilevel, global_step, device
        )
        if branch:
            refinement, refinement_metrics = multilevel_refinement_loss(
                student_velocity=u,
                teacher_model=teacher_model,
                z_t=z_t,
                r=r,
                t=t,
                model_kwargs=kwargs,
                config=self.multilevel,
            )

        drift_split = u.sum() * 0.0
        drift_metrics = {
            "drift_split_loss": drift_split.detach(),
            "drift_rank_loss": drift_split.detach(),
            "drift_align_loss": drift_split.detach(),
            "direct_ref_error": drift_split.detach(),
            "split_ref_error": drift_split.detach(),
            "teacher_direct_ref_error": drift_split.detach(),
            "teacher_advantage": drift_split.detach(),
            "path_advantage": drift_split.detach(),
            "drift_gate_mean": drift_split.detach(),
            "drift_gate_pass_rate": drift_split.detach(),
            "drift_student_pass_rate": drift_split.detach(),
            "drift_path_pass_rate": drift_split.detach(),
            "drift_eligible_fraction": drift_split.detach(),
            "bellman_path_cost": drift_split.detach(),
            "bellman_path_entropy": drift_split.detach(),
            "bellman_best_fraction": drift_split.detach(),
            "bellman_candidate_spread": drift_split.detach(),
            "bellman_emphasis_mean": drift_split.detach(),
            "bellman_emphasis_active_mean": drift_split.detach(),
        }
        bellman_emphasis = torch.zeros(batch_size, device=device, dtype=torch.float32)
        drift_lambda = drift_split_weight(self.drift_split, global_step)
        drift_branch = teacher_model is not None and should_compute_drift_split(
            self.drift_split, global_step, device
        )
        if drift_branch:
            drift_split, drift_metrics, bellman_emphasis = drift_gated_split_loss(
                student_velocity=u,
                teacher_model=teacher_model,
                z_t=z_t,
                z_r_reference=z_r_reference,
                clean_reference=images,
                noise_reference=noise,
                path_type=self.path_type,
                r=r,
                t=t,
                model_kwargs=kwargs,
                config=self.drift_split,
            )

        if self.drift_split.objective == "reweight":
            base_sample_weight = 1.0 + drift_lambda * bellman_emphasis
            base_loss = (base_terms * base_sample_weight).mean()
            drift_regularizer = drift_split * 0.0
        else:
            base_sample_weight = torch.ones_like(bellman_emphasis)
            drift_regularizer = drift_lambda * drift_split

        fisher_consistency = u.sum() * 0.0
        fisher_consistency_weight = 0.0
        if (
            fisher_context.active
            and fisher_context.teacher_split_endpoint is not None
            and fisher_context.confidence is not None
            and self.coupling.fisher_consistency_weight > 0.0
        ):
            zeros = torch.zeros(batch_size, device=device, dtype=torch.float32)
            ones = torch.ones_like(zeros)
            student_full_u = model(noise, zeros, ones, **kwargs)
            student_endpoint = noise - student_full_u
            student_prob = low_frequency_distribution(
                student_endpoint,
                pool_size=self.coupling.fisher_pool_size,
                temperature=self.coupling.fisher_feature_temperature,
                eps=self.coupling.eps,
            )
            with torch.no_grad():
                teacher_prob = low_frequency_distribution(
                    fisher_context.teacher_split_endpoint,
                    pool_size=self.coupling.fisher_pool_size,
                    temperature=self.coupling.fisher_feature_temperature,
                    eps=self.coupling.eps,
                )
            per_sample = fisher_hellinger_per_sample(student_prob, teacher_prob)
            confidence = fisher_context.confidence
            fisher_consistency = (
                (confidence * per_sample).sum() / confidence.sum().clamp_min(1e-6)
            )
            fisher_consistency_weight = (
                self.coupling.fisher_consistency_weight * fisher_context.schedule
            )

        total = (
            base_loss
            + ref_lambda * refinement
            + drift_regularizer
            + fisher_consistency_weight * fisher_consistency
        )
        metrics = {
            "loss": total.detach(),
            "base_loss": base_loss.detach(),
            "base_mse": base_mse.detach(),
            "velocity_loss": auxiliary_loss.detach(),
            "velocity_mse": auxiliary_mse.detach(),
            "fisher_consistency_loss": fisher_consistency.detach(),
            "fisher_consistency_weight": torch.as_tensor(
                fisher_consistency_weight, device=device
            ),
            "drift_lambda": torch.as_tensor(drift_lambda, device=device),
            "drift_branch": torch.as_tensor(float(drift_branch), device=device),
            "bellman_base_weight_mean": base_sample_weight.mean().detach(),
            "refinement_lambda": torch.as_tensor(ref_lambda, device=device),
            "refinement_branch": torch.as_tensor(float(branch), device=device),
            **coupling_metrics,
            **drift_metrics,
            **refinement_metrics,
        }
        return total, metrics


# Compatibility name used by upstream scripts.
SILoss = MDCMeanFlowLoss
