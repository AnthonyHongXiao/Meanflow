"""iMF Eq.12 with a shared boundary head, fixed ZhuYu CFG and online Bellman."""
import torch
from torch.func import jvp
from obs_bellmanflow_sweep_loss import (
    apply_label_dropout, sample_official_times, two_hop_online_target,
)
from parametrization import batch_view


@torch.no_grad()
def boundary_and_target(model, z, t, labels, dropped, ref, args):
    """Keep the checkpoint's fixed guided target. Only the tangent is replaced."""
    v = model(z, t, t, y=labels).float()
    use = (~dropped) & (t >= args.cfg_min_t) & (t <= args.cfg_max_t)
    guide = ref.float().clone()
    if use.any():
        tk = t[use]
        uncond = model(z[use], tk, tk, y=torch.full_like(labels[use], args.num_classes))
        guide[use] = (args.cfg_omega * ref[use].float() + args.cfg_kappa * v[use]
                      + (1 - args.cfg_omega - args.cfg_kappa) * uncond.float())
    return v, guide


def compound(model, z, r, t, labels, v):
    with torch.no_grad():
        _, du = jvp(lambda x, a, b: model(x, a, b, y=labels),
                    (z, r, t), (v.detach(), torch.zeros_like(r), torch.ones_like(t)))
    u = model(z, r, t, y=labels).float()
    return u, u + batch_view(t-r, z) * du.detach().float(), du.detach().float()


def compute_losses(model, _ema, images, labels, args):
    assert args.parameterization == 'velocity' and args.method == 'imf_bellman'
    assert args.bellman_space in ('state', 'velocity') and args.weighting == 'adaptive'
    assert args.ratio_r_not_equal_t == 0.5 and args.bellman_weight > 0
    labels, dropped = apply_label_dropout(labels, args.cfg_prob, args.num_classes)
    r, t = sample_official_times(args, images.shape[0], images.device)
    tv = batch_view(t, images)
    noise = torch.randn_like(images)
    z = (1 - tv)*images + tv*noise
    tangent, target = boundary_and_target(model, z, t, labels, dropped, noise-images, args)
    u, V, du = compound(model, z, r, t, labels, tangent)
    squared = (V-target.detach()).square().flatten(1).sum(1)
    den = (squared.detach()+args.norm_eps).pow(args.adaptive_p)
    main = (squared/den).mean()

    # Use the same detached two-hop target for both ablations. The direct
    # state difference is -h times the velocity difference for h > .02.
    two = two_hop_online_target(model, z, labels, r, t, u.detach())
    h = t-r
    e = u - two['average_velocity'].float()
    err_v = e.square().flatten(1).mean(1)
    err_x = h.square()*err_v
    can = h > args.relax_min_span
    started = int(args.current_step) >= args.relax_start_step
    active = can & started
    per = err_x if args.bellman_space == 'state' else err_v
    relax = (per*active.float()).mean()
    weight = args.bellman_weight
    total = main + weight*relax
    with torch.no_grad():
        off = (h>0).float()
        raw = squared.detach()/images[0].numel()
        opt = (per.detach()*can.float()).mean()
        d = dict(loss=total.detach(),main_loss=main.detach(),imf_loss=main.detach(),
                 bellman_loss=relax.detach(),weighted_bellman_loss=weight*relax.detach(),
                 eligible_bellman_loss=opt/can.float().mean().clamp_min(1e-7),
                 bellman_if_enabled=opt, bellman_xt_raw=(err_x*can).mean(),
                 bellman_vt_raw=(err_v*can).mean(),
                 raw_mse=raw.mean(), raw_mse_diag_sum=(raw*(1-off)).mean(),
                 off_fraction=off.mean(), off_mse_sum=(raw*off).mean(), gap_mean=h.mean(),
                 jvp_norm=du.square().mean().sqrt(), tangent_rms=tangent.square().mean().sqrt(),
                 guided_target_rms=target.square().mean().sqrt(),
                 tangent_target_gap=(tangent-target).square().mean().sqrt(),
                 teacher_selected_fraction=active.float().mean(), valid_fraction=can.float().mean(),
                 bellman_active_fraction=active.float().mean(), relax_started=z.new_tensor(float(started)),
                 adaptive_weight_mean=den.reciprocal().mean())
    return total,d,(main,relax)
