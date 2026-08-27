# Bellman path distillation vs. plain MeanFlow

## Retained experiment

This report preserves the long CIFAR-10 comparison launched on 2026-08-16: `bellman_mf4_long100k_s0_20260816` versus `mf_control_long160k_s0_20260816`. Both runs used seed 0, independent Gaussian/data coupling, the same U-Net and MeanFlow settings, batch size 128, learning rate `6e-4`, BF16, EMA evaluation, and one-step generation. FID and Inception Score (IS) use 10,240 generated samples. The treatment stopped at 100k updates; the control continued to 160k, so 100k is the matched-step comparison.

## Original Bellman algorithm used in this experiment (15 lines)

```text
1. Sample a clean image x, Gaussian noise eps, and MeanFlow times r < t.
2. Form the linear-path reference states z_t and z_r.
3. Predict the online direct average velocity u_theta(z_t,r,t).
4. Convert it to the direct endpoint Y_student = z_t-(t-r)u_theta.
5. On 1/8 of batches after a 2k-step warm-up, activate the Bellman branch.
6. Keep a frozen online EMA teacher (decay 0.999) for that branch.
7. Place four candidate k values at 20%, 40%, 60%, and 80% of [r,t].
8. For each k, compose the teacher rollout t -> k -> r.
9. Measure each split endpoint's normalized L2 error to reference z_r.
10. Select the candidate k with the smallest error (hard Bellman choice).
11. Also evaluate the same teacher's direct path t -> r.
12. Gate on: selected split beats teacher-direct and online-direct endpoints.
13. For passing samples, apply a squared hinge/ranking term (weight 0.25).
14. Align the student velocity with the selected split velocity (weight 1.0).
15. Optimize L_MF + lambda(L_rank+L_align), with lambda ramped to 0.5.
```

This is the **original distillation/gating treatment**, not the later Bellman reweighting algorithm that preserves the MeanFlow target.

## Corresponding files

- `drift_split.py`: candidate intermediate nodes, EMA split rollouts, hard path selection, dual gate, ranking loss, and velocity alignment.
- `loss.py`: original MeanFlow target and addition of the gated Bellman auxiliary loss.
- `train.py`: model/EMA teacher updates, schedules, CLI configuration, checkpointing, and diagnostics.
- `unet.py`: interval-conditioned prediction of `u_theta(z_t,r,t)`.
- `meanflow_sampler.py`: one-step generation from the learned interval-average velocity.
- `evaluate.py`: sample generation, FID, and Inception Score evaluation.
- `scripts/remote_gpu2_gpu6_bellman20h.sh`: exact launcher and command-line settings for the retained comparison.

The active `drift_split.py`, `loss.py`, and `train.py` were revised after this run. The archived `args.json`, training logs, status log, and launcher under `archive/bellman_vs_meanflow_20260816/` preserve the historical configuration and observations; the 15-line description above records the historical behavior.

## Quantitative results

| Updates | Plain MeanFlow FID | Bellman FID | Plain IS (mean +/- std) | Bellman IS (mean +/- std) |
|---:|---:|---:|---:|---:|
| 25k | 337.628 | 336.259 | 1.342 +/- 0.008 | 1.332 +/- 0.008 |
| 50k | 93.359 | 93.304 | 4.496 +/- 0.156 | 4.543 +/- 0.159 |
| 75k | **27.840** | 29.475 | **7.289 +/- 0.223** | 7.157 +/- 0.249 |
| 100k (matched) | **19.692** | 21.267 | 7.315 +/- 0.230 | **7.523 +/- 0.242** |
| 125k | 17.361 | -- | 7.601 +/- 0.238 | -- |
| 150k | 15.732 | -- | 7.723 +/- 0.247 | -- |
| 160k | 15.666 | -- | 7.707 +/- 0.200 | -- |

At 100k matched updates, Bellman worsened FID by `1.576` (about `8.0%`) while increasing IS by `0.209`. Because this is one seed and a 10,240-sample evaluation, the IS difference is not enough to establish a reliable improvement, especially when FID and IS disagree. The Bellman run took 46,385 seconds for 100k updates (`0.464 s/update`); plain MeanFlow took 66,506 seconds for 160k (`0.416 s/update`), so the auxiliary branch added roughly 12% wall-clock cost per update. The 160k control is useful as a convergence reference but is not a matched-update comparison.

## Sampled images

Each grid contains the same first 64 evaluation indices; only nearest-neighbor enlargement was applied.

### Original Bellman treatment, 100k updates, FID 21.267

![Bellman 100k samples](report_assets/bellman_vs_meanflow_20260816/bellman_100k.png)

### Plain MeanFlow, 100k updates, FID 19.692

![MeanFlow 100k samples](report_assets/bellman_vs_meanflow_20260816/meanflow_100k.png)

### Plain MeanFlow, 160k updates, FID 15.666

![MeanFlow 160k samples](report_assets/bellman_vs_meanflow_20260816/meanflow_160k.png)

The matched sample grids are nearly identical at a glance. The Bellman treatment does not show a consistent qualitative improvement, while the plain control becomes cleaner as training continues.

## Why MeanFlow does not need an added path-comparison loss

MeanFlow already trains an interval-conditioned average velocity over an expectation of sampled endpoint pairs `(r,t)`:

\[
u(x_t,r,t)=\frac{1}{t-r}\int_r^t v(x_\tau,\tau)\,d\tau,
\qquad (r,t)\sim p(r,t).
\]

For any intermediate `k`, the correct flow automatically satisfies the state-aware composition identity

\[
(t-r)u(x_t,r,t)
=(t-k)u(x_t,k,t)+(k-r)u(x_k,r,k).
\]

Thus, sampling many `(r,t)` intervals in the MeanFlow expectation already trains both long and short intervals toward one shared flow. MeanFlow does not explicitly enumerate every multi-hop path, but direct-versus-split agreement is a property of its population optimum rather than a separate desired target.

The additional comparison supplies no new ground-truth information. It instead selects a target produced by a delayed copy of the same model, using noisy per-pair L2 reconstruction error. Hard minimum selection and gating can introduce winner's-curse bias; the EMA teacher is not guaranteed to be superior; and paired L2 improvement need not improve the generated marginal distribution or FID. This explains why the auxiliary loss can slightly perturb or slow MeanFlow without improving its final one-step generator.

## Conclusion

The retained experiment does not support adding the original teacher-student Bellman comparison to MeanFlow. At matched 100k updates it costs more time and produces worse FID, with no convincing visual benefit. The principled default is therefore plain MeanFlow (or a better data coupling such as quadratic semi-discrete OT) without a separate path-comparison loss.
