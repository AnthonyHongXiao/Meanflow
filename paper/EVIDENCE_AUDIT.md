# Evidence audit and algorithm decision

Literature checked through 2026-08-21. The remote training server was not
reachable during this audit, so empirical claims use only complete artifacts
preserved in the local `ECMeanFlow` folder.

## Decision

| Candidate | Theory | Complete local evidence | Compute | Decision |
|---|---|---:|---:|---|
| Plain MeanFlow | Exact MF differential identity | FID 19.692 at 100k | 0.416 s/update | **Best supported local algorithm** |
| Historical Bellman MF | Conditional path minimum + EMA distillation | FID 21.267 at 100k | 0.464 s/update | Reject under current evidence |
| Current Bellman reweighting | Preserves MF target; selection changes weights | None at long scale | Extra teacher calls | Untested ablation |
| iMF | Stable velocity-space regression | External only | Not measured locally | Strong next baseline |
| FlowConsist | Marginal-trajectory JVP + rectification | External only | Not measured locally | Best-aligned literature direction |
| AlignFlow + MF | Quadratic semi-discrete OT coupling | External only | Authors report <1% coupling cost | Principled coupling baseline |

“Best supported” is intentionally not “best in the world.” FlowConsist reports
the strongest 1-NFE ImageNet-256 FID among the reviewed papers, but that result
has not been reproduced in this codebase.

## Local evidence

All paths below are under `ECMeanFlow/archive/bellman_vs_meanflow_20260816/`.

- `bellman/args.json` and `meanflow/args.json`: matched settings and treatment
  differences.
- `bellman/log.txt`: 100k complete treatment log.
- `meanflow/log.txt`: 160k complete control log.
- `gpu2_gpu6_bellman20h_status.log`: checkpoint evaluations and wall time.
- `../../report_assets/bellman_vs_meanflow_20260816/`: generated grids.

Exact matched 100k metrics:

| Method | FID-10k ↓ | IS ↑ | Training time | Seconds/update |
|---|---:|---:|---:|---:|
| Plain MeanFlow | **19.6917** | 7.3147 ± 0.2300 | 100k portion inferred from 160k run | 0.4157 |
| Bellman MF | 21.2673 | **7.5234 ± 0.2416** | 46,385 s / 100k | 0.4639 |

The IS difference is not an independent-seed uncertainty estimate. It is not
enough to establish an improvement when FID disagrees.

Late Bellman diagnostics averaged over 201 log windows from 90k–100k:

| Diagnostic | Mean |
|---|---:|
| Student direct normalized error | 0.41646 |
| EMA direct normalized error | 0.41510 |
| Selected split normalized error | **0.39146** |
| Selected gain over student | **0.02501 (6.0%)** |
| Dual-gate pass rate | 0.54637 |
| Branch frequency | 0.12498 |

This establishes the central observation: the gate works on its own metric,
but that metric does not predict the better generated marginal.

## Theoretical evidence

1. **Cocycle:** exact ODE flow maps satisfy
   `Phi(t→r) = Phi(k→r) ∘ Phi(t→k)`. Direct and split routes are factorizations
   of one path, not intrinsically different shortest paths.
2. **Conditional endpoint mismatch:** for linear bridge velocity `V` and
   `h=t-r`, the population minimizer of `E||F(Z_t)-Z_r||²` is
   `F(Z_t)=Z_t-h E[V|Z_t]`, an Euler step. MeanFlow targets
   `Z_t-h u(Z_t,r,t)`, the finite marginal flow map.
3. **Selection optimism:** `E[min_j cost_j] <= min_j E[cost_j]`. With
   sub-Gaussian noise, choosing among `K` candidates can create optimism of
   order `sigma sqrt(log K)`.
4. **No new target information:** MeanFlow already samples `(r,t)` in its
   expectation; exact interval composition follows at the population optimum.

## Literature support and overlap

- [MeanFlow](https://arxiv.org/abs/2505.13447): average-velocity identity;
  reported 1-NFE ImageNet-256 FID 3.43.
- [SplitMeanFlow](https://arxiv.org/abs/2507.16884): algebraic interval-splitting
  consistency, without hard candidate comparison.
- [AlphaFlow](https://arxiv.org/abs/2510.20771): separates flow matching and
  consistency gradients; reported FID 2.58.
- [Improved Mean Flows](https://arxiv.org/abs/2512.02012): stable velocity loss;
  reported FID 1.72.
- [FlowConsist](https://arxiv.org/abs/2602.06346): replaces conditional JVP
  direction with learned marginal velocity and rectifies trajectories; reported
  FID 1.52. This is the closest literature support for our diagnosis.
- [Decoupled MeanFlow](https://arxiv.org/abs/2510.24474): converts a pretrained
  flow into a flow map; reported 1-NFE FID 2.16.
- [Pixel MeanFlow](https://arxiv.org/abs/2601.22158): separates image-space
  output from velocity-space loss; reported latent-free FID 2.22.
- [Interval Denoiser](https://arxiv.org/abs/2608.04818): derives an exact
  interval denoiser and studies biased time derivatives in pixel-space models.
- [AlignFlow](https://arxiv.org/abs/2510.15038): semi-discrete quadratic OT plus
  MeanFlow; reports 3.43 → 3.23 on MF-XL/2.
- [OT-MeanFlow3D](https://arxiv.org/abs/2509.22592): minibatch OT plus MeanFlow
  for point clouds.
- [ShortDF](https://arxiv.org/abs/2503.03265) and
  [Chain-of-Trajectories](https://arxiv.org/abs/2603.14704): graph planning for
  diffusion schedules. They do not establish per-pair Bellman distillation for
  a marginal MeanFlow map.

## What would change the decision

The Bellman idea becomes credible if a multi-seed experiment shows improved
FID-50k at matched compute, or if replacing paired `Z_r` with a marginal-teacher
endpoint reverses the result. Until then, the theoretically and empirically
defensible paper is an audit of why local conditional path improvement fails,
not a claim that Bellman MeanFlow beats MeanFlow.
