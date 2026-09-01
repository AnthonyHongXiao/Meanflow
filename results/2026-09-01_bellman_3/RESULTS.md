# Final MeanFlow/Bellman 1.0/2.0/3.0 result

Run date: 2026-09-01. Total driver wall time: approximately 9 hours 20 minutes.
The experiment finished successfully and released all four GPUs.

## Protocol

- Dataset: CIFAR-10 training split, 50,000 RGB images in the source archive;
  loaded as normalized `3 x 32 x 32` tensors.
- Network: unconditional CNN SongUNet.
- Initialization: the identical open-source MeanFlow checkpoint at step 400,000.
- Post-training: 12,000 updates per arm and seed; seeds 11, 12, and 13.
- GPUs: 0 MeanFlow, 1 Bellman 1.0, 3 Bellman 2.0, 4 Bellman 3.0.
- Evaluation: one function evaluation, sample seed 0, 50,176 generated PNGs
  per run (50,000 requested), FID against CIFAR-10 train and Inception Score.

## Aggregate comparison

| Method | Main/relax weights | Tail total/main/relax losses | Active mask | Train h/seed | FID | IS | Paired FID vs MF |
|---|---:|---:|---:|---:|---:|---:|---:|
| MeanFlow | 1 / 0 | 5.497599 / 5.497599 / 0 | 0 | 1.365 | 5.7847 | 8.8475 | 0 |
| Bellman 1.0 | 1 / 0.125 | 5.498002 / 5.497459 / 0.000542 | 0.3621 | 1.845 | 5.7972 | 8.8435 | +0.0126 |
| Bellman 2.0 | 1 / 5 | 5.527933 / 5.505476 / 0.022457 | 0.3253 | 2.345 | 5.7258 | 8.8530 | -0.0588 |
| Bellman 3.0 | 1 / 7.5 | 5.546128 / 5.512389 / 0.033739 | 0.3407 | 3.005 | 5.6728 | 8.8584 | -0.1119 |

## Per-seed FID / IS

| Seed | MeanFlow | Bellman 1.0 | Bellman 2.0 | Bellman 3.0 |
|---:|---:|---:|---:|---:|
| 11 | 5.7959 / 8.8463 | 5.8106 / 8.8471 | 5.7264 / 8.8587 | 5.6739 / 8.8623 |
| 12 | 5.7699 / 8.8468 | 5.7792 / 8.8419 | 5.7201 / 8.8473 | 5.6666 / 8.8555 |
| 13 | 5.7882 / 8.8494 | 5.8019 / 8.8415 | 5.7311 / 8.8529 | 5.6779 / 8.8574 |

## Finding

The old complete-rollout Bellman target is the principal observed defect:
Bellman 1.0 lost all three final seeds, and a separate two-midpoint delayed-
teacher repair regressed seed-10 FID by `+0.0729`. Bellman 2.0's truth-anchored
three-model decomposition removed that failure and beat MeanFlow on all seeds.
Bellman 3.0's two stratified targets plus 0.25 confidence correction and
1,000-step graph refresh improved over Bellman 2.0 by `-0.0531` mean FID and
`+0.00542` mean IS, also on all three seeds.

The comparison is matched by optimizer updates, not wall-clock compute.
`paired_summary.json` is the authoritative machine-readable record.
