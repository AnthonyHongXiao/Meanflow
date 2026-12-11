# CIFAR‑10 MeanFlow post-training

The experiments start from the Gsunshine PyTorch v1 EMA1 release. The initial ablation used 1,500 optimizer steps and the long-run study covers velocity and endpoint training. Reported FID-50K entries each use 50,000 generated samples.

- [中文实验汇总、最终 FID 与采样算法](CIFAR10-续训实验汇总.md)
- [Initial uniform NFE 1, 2, and 4 ablation](cifar10-initial-uniform-ablation.md)
- [Three-seed NFE 1 table](CIFAR10-NFE1-three-seeds.md)
- [Data used for the Chinese report](cifar10-report-data.json)
- [Three-seed metrics](cifar10-nfe1-three-seed-metrics.json)
- [Learning rate 2e−7 metrics](cifar10-nfe1-lr2e-7-metrics.json)

The original training and evaluation entry points are described in the [experiment handoff](../../EXPERIMENT_HANDOFF.md).

The [raw initial metrics](cifar10-initial-uniform-metrics.json) retain the original FID precision and training protocols for all 28 configurations. The [sampler study](sampler-study.md) provides the 6K training and sampler evaluation commands.

The [completed 6,000-step NFE 1 comparison](CIFAR10-NFE1-6K.md) includes the matched 1,500-step comparison.

- [Final four-seed FID-50K table](metrics/cifar-posttraining-four-seeds/final-result.json)
- [Held-out geometric rollout validation](metrics/cifar-geometric-rollout/final-result.json)

## Geometric rollout sampler

The [sampler implementation](../../geometric_rollout.py) exposes
`calibrate_six_step(score)` for grid selection and `rollout(net, noise, schedule)`
for sampling with the Gsunshine average-velocity network. The score callback
accepts a schedule, sampling seed, and sample count and returns FID with the same
checkpoint and reference set within each stage.

Run the archived calibration replay from the repository root with Python 3.10 or newer.

```sh
python reproduction/geometric_rollout.py
```

The command uses the [76 measured FIDs](metrics/cifar-geometric-rollout/scored-rollouts.json)
to reproduce the selected six-step grids and the two-seed held-out means.
