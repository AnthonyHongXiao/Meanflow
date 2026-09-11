# Bellman + MeanFlow: four-GPU experiment

Active version: velocity-output MeanFlow main loss plus a max-based, linear
velocity-error relaxation. The core formulas are explicit in
[meanflow/loss.py](meanflow/loss.py).

**Start here: [four-H100 setup and experiment instructions](RUN_4GPU.md).**

The `bellman-max-4gpu` branch is the new implementation. The repository's old
`main` branch retains the earlier Bellman 1/2/3 study and its historical results.

## Experiment

Four GPUs cooperate on each run (batch 32/GPU, total 128); 12 runs execute
sequentially. Weights are `0.003, 0.01, 0.03, 0.1`; learning rates are
`1e-5, 3e-5, 6e-5`. Every run starts from the same official pretrained
`net_ema1` weights, uses a fresh optimizer, and trains for 4,000 updates.

Before any training, the runner verifies the initial model with exactly
50,000 generated images, 1 NFE, and the same evaluation protocol as the
sweep. Initial FID must be finite and **below 2.9** or the sweep stops.
No successful 2.8 reproduction is claimed before this gate is actually run.

After following the installation instructions:

```bash
python meanflow/scripts/run_bellman_sweep.py --dry_run
python meanflow/scripts/run_bellman_sweep.py --gpus 0,1,2,3
```

The runner downloads the checkpoint linked by the
[upstream demo](https://github.com/Gsunshine/py-meanflow/blob/main/meanflow/demo.ipynb)
if it is not already present. See [RUN_4GPU.md](RUN_4GPU.md) for custom paths,
resuming, results, and validation limits.

## Tests and provenance

```bash
PYTHONPATH=meanflow:meanflow/tests python -m unittest discover -s meanflow/tests -v
```

Tests include a small real U-Net, four-process Gloo loss/gradient checks,
checkpoint initialization/resuming, step limits, FID-pipeline counts, and
the sweep's acceptance rules. CPU tests are not H100/FID measurements.

Based on [Gsunshine/py-meanflow](https://github.com/Gsunshine/py-meanflow), with
its [LICENSE](LICENSE) retained. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The original README and pre-sweep sources are preserved in
[archive/pre_sweep_20260911](archive/pre_sweep_20260911/README.md).
