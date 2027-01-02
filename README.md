# ARVR-SPFlow: Bellman objectives for MeanFlow

> **请交付 [MUTTON2-DELIVERY-20270102](reproduction/MUTTON2-DELIVERY-20270102.md)**。首轮[盘点](reproduction/results/mutton2-assets-20270102/status.json)已完成。请从 181 经私有通道交付 R041、R040 的 XL/2 EMA 和同名 JSON，GitHub 只回传脱敏进度。112 无需操作。两台源服务器均不运行实验，不改队列。

> 既往单 [I-XL-EVAL-20270101](reproduction/I-XL-EVAL-20270101.md) 的状态见[进度记录](reproduction/results/posttrain-t12-01/status.json)。本次交接不触发旧任务。

> **并行只读盘点 [RETENTION-20261230](reproduction/RETENTION-20261230.md)**。下次同步先回执，连接 112 和 181 后只读盘点全部项目数据和备份，按[重点清单](reproduction/RETENTION-20261230.csv)逐项回传脱敏结论。旧单的主动清理指令暂停。本次不删除文件，不改变训练和队列。

> 上次任务 [RECONNECT-20261229](reproduction/RECONNECT-20261229.md) 的清理记录仅供对账。既有训练、评测及排队按[最近进度](reproduction/results/posttrain-t12-01/status.json)继续。

**β-Flow · ICML 2027 draft v24** · [Paper (PDF)](paper/main.pdf) · [LaTeX](paper/main.tex) · [Bibliography](paper/references.bib) · [Figures, tables and build instructions](paper/)

[Research report 01 (PDF, Chinese)](reproduction/reports/01-bellman-posttraining/report.pdf) · [TeX, plots, tables and scores](reproduction/reports/01-bellman-posttraining/) · [JE-SPLIT-02 measurements](reproduction/results/je-split-02/)

The report compares Bellman post-training on CIFAR-10 and ImageNet-256. It tests why one-step and two-step FID move in opposite directions on L/2 and XL/2. See the [research notes](reproduction/je_followup/README.md) and [original protocol](reproduction/je_followup/PLAN.md) for the hypotheses.

This repository tracks MeanFlow and Bellman post-training on CIFAR-10 and
ImageNet-256. The current CIFAR-10 sampler uses a fixed-budget geometric
time-grid search. ImageNet B/2 results include the original ZhuYu checkpoint
and the best checkpoint evaluated for each velocity and endpoint arm.

## November Bellman experiments

[Experiment handoff and runnable reproduction package](reproduction/EXPERIMENT_HANDOFF.md)
cover the Gsunshine CIFAR-10 ablation, the ImageNet-256 L/2 and XL/2
uniform comparisons, and the follow-up CoTJ study.

## December FID results

- [CIFAR-10 post-training results and rollout validation](reproduction/results/cifar10-posttraining/README.md)
- [ImageNet-256 SiT-B/2 results and training snapshot](reproduction/results/imagenet-b2-posttraining/README.md)
- [Geometric rollout sampler and calibration replay](reproduction/geometric_rollout.py)

## Historical Bellman 1.0–3.0 objectives

All methods preserve the original MeanFlow loss as `main_loss`. Let `z_t2r` be
the student's direct update from time `t` to `r`, `z_r` the known interpolant
state, and `dist_t2r = abs(z_t2r - z_r)` entry-wise.

```text
MeanFlow
  main_loss <- original MeanFlow JVP identity loss
  total_loss <- main_weight * main_loss

Bellman 1.0 — old complete-rollout comparison
  sample m in (r, t)
  use live EMA teacher for t -> m -> r
  bellman_target <- abs(z_t2m2r - z_r)
  relax_loss <- mean(1[dist_t2r > target] * (dist_t2r - target))

Bellman 2.0 — genuine ShortDF three-model decomposition
  sample m in (r, t)
  delayed graph teacher estimates edge_m2t
  live EMA estimates truth-anchored dist_m2r
  bellman_target <- relu(dist_m2r + edge_m2t) + margin
  relax_loss <- entry-wise dominance violation against bellman_target

Bellman 3.0 — robust multi-path ShortDF relaxation
  sample two stratified midpoints m_1, m_2
  form two Bellman-2 targets T_1, T_2
  robust_target <- min(T_1,T_2) + 0.25 * (max(T_1,T_2)-min(T_1,T_2))
  refresh delayed graph teacher from live EMA every 1,000 steps
  relax_loss <- entry-wise dominance violation against robust_target + margin

For every method:
  total_loss <- main_weight * main_raw + relax_weight * relax_raw
```

The absolute errors are compared tensor entry by tensor entry. Reduction occurs
only after the dominance mask; the Bellman comparison is not an MSE between
already reduced reconstruction errors.

## September reference experiment

Date: 2026-09-01. Architecture: unconditional CNN SongUNet. Dataset: CIFAR-10
training split, 50,000 RGB images, decoded as `3 x 32 x 32` tensors and randomly
horizontally flipped. Every arm resumed the same open-source 400,000-step
MeanFlow checkpoint and post-trained for 12,000 steps with seeds 11, 12, and 13.
Evaluation used one-step generation, sample seed 0, and 50,176 actual samples
per run (50,000 requested).

Losses are means of the last 20 logged updates, averaged across the three
training seeds. Time is training wall time per seed.

| Method | Main weight | Relax weight | Total loss | Main loss | Relax loss | Hours/seed | FID down | IS up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MeanFlow | 1 | 0 | 5.497599 | 5.497599 | 0 | 1.365 | 5.7847 | 8.8475 |
| Bellman 1.0 | 1 | 0.125 | 5.498002 | 5.497459 | 0.000542 | 1.845 | 5.7972 | 8.8435 |
| Bellman 2.0 | 1 | 5 | 5.527933 | 5.505476 | 0.022457 | 2.345 | 5.7258 | 8.8530 |
| **Bellman 3.0** | **1** | **7.5** | **5.546128** | **5.512389** | **0.033739** | **3.005** | **5.6728** | **8.8584** |

Bellman 1.0 lost to MeanFlow in FID on all three seeds (`+0.0126` mean paired
delta). Bellman 2.0 won all three (`-0.0588`). Bellman 3.0 won all three against
MeanFlow (`-0.1119`) and Bellman 2.0 (`-0.0531`). The nearly identical total
losses do not explain image quality; target construction does. Bellman 1.0's
complete recursive EMA rollout was nearly tied with the direct error and gave
weak, moving supervision. Bellman 2.0's truth-anchored continuation and separate
delayed edge fixed that structural defect. Bellman 3.0 further reduced split
variance and stale-teacher bias.

These results are step-matched, not compute-matched. Bellman 3.0 took about
2.20 times MeanFlow's training wall time per step, so the quality gain should
not be presented as free compute efficiency.

![Matched seed-11 samples](samples/2026-09-01_seed11/comparison_4column.png)

## Historical implementation

- `meanflow/loss.py`: MeanFlow and all three Bellman objectives.
- `meanflow/train.py`: shared SongUNet training loop, teacher lifecycle, loss,
  weight, elapsed-time, and ETA logging.
- `meanflow/evaluate.py`: one-step sampling and FID/IS evaluation.
- `meanflow/tests/test_bellman_versions.py`: entry-wise, gradient-isolation, and
  reproducible-midpoint tests.
- `scripts/run_final_4arm_3seed.sh`: exact four-GPU study driver.
- `results/2026-09-01_bellman_3/paired_summary.json`: complete per-seed evidence.
- `results/2026-09-01_bellman_3/RESULTS.md`: compact interpretation and caveats.
- [Matched seed-11 comparison panel](samples/2026-09-01_seed11/comparison_4column.png)

## Test and run

```bash
cd meanflow
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The final launcher records the original server paths for auditability. Set
`ROOT`, `PYTHON`, `TORCHRUN`, `DATA`, and `START` in the environment to use it
elsewhere; it refuses to overwrite an existing run or evaluation directory.

## Provenance

The base objective derives from `zhuyu-cs/MeanFlow`; Bellman 2.0 follows
UnicomAI ShortDF's three-model relaxation. See `THIRD_PARTY_NOTICES.md` and the
license header in `meanflow/unet.py`.
