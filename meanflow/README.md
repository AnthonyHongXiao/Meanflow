# ECMeanFlow

The current CIFAR-10 training path supports a joint-from-scratch objective with:

1. exact minibatch OT-CFM pairing (`--coupling ot`),
2. the MeanFlow differential identity, and
3. reference-drift-gated interval splitting (`--drift-split`).

It also includes an image-cost ablation for OT-coupled MeanFlow:

- `--coupling-cost euclidean`: squared pixel-space minibatch OT;
- `--coupling-cost angular`: angular image geometry;
- `--coupling-cost teacher_fisher`: Fisher--Rao matching between real images
  and the EMA teacher's one-step predictions;
- `--coupling-cost split_fisher`: confidence-adaptive mixing of angular and
  teacher Fisher costs, where direct-vs-split EMA disagreement supplies the
  confidence.

The Fisher costs use a lightweight low-frequency probability representation:
images are average-pooled, standardized per sample, and mapped to the simplex
with a softmax. Pairwise coupling uses the exact categorical Fisher--Rao
distance under the square-root embedding. The optional differentiable
split-consistency term uses its stable Hellinger/chordal surrogate.

The matched GPU-2/GPU-6 screening script is
`scripts/remote_gpu2_gpu6_image_cost_ablation.sh`; it deliberately disables the
older drift and multilevel losses so the coupling cost is the only changing
algorithmic factor.

For a sampled OT pair `(x, eps)` and interval `r < k < t`, the online student
predicts `t -> r`; a frozen EMA teacher composes `t -> k -> r`.  The known
on-path reference `z_r` supplies reconstruction errors.  The corrected dual
gate (`--drift-path-gate`) first requires the EMA teacher's split path to beat
the *same EMA teacher's* direct path, which isolates the effect of interval
splitting from the teacher/student parameter gap.  It then requires the chosen
split endpoint to beat the online student's direct endpoint.  Only samples
passing both tests contribute the Markdown-style hinge and the algebraically
equivalent SplitMeanFlow velocity-alignment loss.

This distinction matters: comparing an online direct path only against an EMA
split path does not establish that splitting helped; it may merely show that
the delayed teacher is better than the student.  Terminal diagnostics therefore
report `Eonline`, `Etdirect`, `Esplit`, student advantage (`sadv`), path
advantage (`padv`), and the separate student/path pass rates.

ECMeanFlow is a research fork of the PyTorch MeanFlow implementation by
[zhuyu-cs](https://github.com/zhuyu-cs/MeanFlow). It implements **error-controlled
multilevel refinement** for one-step and few-step generative modeling.

The important change is not simply replacing a two-step teacher with a four-step
teacher. For the same initial state and interval, a frozen delayed-EMA model
constructs three endpoints:

```text
Y1 = F_graph(t -> r)
Y2 = F_graph(t -> midpoint -> r)
Y4 = F_graph(t -> q3 -> q2 -> q1 -> r)
```

It then measures normalized defects

```text
d1 = RMS(Y1 - Y2) / (t - r)
d2 = RMS(Y2 - Y4) / (t - r)
```

Only when refinement appears to converge (`d2 < d1 / ratio_threshold`) does
`Y4` strongly supervise the online one-interval endpoint. With a smooth gate,

```text
g = sigmoid((log(d1 + eps) - log(d2 + eps) - log(ratio_threshold)) / temperature)
Y_student = z_t - (t - r) u_theta(z_t, r, t)
L_ref = weighted_mean[g * rho((Y_student - stopgrad(Y4)) / (t - r))]
L = L_MeanFlow_or_iMF + lambda(step) * L_ref
```

`Y2` is therefore the convergence witness. Without it, a 4-vs-1 disagreement
does not establish that the four-step result is the better target.

## Files

- `loss.py`: original MeanFlow and optional iMF-style base objectives, plus the
  refinement branch.
- `multilevel.py`: 1/2/4 frozen-teacher rollouts, defect gate, optional clipped
  Richardson target, and diagnostics.
- `train.py`: CIFAR-10 training with EMA, delayed graph teacher, resume, and
  checkpoint support.
- `train_imagenet.py`: ImageNet latent training with SiT and implicit CFG.
- `unet.py`, `sit.py`, `dataset.py`, `meanflow_sampler.py`: upstream model,
  dataset, and sampling code.
- `tests/test_multilevel.py`: CPU unit tests for rollout direction, convergence
  gating, interval exclusion, gradients, and the loss ramp.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## CIFAR-10

The default command is compatible with the existing MeanFlow CIFAR workflow:

```bash
accelerate launch --num_processes=8 train.py \
  --exp-name cifar_ecmf \
  --output-dir work_dir \
  --data-dir data/cifar \
  --batch-size 1024 \
  --max-train-steps 800000 \
  --mixed-precision bf16 \
  --allow-tf32 \
  --base-objective meanflow \
  --multilevel
```

The complete recommended command is in `scripts/train_cifar_ecmf.sh`.

To run the required controls:

```bash
# Upstream-equivalent base objective
accelerate launch --num_processes=8 train.py ... --no-multilevel

# Ungated 1/2/4 target: tests whether the gate itself matters
accelerate launch --num_processes=8 train.py ... --multilevel --ref-gate none

# Full proposed method
accelerate launch --num_processes=8 train.py ... --multilevel --ref-gate soft

# Optional extrapolation ablation; not the default method
accelerate launch --num_processes=8 train.py ... --ref-target richardson
```

Evaluation retains the upstream interface:

```bash
torchrun --standalone --nproc_per_node=8 evaluate.py \
  --ckpt work_dir/cifar_ecmf/checkpoints/0800000.pt \
  --sample-dir samples \
  --num-fid-samples 50000 \
  --num-steps 1 \
  --compute-metrics
```

## ImageNet-1k

Prepare the latent LMDB with the upstream MeanFlow preprocessing scripts, then:

```bash
export IMAGENET_LMDB=/path/to/train_vae_latents_lmdb
bash scripts/train_imagenet_ecmf.sh
```

Start with SiT-B/4 for the method screen. Scale only after the gate diagnostics
behave sensibly and the one-step FID improves at matched training compute.

## Diagnostics to monitor

Every log record includes:

- `d12` and `d24`: mean normalized 1-vs-2 and 2-vs-4 defects;
- `gate` and `pass`: mean gate strength and accepted fraction;
- `--ref-normalization mass`: preserves total confidence mass, so a small
  trusted subset produces a proportionally smaller auxiliary update;
- `p`: empirical refinement order `log2((d1+eps)/(d2+eps))`;
- `ref`: refinement loss on branch batches;
- `lambda`: ramped refinement coefficient.

The first go/no-go test is that accepted examples have lower four-step endpoint
error than rejected examples on a toy system where the exact flow is available.
For images, compare 1-, 2-, and 4-NFE FID, precision/recall, and GPU-hours against
both the base and ungated controls.

## Default compute policy

The teacher branch is evaluated on 15% of batches after a 20k-step warmup. A
branch uses seven frozen no-gradient model evaluations (1 + 2 + 4), so its
average added forward compute is approximately `0.15 * 7 = 1.05` model calls
per optimizer step. Tune `--ref-probability` if wall-clock matching is required.

## Provenance and status

This is experimental research code, not a claimed reproduction result. The
CIFAR base comes from upstream branch `cifar10` at commit `1221603`; ImageNet
components come from upstream main at commit `40a7666`. SplitMeanFlow's public
repository is unofficial, so it is used only as a reference implementation.

See `../references/README.md` for all fetched repositories and exact revisions.
The upstream project license is included in `LICENSE`. The CIFAR `SongUNet`
file carries its own CC BY-NC-SA 4.0 header; see `THIRD_PARTY_NOTICES.md` before
any use beyond non-commercial research.
