# ARVR-SPFlow

Research code, preserved experiments, and an ICLR 2027 working paper for studying
path-selection objectives in MeanFlow.

The project began with a Bellman/shortest-path interpretation of interval-
conditioned generation: compare a direct MeanFlow edge with several EMA-teacher
split paths and distill the best path into the student. The retained controlled
experiment shows an important failure mode: the selected path improves its own
paired reconstruction metric while the generated distribution becomes worse.

## Current evidence

One-step unconditional CIFAR-10, matched at 100k updates:

| Method | FID-10k ↓ | Inception Score ↑ | Seconds/update |
|---|---:|---:|---:|
| Plain MeanFlow | **19.692** | 7.315 ± 0.230 | **0.416** |
| Historical Bellman MeanFlow | 21.267 | **7.523 ± 0.242** | 0.464 |

Late in Bellman training, the selected split path has approximately 6% lower
normalized endpoint reconstruction error than the direct student. Nevertheless,
matched FID is 8% worse and training is approximately 12% slower per update.

This is a preliminary single-seed, 10,240-sample result. It supports plain
MeanFlow as the local default, not a universal claim that path refinement must
fail.

## Repository layout

- [`meanflow/`](meanflow/): MeanFlow, OT coupling, Bellman comparison, current
  target-preserving reweighting, and multilevel experimental code.
- [`meanflow/archive/bellman_vs_meanflow_20260816/`](meanflow/archive/bellman_vs_meanflow_20260816/):
  retained arguments and complete training/evaluation logs.
- [`paper/`](paper/): ICLR 2027 TeX source, bibliography, official style files,
  figures, compiled PDF, and
  evidence audit.
- [`notes/`](notes/): mathematical note on finite-interval error.
- [`scripts/launchers/`](scripts/launchers/): retained server launchers.
- [`docs/reference_repositories.md`](docs/reference_repositories.md): upstream
  repositories and exact revisions used during development. Upstream checkouts
  are not vendored here.

## Training code

```bash
cd meanflow
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For a plain MeanFlow control, use the normal training command with
`--no-drift-split --no-multilevel`. See [`meanflow/README.md`](meanflow/README.md)
for CIFAR-10, ImageNet, OT, and experimental refinement options.

## Paper

The paper is titled **“Local Path Improvement Is Not Global Progress: Auditing
Bellman Refinement in MeanFlow.”** It proves that:

1. exact direct and split flow maps are factorizations of the same ODE flow;
2. paired conditional endpoint regression targets a marginal-velocity Euler
   map, not generally the finite-time marginal flow map; and
3. hard minimum selection introduces winner's-curse bias.

Open [`paper/main.tex`](paper/main.tex) with TeX Workshop, or compile with:

```bash
cd paper
tectonic main.tex --keep-logs --keep-intermediates
```

The current PDF is [`paper/main.pdf`](paper/main.pdf). The source uses the
official ICLR 2027 submission style and remains anonymous because
`\iclrfinalcopy` is commented out.

## Status and claim boundary

Before submission, the result needs at least five matched seeds, FID-50k,
precision/recall, a candidate-count ablation, a marginal-teacher endpoint
control, and same-code comparisons against iMF and FlowConsist. The current
Bellman reweighting code was written after the retained historical experiment
and must not be credited with those results.

## License and provenance

The MeanFlow base is derived from `zhuyu-cs/MeanFlow`; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and source-file headers.
In particular, `meanflow/unet.py` retains NVIDIA-derived non-commercial terms.
