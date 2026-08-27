# MeanFlow Bellman audit — ICLR 2027 working draft

This folder uses the official ICLR 2027 LaTeX package distributed from the
[ICLR 2027 author guidelines](https://iclr.cc/Conferences/2027/AuthorGuidelines).
The review manuscript is anonymous; keep `\iclrfinalcopy` commented until the
camera-ready stage. The initial-submission main-text limit is nine pages,
excluding references, statements, and appendices.

## Current conclusion

The complete local evidence supports **plain MeanFlow**, not the historical
Bellman teacher-distillation treatment:

- matched 100k CIFAR-10 FID: **19.692** (plain MF) vs **21.267** (Bellman MF);
- treatment overhead: approximately **12% per update**;
- nevertheless, the selected Bellman path improves its own late-training local
  endpoint metric by approximately **6%**.

The paper explains this mismatch. A paired conditional endpoint targets an
Euler map of the marginal instantaneous velocity, not generally the finite-time
marginal flow map; hard minimum selection adds winner's-curse bias.

The empirical result is preliminary: one seed and 10,240 evaluation samples.
The draft does not claim state of the art or universal failure.

## Files

- `main.tex`: ICLR 2027 entry point.
- `references.bib`: paper bibliography.
- `iclr2027_conference.sty` and `iclr2027_conference.bst`: official conference
  formatting files.
- `fancyhdr.sty` and `natbib.sty`: dependencies included in the official style
  archive.
- `sec/`: paper sections and supplementary evidence ledger.
- `fig/`: retained sample grids and generated FID curve.
- `EVIDENCE_AUDIT.md`: claim-by-claim evidence and literature decision.
- `main.pdf`: compiled anonymous ICLR review draft retained in Git.

## Open and build with TeX Workshop

Open the `paper` folder in VS Code, open `main.tex`, and run **LaTeX Workshop:
Build LaTeX project** (`Ctrl+Alt+B`). Configure TeX Workshop to use Tectonic,
MiKTeX, or TeX Live.

You can also build from PowerShell:

```powershell
tectonic main.tex --keep-logs --keep-intermediates
```

If no TeX engine is installed, install Tectonic, MiKTeX, or TeX Live and update
the TeX Workshop recipe.

## Claim boundary before submission

At minimum, add five-seed 160k matched runs, FID-50k, precision/recall, a
candidate-count ablation, an independent marginal-teacher control, and a
same-code comparison against iMF and FlowConsist. Do not turn the current
single-seed observation into a broad claim until those experiments are done.
