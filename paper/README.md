# β-Flow for MeanFlow Post-Training with Two-Step Targets

Internal ICML 2027 draft v24. This source bundle includes author identifiers, provenance records and model-specific scripts. Keep it separate from anonymous submission materials. No manuscript has been submitted.

## Build and verify

Run the commands in the extracted source directory. TeX Live, latexmk, BibTeX and the included ICML style are sufficient for the PDF. The analysis checks use Python 3, NumPy and Pillow. Plot regeneration also uses Matplotlib and LaTeX fonts, including Helvetica.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
python3 analysis/pairs.py --check
python3 analysis/cifar_ablation.py --check
python3 analysis/check.py
python3 analysis/check_opening.py
python3 analysis/check_headlines.py
python3 analysis/sampler_ablation.py --check
```

The output has 8 main pages and 28 pages total. The PDF includes its own images. The checks above use archived measurements. The optional synthetic experiment below trains small models on CPU. No image metrics are reconstructed from generated features.

## Known-flow diagnostic in Section 4 and Appendix K

The raw measurements in analysis/condition are distinct from the image evaluations. Verify all archived aggregate counts, model-wise changes, coverage, intervals, held-out risks, and the LaTeX rows for Tables 19 and 20 with the following commands. NumPy and SciPy suffice.

    python3 analysis/condition/summarize.py
    python3 analysis/condition/report.py

To regenerate Figure 3 from the data, run python3 analysis/condition/plot.py. The horizontal value is the break-even fraction estimated on the first set of 8,192 queries. Vertical offsets only separate points. The numbers used in Table 19 come from a different set of queries. The oracle fraction needs access to exact endpoints. It was never used in post-training image models.

For a full CPU replay, work in a copy of analysis/condition. Use Python 3.11, PyTorch 2.4.0, scipy and numpy. The following scripts recreate the CSV files. Numerical tolerances may vary across hardware. See protocol.md for the initial frozen-output test and followup.md and calibration.md for the two extensions. The latter were designed after inspecting the first set of models. All three scripts repeat the first 64 MF initializations as needed. Replayed initializations count only once. The calibration test adds 32 training seeds for a second mixture. The two post-training arms resume the original 64 checkpoints with matched Adam states and streams.

    python3 test_condition.py
    python3 summarize.py --write
    python3 followup.py
    python3 calibrate.py
    python3 report.py --write
    python3 plot.py

To regenerate exact numeric values, rerun the two checks above and compare the new CSV files with the originals. If measurements change, reconcile any inline numbers with those CSV files before compiling. The configuration and measured risk in the first experiment apply to an independently adjustable output. The follow-up evaluates shared network parameters without EMA.

## Figure 1

The four rows show MeanFlow, iMF, α-Flow and β-Flow in that order. The last row still shows the interim 6k FIDs. One and two calls occupy opposite sides of the same row. The first four of eight fixed draws appear in the paper. The image files and manifests for the three available methods are in figures/opening. The gray scores with a dagger are external reference values. The plots and primary tables use full-precision data before display truncation.

To reproduce the interim row, use the Snap MeanFlow XL/2 continuation snap-xl-mf-bellman-20261223/snap_xt_p0, XT, P=0, β=0.1, 6,000 updates. Verify the original EMA and its provenance before rendering. The selected midpoint is 0.297585. When the final run is selected, update the scores, midpoint, checkpoint metadata, captions, sample exports and matching checks together. See analysis/export_opening.py for required model dependencies, --ema and --ema-sha256. Use the verified state dictionary. Generate all 16 images and beta.json, then run analysis/check_opening.py before compiling. The eight gray cells reserve space for the missing β-Flow samples. Verified images replace the cells automatically. Ensure the pending note disappears. Inspect the matching labels, Gaussian hashes and images. The gallery.tex file is an internal proof sheet.

Supplementary sample panels are kept as a template in sections/samples.tex with a prespecified manifest in figures/samples. They are disabled in the PDF. Define IncludePairedGallery only after verifying all 120 outputs and the associated checkpoints.

## Figures and tables

Figure 2 gives the training construction. Figure 3 on page 5 plots the direction diagnostic. Page 6 places Figure 4 (the six B/2 trajectories) above Figure 5 (matched differences). The absolute curves show selected points from the release through 72k. The control at P=0 ends at 24k. Matched bars use every available pair at 6k intervals. In both panels a negative difference favors the regularized run. The vertical scales differ.

Tables 1 and 2 on page 7 compare reevaluated releases with their continuations at 1, 2, 4 and 6 calls. Boldface marks lower FID within a row at the same NFE. Dashes mark missing or inapplicable entries. Tables 7 and 8 separate published results from local evaluations in parentheses. The reference for the Snap model is the reproduction by Zhang et al. The Gsunshine and original MeanFlow CIFAR-10 models are separate entries. Table 9 gives the training recipe.

Table 7 filters the seven post-training rows only. It uses the same EMA as Table 1 at both budgets. Compare each full-precision FID against the reevaluated release before truncating. A circle means the measured FID did not improve. Dashes indicate unavailable or inapplicable values. Table 1 and data/paired.csv preserve every paired value. The two evaluation points of the short ZhuYu XL/2 MF run are in data/imagenet.csv. The stop at update 15,967 is recorded under xl-xt-15967 in the archived experiment summary at commit 3ffb863a4230537570f407c2c05a808c736f26fe.

Table 3 on page 8 reports win counts and signed mean changes for CIFAR-10 in units of 0.001 FID. Tables 10–13 give the paired scores, final scores, minima and counts over time. Tables 14 and 15 cover batch size and held-out evaluation. Absolute FIDs in the short ablations use six decimals. Table 6 uses four decimal places. Other absolute scores use two. Absolute scores are truncated toward zero.

The four- and six-call ImageNet scores are in data/imagenet_nfe46.csv. Sources are the archived reproduction/results files at 3ffb863a4230537570f407c2c05a808c736f26fe and the local data/b2_72k.csv. The three SiT releases and five eligible continuations supply 16 distinct measurements. The B/2 release and post-training grids differ. Repeated release values belong to a single evaluation at each budget.

## Selection and matched controls

Table 1 uses one EMA per reported configuration, selected by the lowest original two-call FID. The retrospective Snap check at 48k is separate. Figure 1 uses the 6k Snap example. Table 1 uses 36k for the same P=0 configuration. The B/2 MF row uses P=0 and 200,160 updates. Table 16 contains additional lengths and B/2 interval comparisons. Table 17 covers the training windows and Table 18 the native transfer runs. Figure 8 follows the long B/2 and L/2 continuations. Neither has a control for its full length.

Tables 3 and 10–13 use data/cifar.csv, restricted to 22 MF runs at batch size 64 through ten epochs. Table 3 compares six distinct pure MF controls with β=0.1 at epochs eight and ten. At P=25% each learning rate shares a single control counted once with VT. The two-call comparisons require identical midpoints and initial noise scales. Only epochs 8–10 share the final two-call grid across all 22 runs. These are retrospective comparisons with one training seed. The anonymous metrics bundle includes a separate verifier for all 220 observations.

## Regenerating figures and tables

From the root of this bundle, run the following commands and repeat the build and verification steps above. The released PDF and the generated tables and figures are included.

```sh
python3 analysis/display_tables.py
python3 analysis/figures.py
python3 analysis/b2_curves.py
python3 analysis/l2_trajectory.py
python3 analysis/review_figures.py
python3 analysis/sampler_ablation.py
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -output-directory=figures analysis/trajectory.tex
```

The trajectory source draws Figure 2. The B/2 script draws Figure 4. The review script produces Figures 5, 8 and 9. The remaining numerical figures use the analytical example, feature moments and L/2 trajectory. The table script also refreshes the detailed CIFAR-10 comparisons and the archived long-format display.

## Sampler ablation

The manuscript links Section 5.5 to the screening figure and the fixed-weight comparisons in Appendix E. Pages 17–18 contain Figure 7 and Tables 4–6. The numerical checks and plot generator are in analysis/sampler_ablation.py. It reads the packaged data and can run without a model. Use --check to compare the new tables with the data without writing files.

The original archive is optional. For an independent extraction, pass the reproduction/results directory to analysis/extract_midpoint.py and analysis/extract_schedules.py. Both scripts write to data/. The latter reads B2-sampler-benchmark/verified-2-4-20261218.json and plans/frozen.json, cross-checks the 21 original two-call observations against data/b2_nfe2_screen.csv and includes six additional paired observations from the two local probes. No four-call scores were imputed for those probes. Table 5 uses data/imagenet.csv and data/imagenet_late.csv. Table 6 reads the two held-out seeds in data/sampling.json.

## Two-call midpoint screen

Run `python3 analysis/extract_midpoint.py PATH/TO/reproduction/results` on the archive at commit `3ffb863a4230537570f407c2c05a808c736f26fe`. This recreates `midpoint_screen.csv` in data/. The files read are `xt-ten/current.json` for B/2 and XL/2 and `progress/verified-windows.json` for L/2. The latter includes 24k. Its screen records agree exactly with the earlier snapshot at 6k, 12k and 18k. The relevant arms are `b_imf_xt_w1_p50`, `l_imf_xt_w1_p50` and `xl_imf_xt_w1_p50`. All use the shared-boundary surrogate on ZhuYu SiT, XT, P=0.50, learning rate 3e-6 and coefficient 0.1.

For each arm, read the NFE 2 screen records at 6k, 12k, 18k and 24k updates, then intersect candidate sets over all 12 model-checkpoint combinations. Six interior times remain (0.12, 0.20, 0.25, 0.35, 0.50, 0.68), yielding 72 rows. Each uses generation seed 19 with 8,192 samples. Preserve these as screening measurements separate from the 50,000- or 50,176-image evaluations. Step counts refer to additional updates.

For each model, let D(k,h) = FID(k,h) − FID(6k,h). Panel (a) shows D(24k,h). Panel (b) shows D(k,0.12) − D(k,0.50). A positive contrast indicates greater improvement at h=0.50 relative to h=0.12, irrespective of absolute ranking. These are descriptive contrasts from a single screening seed. Initial weights, guidance and pretraining duration vary across models.

## Review copy

The red layer in draftmarks.tex identifies provisional results and pending material. Defining CleanDraft hides editorial notes and removes color from provisional statements. It does not complete missing experiments. Check sections/abstract-results.tex when new evaluations arrive. The two-step XL/2 improvement combines post-training and a changed midpoint. The 18k Snap DiT-XL/2 result uses the release midpoint of 0.50. Neither measures the isolated effect of the penalty.

Figure 9 uses every 6k evaluation through 72k. The two panels compare the full settings and two positive coefficients. Figure 5 holds the training distribution fixed, and Table 4 covers the fixed-checkpoint schedule sweep. Run analysis/check_headlines.py to verify the counts.
