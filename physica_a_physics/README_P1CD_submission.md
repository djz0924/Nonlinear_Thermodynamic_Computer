# Physica A P1-C/D/E: physics revision and figure/audit package

This package is a **candidate** revision grounded in the uploaded 1,789-line LaTeX file and the results supplied in the conversation. It is **not yet submission-ready**. We have no direct access to the user's HPC result files in this sandbox, so final figure data must be regenerated and checked on the server.

## Files

- `PhysicaA_P1CD_revised_git_aligned.tex`: revised manuscript with finite-time moment hierarchy, exact Gaussian OU baseline, fourth-order k-statistic, validated P1-C/D summary, P1-E limitation. Full-test result claims are **provisionally** aligned to the public GitHub `paper_final_v10_3_full_test/results` CSV snapshots (9695/10000=96.95%). If a fully evidenced local 9699-run exists, reconcile instead of silently replacing it.
- `build_p1d_figures.py`: creates a two-panel P1-D physical figure (five-seed time response with confidence intervals, exploratory single-seed J4 dependence), a P1-E pilot bar chart, reproducible summary tables and hashes from **original server CSVs**.
- `audit_physica_a_submission.py`: read-only audit of local 9695 vs 9699 claims, McNemar, per-model prediction counts, CUDA drift expressions, missing LaTeX figures/Bib resources, and hashes.
- `fig_p1d_preview_from_console.png`: **preview only**, rebuilt from pasted console statistics rather than raw HPC CSVs. Use `build_p1d_figures.py` for final manuscript figure.

## Direct server commands (no shell-script file)

Upload these three `.tex/.py` files to the **project root**: `/home/llm/Physica_A/Nonlinear_Thermodynamic_Computer-main`.

```bash
cd /home/llm/Physica_A/Nonlinear_Thermodynamic_Computer-main || exit 1
python build_p1d_figures.py --root results/physica_a_supplement --out .
python audit_physica_a_submission.py --root . --tex PhysicaA_P1CD_revised_git_aligned.tex \
  --out results/physica_a_supplement/submission_audit.md
```

The plotting command checks raw moment rows, condition IDs, positive empirical variance, no-clipping flags, R4 identity, and requires all 30 replicated condition-and-seed CSV pairs. It **does not** launch the GPU or alter source simulation files.

Outputs in the project root include:

```text
fig_p1d_cumulant_main.pdf
fig_p1d_cumulant_main.png
fig_p1e_pilot_readout.pdf
fig_p1e_pilot_readout.png
p1d_replicated_time_summary.csv
p1d_temporal_contrasts.csv
p1d_figure_source_sha256.json
```

The updated `.tex` uses `\includegraphics{fig_p1d_cumulant_main.pdf}`. Compile inside the existing complete Elsevier LaTeX project (must contain `cas-dc.cls`, `cas-refs.bib`, and original figures). The new source does not embed unavailable images or bibliographic files.

## Critical editorial issues

1. **Main accuracy mismatch:** current public GitHub CSVs report 9695 correct (96.95%); earlier uploaded manuscript reported 9699 (96.99%). The candidate `.tex` provisionally follows the publicly archived CSV. Verify local final prediction file and complete training provenance before submission.
2. **McNemar change:** public pairwise overlap gives 68 corrected and 55 newly wrong predictions relative to K2; exact two-sided p=0.27919855, not the previous 68/51 p≈0.142. The supplied TeX is adjusted provisionally.
3. **Time/temperature scan:** the underlying original time–temperature dataset was not provided. Its `kBT=0.1` panel and the full-test table may reflect different runs. The candidate text uses "approximately 97%" pending data provenance, but the **existing EPS plot must be audited/reproduced**.
4. **Sampling intervals:** 95% Student-t intervals quantify only five independent simulation seeds, conditional on fixed weights and 100 inputs. P1-D time point `tf=0.6` was selected after exploratory scanning, not prespecified.
5. **Classification:** P1-E 2000/500/500 Ridge pilot is **not comparable** to the original 60000/10000 cross-entropy experiment. It shows no statistically verified gain attributable to cumulants. Original MNIST test set was previously used by earlier scans; don't present as a wholly fresh external test set.
6. **No moment closure:** equations explicitly include `m_{n+2}` and mixed cross-node moments. State that finite-time kinetics were analyzed using an exact hierarchy plus numerical simulations, rather than claiming an independently calibrated closed theoretical prediction.
7. **Remaining necessary verification:** audit source paths for all original figures and citations, check norm and stochastic seeds, decide one primary archived result version and release/code commit, and perform a full PDF layout compile. The audit script reports missing files rather than inventing them.
