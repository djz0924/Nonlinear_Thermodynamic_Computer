# Physica A P1-D/P1-E EPS plotting + CSV audit patch (v2)

This patch does not recalculate any CUDA simulations.

## Installation
Unzip into the project root. The fixed scripts have `_v2` suffixes: no original script or original LaTeX file is overwritten.

## Regenerate paper figures
```bash
python build_p1d_figures_eps_v2.py --root results/physica_a_supplement --out .
```
It writes vector `fig_p1d_cumulant_main.eps`, `fig_p1e_pilot_readout.eps` and matching PDF/PNG in the given output directory.

## Audit
```bash
python audit_physica_a_submission_v2.py --root . --tex PhysicaA_P1CD_revised_git_aligned_eps.tex --out results/physica_a_supplement/submission_audit_v2.md
```
The archival fusion CSV has a `fusion_rule` column containing unquoted commas. The v2 reader preserves the original file, rebuilding the middle field from a schema-fixed first-two/last-three split.

## Include in LaTeX
The new LaTeX file uses `\includegraphics[width=0.96\textwidth]{fig_p1d_cumulant_main}` without an extension. pdfLaTeX uses the available `.pdf` file, whereas the `latex -> dvips -> ps2pdf` workflow uses the `.eps` file.
If you specifically want the EPS extension, use `\includegraphics[width=0.96\textwidth]{fig_p1d_cumulant_main.eps}` in a latex/dvips compilation workflow. Do not insert `.eps` into a normal pdfLaTeX job unless `epstopdf` conversion is configured.

Pilot supplementary figure insertion:
```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{fig_p1e_pilot_readout}
  \caption{Exploratory 2000/500/500 matched-readout pilot with identical fixed reservoirs at $t_f=0.6$. These comparisons do not establish a significant high-order cumulant advantage.}
  \label{fig:p1e_pilot_readout}
\end{figure}
```

## Blockers
The archived full-test classification is 9695/10000, different from an earlier manuscript version that stated 9699/10000. Confirm which run has traceable artifacts before submission.
Source hash JSON from figure generator binds graphics to local CSV data.
