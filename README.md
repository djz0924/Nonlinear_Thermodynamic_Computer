# Physica A — original code and numerical result archive

This directory preserves the original 96.99% MNIST experiment sources and
its complete `paper_60k10k` run tree, the physical K1/K2/K3 weights, and the
Physica A physics-analysis code and numerical results.

* `original_9699/`: original source layout, weights, MNIST and complete scans
* `physica_a_physics/`: physical controls (P1-C/P1-D etc.), plots, scripts, results
* `checksums/`: source-preserving SHA256 manifest, weights/blocks map, audit
* `manuscript/`: optional exact submitted text, unchanged
* `extras_unclassified/`: separately review any mapped file not covered by roots

This is a copy of saved artifacts, not an independent rerun. Old 96.95% and
PRE v2 Stage 8-16 results are intentionally not included. All statistical
claims are conditional on the original fixed reservoir/readout realizations.

Run `python3 verify_physica_release.py .` after copying the companion checker
into this directory. Check large-file size and Git LFS quotas before GitHub push.
Do not push before verification, private-data review, and LFS capacity check.
