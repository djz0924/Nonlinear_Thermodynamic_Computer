# Paper-to-artifact index (paths relative to this release)

This is a candidate map from the verified experiment directories. Check exact
figure-building commands and numerical source files against the final figure scripts.

| Paper item | Main artifact family |
|---|---|
| Table 1, numerical variability | `physica_a_physics/results/physica_a_supplement/convergence*/` and analysis CSV |
| Table 2, quartic fourth cumulant | `physica_a_physics/results/physica_a_supplement/`, `p1d_replicated_time_summary.csv`, `p1d_temporal_contrasts.csv` |
| Table 3, moment-order ablation | `original_9699/paper_60k10k/verify_moment_ablation_Hg9hFX/` |
| Table 4, joint vs late fusion | `original_9699/paper_60k10k/verification_9699/late_fusion_equal/` |
| Table 5, K1/K2/K3/joint | `original_9699/paper_60k10k/verify_K1K3_6QBtQ3/`, `verify_K2_matched_W6WE5S/` |
| Table 6, paired Jaccard | `original_9699/paper_60k10k/verification_9699/` |
| Figure 3, cumulant | `physica_a_physics/fig_p1d_cumulant_main.*`, `build_p1d_figures*.py` |
| Figure 4, pilot | `physica_a_physics/fig_p1e_pilot_readout.*` and Physica A results |
| Figure 5, time / temperature | `original_9699/paper_60k10k/scans/`, `physica_a_physics/results/` |
| Figures 6–7 | TikZ within final manuscript (optional manuscript copy) and paired evaluation CSV |

Full original source and original results stay in their original relative
path layout; no 96.95% archives, PRE v2 stages, or Fashion-MNIST were added.
