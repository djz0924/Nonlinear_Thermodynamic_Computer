# Physica A submission consistency audit

### Audit scope
- TeX: `/home/llm/Physica_A/Nonlinear_Thermodynamic_Computer-main/PhysicaA_P1CD_revised_git_aligned_eps.tex` (SHA256 `5d159710dc404658d86ef72fa8f209a62dd8fb52fe609139974a7a5284174988`)
- Repo: `/home/llm/Physica_A/Nonlinear_Thermodynamic_Computer-main`
- Data checks are conditional on local files. This is NOT a claim of successful original experiment reproduction.

### Fusion CSV parser
Parsed archival fusion_rule, including unquoted internal commas, without modifying source files.

### Archived full-test correct count
Main/ablation/fusion CSVs: [9695, 9695, 9695]; accuracy 96.9500%.

### Paired McNemar audit
Corrected errors 68, newly introduced errors 55, exact two-sided p=0.27919855.

### Public result source hashes
- `main_ablation_full.csv` SHA256 `e93949c38a21d1a181f352510d9d50209733f35b138bbe9393fac7e6e8deeec0`
- `moment_order_ablation_full.csv` SHA256 `f476e43f3f10b3332daa4a082ec177ff0cf7e4144efd27a9245e6b0a782a13e5`
- `fusion_comparison_full.csv` SHA256 `07928a997f4154765960bb29dc9c731e354fc3263a0302ab40388b38ca98cf33`
- `wrong_set_overlap_full.csv` SHA256 `6de38bb51c84448dc0face3104a589daeae13c2e3493d829d34589570b71bd82`

### Source physics checks
- `-2.0 * J2 * xi`: found
- `-4.0 * J4 * xi * xi * xi`: found
- `p.noise_scale()`: found
- `clip_dev(xn`: found

### P1-E pilot prediction audit
- `J4_0.0_low_order` 466/500 (93.20%)
- `J4_0.0_gaussian_m4` 464/500 (92.80%)
- `J4_0.0_raw_m4` 463/500 (92.60%)
- `J4_0.0_unbiased_k3` 451/500 (90.20%)
- `J4_0.0_unbiased_k4` 458/500 (91.60%)
- `J4_1.0_low_order` 464/500 (92.80%)
- `J4_1.0_gaussian_m4` 465/500 (93.00%)
- `J4_1.0_raw_m4` 465/500 (93.00%)
- `J4_1.0_unbiased_k3` 458/500 (91.60%)
- `J4_1.0_unbiased_k4` 458/500 (91.60%)

### Submission blockers
- No mandatory numerical contradictions found among accessible files.

### Manual verification needed
- Check original time/temperature response figure: nominal kBT=0.1,t_f=1 point may have come from a distinct 96.99% run. It was NOT independently audited.
- Missing LaTeX figure files (copy from server / generate): fig1_physical_mechanism, fig1_c, fig5_time_temperature_response.eps
- Missing `cas-refs.bib` next to TeX (may exist in your original project)

### Before submission
- If a local 9699-run exists, identify its complete feature/readout/prediction artifacts, executable commit, weights and seeds; otherwise align all results to the reproducible 9695 package.
- Independently verify time-temperature EPS panel and all PGF plots.
- Check original full-test optimizer and data preprocess conventions; the 2000/500/500 ridge pilot must be reported separately.
- Regenerate figures from archived numeric data and deposit their source hashes.
- Do not claim that the five-seed intervals vary reservoir weights or input images.
