# Code-to-manuscript alignment for paper-v2

This file states the claims supported by the replacement code.  Use these terms
when revising the manuscript after the new locked experiments finish.

## Dynamics actually implemented

For reservoir `r`, the numerical dynamics are

\[
 dx_i = \mu\left[-2J_2x_i-4J_4x_i^3+b_i+\sum_jW_{ij}x_j+\sum_kK_{ik}I_k\right]dt
       +\sqrt{2\mu k_BT}\,dB_i .
\]

The paper-v2 configurations use `J2=+1`, `J4=+1`.  The local quartic
confinement is therefore single-well and strictly convex.  Do not describe the
main experiment as a double-well, metastable-basin, or barrier-crossing system.

`W` is generally directed and asymmetric.  The coupled network is not assumed
to have a global scalar potential.  The energy interpretation applies to the
local quadratic and quartic polynomial observables.

## Boundary policy

The locked legacy-compatible setup uses explicit hard clipping at `|x| <= 4`.
Every extraction reports clip events, total state updates, clip fraction,
maximum pre-boundary magnitude, and maximum final magnitude.  Interpret
`E[x^4]` as a bounded fourth-order high-amplitude observable unless the
clipping-sensitivity study shows a negligible boundary-hit rate.

## Moment channels

All channels are computed from the same reset-sampled trajectories:

- `raw1`: `E[x]`;
- `raw12`: `E[x]`, `E[x^2]`;
- `raw124`: `E[x]`, `E[x^2]`, `E[x^4]`;
- `central124`: mean, variance, fourth central moment;
- `shape`: mean, variance, excess kurtosis.

`E[x^2]` is a raw quadratic observable, not variance.  `E[x^4]` is a raw
fourth-order observable, not kurtosis.  Distribution-shape claims should be
based on the central/shape ablations.

## Reservoir provenance

- `K1`: independent random initialization followed by the energy-polynomial
  deterministic fixed-point surrogate;
- `K2`: independent mean-response surrogate followed by energy-polynomial
  refinement;
- `K3`: independent random initialization with `sW=0.2`; it is never loaded
  from K1 or K2.

The optimization surrogate uses `[x*, x*^2, x*^4]` at a deterministic local
fixed point.  It does not differentiate through the stochastic finite-time SDE.
After K optimization, the surrogate readout is discarded and all reported
features are re-extracted from stochastic trajectories.

## Statistical protocol

- 55,000 official training samples: development training;
- 5,000 official training samples: immutable stratified validation;
- 10,000 official test samples: one prelocked confirmatory suite;
- L2 is selected separately for every feature dimension on validation;
- test execution is blocked by a sentinel written before test data are read;
- the lock file is immutable and includes Git/config/weight/split/readout/fusion
  hashes.

MNIST was used during earlier development.  Fashion-MNIST is included as the
new confirmatory benchmark and should be run without adapting its setup from
Fashion-MNIST test outcomes.

## Fusion interpretation

Feature-level fusion uses a single linear readout over concatenated features.
It jointly optimizes reservoir-specific class weights before compression, but
it does not explicitly form products between reservoirs.  Do not claim that a
linear readout directly computes cross-reservoir covariance terms.

The fair fusion table compares development-train-only local readouts using:

- equal raw logits;
- validation-fitted temperature scaling and convex weights;
- validation-fitted 30-dimensional logit stacking;
- a development-train-only feature-level readout.

The full-60k primary feature-level model is reported separately as the main
locked model.

## Required evidence before strong wording

Use “response spectroscopy” only when the predeclared `tf` and `kBT` scans are
reported.  Otherwise use “moment-resolved finite-time response”.

Use “feature dependence and error-set complementarity” unless CKA, normalized
cross-covariance, canonical-correlation, and effective-rank analyses support a
stronger decorrelation claim.  Wrong-set Jaccard alone is not a collinearity
measure.

Report multi-seed mean and standard deviation, paired bootstrap confidence
intervals, and exact McNemar tests.  Describe a nonsignificant gain as the
“best observed accuracy”, not as a statistically established improvement.

## Readout objective

The implementation minimizes

\[
 \mathcal L = \mathrm{CE} + \frac{\lambda}{2}\|W_{\mathrm{out}}\|_F^2,
\]

because the gradient update uses `lambda * Wout`.  The manuscript equation
should contain the factor `1/2`.
