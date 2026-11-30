# Model assumptions, validation, and limitations

BBLJulia v0.1.0 is research software. Software tests check implementation
properties under selected inputs; they do not establish that a particular
state, instrument, demand system, policy-deviation family, or resampling design
is credible for an industry.

## Maintained model

The implementation maintains:

- One independent market/industry path per `BBLData` object. Pooled
  multi-market moments and market-level inference are not implemented.
- A fixed maximum number of anonymous model slots and symmetric primitives.
  Persistent firm identities are used to link observations, but the dynamic
  state is sorted by rank. Rank-specific cost options are not persistent-firm
  fixed effects.
- Discrete, economically ordered firm states in `0:kmax`; continuing firms
  move by at most one state per period.
- Nonnegative investment, a common depreciation shock within a period, and
  the encoded investment-success law.
- At most one potential entrant per period. Entry follows incumbent exit;
  the entrant first appears in the next observed period.
- The demand/static-profit system encoded by the package, including the
  configured market size, income, and state-to-quality transformation.
- A finite, researcher-selected family of alternative policies for the BBL
  inequalities.

Changing a data adapter alone does not extend these assumptions. Applications
with asymmetric types, simultaneous entry cohorts, continuous states, richer
transition shocks, linked markets, disinvestment, or another demand system
require consistent changes to the model, simulation, moments, and inference.

## Panel timing and state construction

Absent observations are missing, not exits or zero-state firms. Use dynamic
slots when historical firm identities exceed the maximum number of simultaneous
players. For each valid link, coded exits must disappear, continuing firms
must persist, admissible state moves must be respected, and entry requires a
vacancy. Gaps must be represented through an explicit time step or invalid-link
mask, not repaired with fabricated transitions.

The default transformation `quality = 1.5*k - 25` is a simulation calibration,
not a recommended empirical default. Justify the state, bin thresholds, bounds,
transformation, bandwidths, and support near evaluated policies. Local-linear
policy and entry estimates can extrapolate poorly at sparsely visited states.

## Demand, costs, and instruments

Empirical estimation requires observation-level excluded demand instruments by
default. Generated functions of the state are a simulation convenience and do
not supply an exclusion restriction. Cost shifters need an economic cost
interpretation. First-stage statistics, overidentification diagnostics, robust
covariances, and cluster counts are diagnostics rather than proofs of validity.
Investigate weak instruments, few clusters, implausible costs, and quantities
incompatible with market size.

## Identification and numerical estimates

Finite selected inequalities can admit a set of payoff parameters even when
an optimizer returns one point. A unique numerical minimum or a non-triggered
weak-identification flag does not establish population point identification.
First-stage errors and simulation noise can create curvature and conflicting
inequalities.

Inspect convergence, nonfinite values, boundary estimates, support, alternative
policy families, simulation counts, parameter bounds, and sensitivity to seeds.
Do not replace failed estimates with calibrated truth. `EstimateResult.ok`,
`message`, and `diagnostics` must be checked before interpreting results.

The `gauss_exact=true` option reproduces selected historical numerical
conventions, not bit-for-bit execution of the original GAUSS program. It
requires `replication_mode=:gauss`. Differences in sample construction, entry
regressors, transition filters, random streams, and optimizer paths remain.

## Entry distributions

Entry-cost distributions are informative only where entry opportunities and
simulated entry values have support. Check boundary mass, bandwidths,
monotonicity, and whether the requested grid lies within simulated values.
Bounding or monotonically rearranging a curve does not resolve poor support.
Effective state counts are kernel-weight diagnostics, not independent sample
sizes. Longer panels and more simulation paths address different uncertainties.

## Inference

`empirical_bootstrap` resamples blocks of one path and refits first stages;
`monte_carlo_ci` simulates new industries and is a distinct experiment. Neither
implements pooled multi-market cluster resampling. Choose block length from
the sampling design, vary it, and report attempted, successful, and rejected
draws with reasons. A small or selected set of successful draws does not justify
percentile intervals. Marginal percentile intervals are not joint regions.

`payoff_confidence_region` supplies a separate candidate-wise subsampling
procedure for `(xi, phi)`, retaining set-valued information. Earlier benchmark
studies reported 100/100 and 97/100 coverage at two block lengths; these were
conditional experiments, not a universal coverage guarantee. Broad projections,
parameter-box boundaries, smoothing bias, support, and empirical assumptions
remain relevant. These studies were not rerun as part of this release audit.

## Equilibrium tools

The discrete-time and continuous-time tools solve related maintained games.
The continuous-time rate calibration is a modeling choice, not an equivalence
theorem, and there is no continuous-time estimator in this package. The
continuous-time solver resolves some tied exit decisions by rank; tied firms
can consequently receive different decisions or values. Simulators use the
same convention. Reject solutions with `converged=false` except during an
explicit numerical diagnostic.

## What the evidence establishes

On 29 November 2026, the supplied source and a clean package-only subset each
passed **3,224 assertions in 51 test sets**, on Julia 1.12.6 with two threads.
The suite includes state/configuration checks, first-stage and panel tests,
simulation and payoff criteria, historical-numerics checks, continuous-time
reference comparisons, confidence-region behavior, and optional plotting
extension wiring. A separate scratch-environment package-load/configuration
check passed with cached dependencies.

The current source is not identical to the archived October 2026 baseline;
later numerical-convention additions are included. The release audit did not
rerun the full original-paper Monte Carlo experiments or external C++/R
comparison studies. Their historical reports are not a fresh certification of
all present source, every extension, or a new empirical specification.

The following remain explicitly unresolved or outside the claim:

- **Complete BBL Table III replication.** The earlier 500-panel study at
  `n=400` produced scrap-value sampling SD 0.35857 versus the published 0.43,
  outside its prespecified approximate comparison. Investment-cost results
  were closer; this does not convert the full comparison into a replication.
- **Ryan (2012) empirical replication.** The cement model, preprocessing,
  demand joins, ownership construction, and reference execution require
  application-specific work. No successful end-to-end replication is claimed.
- **Published continuous-time table replication.** Numerical equilibrium and
  simulation checks do not reproduce a published Doraszelski-Judd table.
- **New empirical identification and coverage.** Application-specific instruments,
  state support, deviations, economic restrictions, and dependence structure
  require their own evidence.

## Reference materials and licensing

The original methods article is Bajari, Benkard, and Levin (2007),
[doi:10.1111/j.1468-0262.2007.00801.x](https://doi.org/10.1111/j.1468-0262.2007.00801.x).
Original reference programs are available separately from
[Stanford](https://web.stanford.edu/~lanierb/research/BBLcode.zip).

This release excludes original GAUSS/C archives, external validation code and
data, empirical application datasets, and bundled runtimes. The MIT license
covers Mirlind Mustafa's original contributions; it does not change third-party
licenses or grant rights to external archives. Check their owners' terms when
obtaining or redistributing them. The article authors are credited for the
method, without implying authorship or endorsement of these Julia extensions.
