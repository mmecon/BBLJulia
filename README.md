# BBLJulia

**Two-step estimation, simulation, and equilibrium tools for dynamic games in Julia.**

BBLJulia implements the estimator of Bajari, Benkard, and Levin (2007), with
panel adapters, stage diagnostics, payoff inference, and discrete- and
continuous-time equilibrium utilities. It is research software for researchers
working with dynamic investment, entry, exit, and imperfect competition.

Version **0.1.0** supports **Julia 1.12**. The current source passes **3,224
assertions in 51 test sets** on Julia 1.12.6; these are software checks, not a
certification of an empirical model or complete replication of a published table.

## What it provides

- BBL two-step estimation with local-linear policy estimates, transition and
  entry stages, simulated policy deviations, and payoff-inequality criteria.
- Long-panel input with persistent firm identifiers, reusable model slots,
  explicit missing-observation masks, and valid period-transition checks.
- Demand/cost estimation with external instruments and stage-level diagnostics.
- Block resampling and candidate-wise payoff confidence regions that retain
  set-valued results when the inequalities do not point identify parameters.
- Discrete-time Pakes-McGuire-style equilibrium solution and a separate
  continuous-time equilibrium solver and event simulator.
- Optional plotting. Loading `BBLJulia` does not load a graphics backend.

The continuous-time tools solve and simulate a maintained model; this package
**does not contain a continuous-time estimator**.

## Install

After this repository is published, install directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/mmecon/BBLJulia")
using BBLJulia
```

To develop or run the repository's tests from a checkout:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

`Plots.jl` is optional. Load `Plots` separately only when using the plotting
extension. Dependencies are resolved by Julia's package manager; no compiler,
GAUSS interpreter, proprietary data, or reference archive is needed for the core
test suite.

## A small reproducible example

From a checkout, run:

```sh
julia --project=. examples/simulate.jl
```

The example creates a synthetic two-firm industry, validates its panel, and
prints its diagnostics. It uses an explicit random seed and needs no external
data. The essential API is:

```julia
using BBLJulia, Random

cfg = get_params(
    rlnfirms=2, kmax=5, entry_k=3, numtimes=20,
    subsamplen=10, bootstrap_block_length=5,
    nsim=2, nentrysim=2, nper=2, nbs=1, nsubsamples=1,
)
sim = BBLJulia.DGPSim.simulate_dgp(cfg;
    rng=MersenneTwister(20261129),
    dgp=BBLJulia.DGPSim.DGPParams(
        init_state=[3, 0], demand_sigma=0.1, supply_cost_scale=0.2,
    ),
)
validate_panel(sim.data)
println(panel_diagnostics(sim.data))
```

This is a small software example, not a parameter-recovery exercise. Tiny
samples may not support every estimation stage.

## Estimation and inference

For an application, construct `BBLData(rows; ...)` from a long table or adapt
its column names. Supply an economic configuration explicitly: market size,
income, discounting, state calibration, instruments, bandwidths, and policy
deviations are research choices rather than universal defaults.

The maintained panel has one row per observed firm-period. Relevant columns
include firm identity, time, discrete state, nonnegative investment, exit,
price, quantity, excluded demand instruments, and cost shifters. Use
`slot_mode=:dynamic, max_firms=N` when entrants reuse vacant model positions.
Use `expected_time_step` or a `transition_valid` mask for gaps and irregular
periods; absence is not coded as an economic exit.

`estimate_from_data(data, cfg; rng=...)` returns an `EstimateResult`. Always
check `result.ok`, `result.message`, and `result.diagnostics` before interpreting
parameters. Unsupported or failed stages produce explicit diagnostics rather
than usable empirical estimates. Inspect partial identification and policy
support as well as numerical convergence.

For multiple independent markets, `long_panels(rows; market=:market_id, ...)`
constructs separate paths. Do not concatenate their time boundaries. Pooled
multi-market moments and inference are not implemented.

Useful drivers shipped with the package:

| File | Purpose |
|---|---|
| `run_bbl.jl` | Synthetic end-to-end estimation, with recorded seeds and diagnostics |
| `run_bbl2.jl` | Empirical estimation for an in-memory table or `BBLData` |
| `run_bbl2_ci.jl` | Subsampling and Monte Carlo/empirical block-resampling workflows |
| `run_payoff_inference.jl` | Candidate-wise inference for payoff parameters `(xi, phi)` |
| `run_payoff_diagnostics.jl` | Payoff-criterion diagnostics |
| `run_pakes_mcguire.jl` | Discrete-time equilibrium solution |
| `run_ct_sim.jl` | Continuous-time solution and event simulation |
| `run_ct_mpe.jl` | Comparison of the maintained discrete-/continuous-time models |
| `run_model_demo.jl` | Compact `BBLModel` API demonstration |

Some drivers need in-memory data or a prespecified inequality design. Read
their function docstrings before running them. Drivers save generated output
under `results/` by default; inspect failures and retained diagnostics rather
than treating completion as evidence of recovery.

`run_bbl_equil.jl` and `inspect_gauss_files.jl` support optional original-archive
comparisons. Reference output files are **not bundled**. Set `BBL_EQUIL_DIR` or
pass a directory explicitly, verify calibration, and follow the source owner's
terms for any downloaded materials.

## Validation and limits

The release audit ran the full suite on both the supplied working tree and a
clean subset containing the package, tests, fixtures, and independent
continuous-time test reference. Both passed **3,224/3,224 assertions across 51
test sets**. A separate scratch-environment package-install/load check passed
using cached dependencies. Evidence is in
[`validation/release_audit.json`](validation/release_audit.json),
[`validation/original_core_tests.log`](validation/original_core_tests.log), and
[`validation/clean_subset_tests.log`](validation/clean_subset_tests.log).

These release checks do not rerun the earlier large Monte Carlo or external
reference studies. The current source includes later changes and is not
identical to the October 2026 frozen baseline. In particular, the published BBL
Table III scrap-value distribution comparison remains unresolved; Ryan (2012)
empirical replication and reproduction of published continuous-time tables are
not complete.

Read [`docs/limitations.md`](docs/limitations.md) before empirical use. It covers
the maintained model, identification, inference, and the scope of numerical
checks.

## Citation and license

Mirlind Mustafa's original contributions are released under the
[MIT license](LICENSE). Third-party dependencies retain their own licenses.
Original GAUSS/C reference programs, application datasets, bundled runtimes,
and third-party validation archives are excluded from this release.

Please cite the software using [`CITATION.cff`](CITATION.cff) and cite the method:

Patrick Bajari, C. Lanier Benkard, and Jonathan Levin (2007),
“Estimating Dynamic Models of Imperfect Competition,” *Econometrica*,
75(5), 1331–1370. [doi:10.1111/j.1468-0262.2007.00801.x](https://doi.org/10.1111/j.1468-0262.2007.00801.x).

The Julia equilibrium and continuous-time utilities are extensions. Do not
attribute those extensions to the code distributed with the 2007 article or
imply endorsement by its authors.
