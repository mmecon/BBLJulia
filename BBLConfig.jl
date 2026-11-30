module BBLConfig

using ..BBLStateSpace: num_states, gen_binom_matrix, encode, decode, decode2
import ..BBLStateSpace: rescale

export get_params, validate_config,
       num_states, gen_binom_matrix, encode, decode, decode2, rescale,
       StateTransformCalibration, calibrate_state_transform,
       state_to_quality, quality_to_state, discretize_quality

struct StateTransformCalibration
    scale::Float64
    intercept::Float64
    r2::Float64
    nobs::Int
end

"""
    get_params(; kwargs...) -> NamedTuple

Return the paper/simulation defaults. Any primitive may be overridden by
keyword. State-space sizes are always recomputed from `rlnfirms` and `kmax`, so
the returned configuration cannot contain stale `wmax` values.

`state_scale` and `state_intercept` define the empirical state-to-quality map
`w = state_scale * k + state_intercept`. The defaults reproduce the original
Gauss calibration, but empirical applications should calibrate them explicitly.
"""
function get_params(; kwargs...)
    defaults = (
        # Simulation and inference settings
        numtimes = 300,
        ni = 500,
        nsim = 2000,
        nentrysim = 2000,
        nbs = 400,
        nsubsamples = 20,
        subsamplen = 150,
        nper = 80,
        bootstrap_block_length = 20,
        # Infinite cutoffs disable the legacy, selection-inducing rejection rule.
        maxbdiff = [Inf, Inf],

        # Alternative-policy perturbations
        sd1 = 0.3,
        sd2 = 0.75,

        # Static demand/profit primitives
        mc = 3.0,
        M = 5.0,
        wstar = 5.0,
        income = 6.0,
        alpha = 1.5,
        beta = 0.1,

        # Dynamic primitives
        kmax = 20,
        phi = 6.0,
        x_entryl = 7.0,
        x_entryh = 11.0,
        entry_k = 7,
        rlnfirms = 3,
        betad = 0.925,
        delta = 0.7,
        a = 1.25,

        # Configurable empirical state transform. These defaults match Gauss.
        state_scale = 1.5,
        state_intercept = -25.0,

        # Nonparametric bandwidths in discrete state-index (k) units, matching
        # the official GAUSS calibration. Estimation converts them through
        # `state_scale` when regressors are stored in quality units.
        entrybw = [1.4, 1.4],
        invbw = [1.4, 1.4, 1.4],
        exitbw = [1.4, 1.4, 1.4],
        entrycostbw = 2.0,
        quants = collect(range(4.0, step = 0.5, length = 20)),
    )

    overrides = (; kwargs...)
    forbidden = intersect(keys(overrides), (:wmax, :wmax2))
    isempty(forbidden) || throw(ArgumentError(
        "wmax/wmax2 are derived; override rlnfirms or kmax instead",
    ))
    unknown = setdiff(keys(overrides), keys(defaults))
    isempty(unknown) || throw(ArgumentError(
        "unknown BBL configuration field(s): $(collect(unknown))",
    ))

    cfg0 = merge(defaults, overrides)
    # Bandwidth vectors follow the state dimension. Preserve explicit user
    # choices, but resize the paper defaults when the number of firms changes.
    cfg0 = merge(cfg0, (
        subsamplen = haskey(overrides, :subsamplen) ? cfg0.subsamplen :
                      min(defaults.subsamplen, cfg0.numtimes - 1),
        bootstrap_block_length = haskey(overrides, :bootstrap_block_length) ?
                                 cfg0.bootstrap_block_length :
                                 min(defaults.bootstrap_block_length, cfg0.numtimes),
        entrybw = haskey(overrides, :entrybw) ? cfg0.entrybw :
                  fill(first(defaults.entrybw), cfg0.rlnfirms - 1),
        invbw = haskey(overrides, :invbw) ? cfg0.invbw :
                fill(first(defaults.invbw), cfg0.rlnfirms),
        exitbw = haskey(overrides, :exitbw) ? cfg0.exitbw :
                 fill(first(defaults.exitbw), cfg0.rlnfirms),
    ))
    cfg = merge(cfg0, (
        wmax = num_states(cfg0.rlnfirms, cfg0.kmax),
        wmax2 = num_states(cfg0.rlnfirms - 1, cfg0.kmax),
    ))
    validate_config(cfg)
    return cfg
end

"""Validate dimensions, probabilities, bandwidths, and transform parameters."""
function validate_config(cfg)
    cfg.rlnfirms >= 2 || throw(ArgumentError("rlnfirms must be at least 2"))
    cfg.kmax >= 1 || throw(ArgumentError("kmax must be positive"))
    1 <= cfg.entry_k <= cfg.kmax || throw(ArgumentError("entry_k must be in 1:kmax"))
    cfg.numtimes >= 2 || throw(ArgumentError("numtimes must be at least 2"))
    1 <= cfg.subsamplen < cfg.numtimes || throw(ArgumentError(
        "subsamplen must lie in 1:(numtimes-1)",
    ))
    cfg.ni > 0 && cfg.nsim > 0 && cfg.nentrysim > 0 && cfg.nper > 0 ||
        throw(ArgumentError("simulation counts must be positive"))
    cfg.nbs > 0 && cfg.nsubsamples > 0 ||
        throw(ArgumentError("inference replication counts must be positive"))
    1 <= cfg.bootstrap_block_length <= cfg.numtimes || throw(ArgumentError(
        "bootstrap_block_length must lie in 1:numtimes",
    ))
    0 < cfg.betad < 1 || throw(ArgumentError("betad must lie in (0,1)"))
    0 <= cfg.delta <= 1 || throw(ArgumentError("delta must lie in [0,1]"))
    isfinite(cfg.a) && cfg.a > 0 || throw(ArgumentError("a must be finite and positive"))
    isfinite(cfg.M) && cfg.M > 0 || throw(ArgumentError("market size M must be finite and positive"))
    isfinite(cfg.wstar) && cfg.wstar > 0 || throw(ArgumentError("wstar must be finite and positive"))
    isfinite(cfg.alpha) && cfg.alpha > 0 || throw(ArgumentError("alpha must be finite and positive"))
    isfinite(cfg.beta) || throw(ArgumentError("beta must be finite"))
    isfinite(cfg.mc) && isfinite(cfg.income) && 0 < cfg.mc < cfg.income || throw(ArgumentError(
        "marginal cost must lie strictly between zero and income",
    ))
    isfinite(cfg.phi) && cfg.phi >= 0 ||
        throw(ArgumentError("scrap value phi must be finite and nonnegative"))
    isfinite(cfg.x_entryl) && isfinite(cfg.x_entryh) && cfg.x_entryl < cfg.x_entryh ||
        throw(ArgumentError("entry-cost support is invalid"))
    cfg.x_entryl >= 0 || throw(ArgumentError("entry costs must be nonnegative"))
    isfinite(cfg.sd1) && isfinite(cfg.sd2) && cfg.sd1 >= 0 && cfg.sd2 >= 0 ||
        throw(ArgumentError("alternative-policy perturbation scales must be nonnegative"))
    isfinite(cfg.state_scale) && cfg.state_scale > 0 ||
        throw(ArgumentError("state_scale must be finite and positive"))
    isfinite(cfg.state_intercept) || throw(ArgumentError("state_intercept must be finite"))
    entry_bw = cfg.entrybw isa Real ? fill(Float64(cfg.entrybw), cfg.rlnfirms - 1) : cfg.entrybw
    inv_bw = cfg.invbw isa Real ? fill(Float64(cfg.invbw), cfg.rlnfirms) : cfg.invbw
    exit_bw = cfg.exitbw isa Real ? fill(Float64(cfg.exitbw), cfg.rlnfirms) : cfg.exitbw
    length(entry_bw) == cfg.rlnfirms - 1 || throw(ArgumentError(
        "entrybw must be scalar or have rlnfirms-1 elements",
    ))
    length(inv_bw) == cfg.rlnfirms || throw(ArgumentError(
        "invbw must be scalar or have rlnfirms elements",
    ))
    length(exit_bw) == cfg.rlnfirms || throw(ArgumentError(
        "exitbw must be scalar or have rlnfirms elements",
    ))
    all(x -> isfinite(x) && x > 0, entry_bw) ||
        throw(ArgumentError("entry bandwidths must be finite and positive"))
    isfinite(cfg.entrycostbw) && cfg.entrycostbw > 0 ||
        throw(ArgumentError("entrycostbw must be finite and positive"))
    all(x -> isfinite(x) && x > 0, inv_bw) &&
        all(x -> isfinite(x) && x > 0, exit_bw) ||
        throw(ArgumentError("policy bandwidths must be positive"))
    length(cfg.maxbdiff) >= 2 || throw(ArgumentError("maxbdiff needs xi and phi entries"))
    all(x -> !isnan(x) && x >= 0, cfg.maxbdiff[1:2]) ||
        throw(ArgumentError("maxbdiff cutoffs must be nonnegative or Inf"))
    !isempty(cfg.quants) && all(isfinite, cfg.quants) ||
        throw(ArgumentError("quants must be a nonempty finite grid"))
    issorted(cfg.quants) || throw(ArgumentError("quants must be sorted in ascending order"))
    cfg.wmax == num_states(cfg.rlnfirms, cfg.kmax) ||
        throw(ArgumentError("inconsistent wmax"))
    cfg.wmax2 == num_states(cfg.rlnfirms - 1, cfg.kmax) ||
        throw(ArgumentError("inconsistent wmax2"))
    return cfg
end

"""Map a scalar or array of discrete states into model quality units."""
state_to_quality(k::Real, cfg) = cfg.state_scale * k + cfg.state_intercept
state_to_quality(k::AbstractArray, cfg) = cfg.state_scale .* k .+ cfg.state_intercept

"""Invert the configured state-to-quality transformation without rounding."""
quality_to_state(w::Real, cfg) = (w - cfg.state_intercept) / cfg.state_scale
quality_to_state(w::AbstractArray, cfg) = (w .- cfg.state_intercept) ./ cfg.state_scale

"""
    calibrate_state_transform(states, quality; weights=nothing)

Fit the affine mapping `quality = scale * state + intercept` by weighted least
squares. This is the calibration needed before replacing the paper's default
state transform with an empirical quality or productivity measure. Nonfinite
observations and nonpositive weights are rejected rather than silently
dropped; the estimated scale must be positive because BBL ranks higher states
as better states.
"""
function calibrate_state_transform(states::AbstractVector{<:Real},
                                   quality::AbstractVector{<:Real};
                                   weights::Union{Nothing,AbstractVector{<:Real}} = nothing)
    length(states) == length(quality) || throw(DimensionMismatch(
        "states and quality must have the same length",
    ))
    n = length(states)
    n >= 2 || throw(ArgumentError("at least two calibration observations are required"))
    x = Float64.(states)
    y = Float64.(quality)
    all(isfinite, x) && all(isfinite, y) ||
        throw(ArgumentError("state-transform calibration data must be finite"))
    w = weights === nothing ? ones(n) : Float64.(weights)
    length(w) == n || throw(DimensionMismatch("weights must match states"))
    all(z -> isfinite(z) && z > 0, w) ||
        throw(ArgumentError("calibration weights must be finite and positive"))

    sw = sum(w)
    xbar = sum(w .* x) / sw
    ybar = sum(w .* y) / sw
    sxx = sum(w .* (x .- xbar) .^ 2)
    sxx > eps(Float64) * max(1.0, sum(w .* x .^ 2)) ||
        throw(ArgumentError("calibration states must contain at least two distinct values"))
    scale = sum(w .* (x .- xbar) .* (y .- ybar)) / sxx
    isfinite(scale) && scale > 0 || throw(ArgumentError(
        "estimated state scale is not positive; check state ordering and quality measure",
    ))
    intercept = ybar - scale * xbar
    residual = y .- (scale .* x .+ intercept)
    sst = sum(w .* (y .- ybar) .^ 2)
    r2 = sst > 0 ? 1.0 - sum(w .* residual .^ 2) / sst : NaN
    return StateTransformCalibration(scale, intercept, r2, n)
end

"""Map empirical quality into the nearest discrete state on `0:cfg.kmax`."""
function discretize_quality(w::Real, cfg; clamp_to_grid::Bool = true)
    raw = quality_to_state(w, cfg)
    isfinite(raw) || throw(ArgumentError("quality must map to a finite state"))
    k = round(Int, raw)
    if clamp_to_grid
        return clamp(k, 0, cfg.kmax)
    end
    0 <= k <= cfg.kmax || throw(ArgumentError(
        "quality maps to state $k outside 0:$(cfg.kmax)",
    ))
    return k
end

discretize_quality(w::AbstractArray, cfg; kwargs...) =
    map(x -> discretize_quality(x, cfg; kwargs...), w)

# Compatibility extension: existing code can continue calling `rescale(k)` for
# the Gauss defaults, while empirical code should call `rescale(k, cfg)`.
rescale(k, cfg) = state_to_quality(k, cfg)

end # module
