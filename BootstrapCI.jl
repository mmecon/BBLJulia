module BootstrapCI

using Dates
using Random
using Statistics
using TOML
using ..BBLTypes
using ..BBLConfig
using ..DGPSim
using ..Estimation
using ..SubsampleSE

export BootstrapResult, percentile_ci, summarize,
       monte_carlo_ci, empirical_bootstrap, bootstrap_ci, save_bootstrap

struct BootstrapResult
    samples::Matrix{Float64}
    entry_samples::Matrix{Float64}
    names::Vector{String}
    quants::Vector{Float64}
    nbs_requested::Int
    nbs_success::Int
    seeds::Vector{UInt64}             # every requested replication, including rejects
    successful_seeds::Vector{UInt64}
    method::Symbol
    n_attempted::Int
    rejection_reasons::Dict{String,Int}
    source_nperiods::Int
end

BootstrapResult(samples, entry_samples, names, quants,
                nbs_requested, nbs_success, seeds) =
    BootstrapResult(samples, entry_samples, names, quants,
                    nbs_requested, nbs_success, seeds,
                    seeds[1:min(nbs_success, length(seeds))],
                    :legacy_unspecified, nbs_requested,
                    Dict{String,Int}(), 0)

BootstrapResult(samples, entry_samples, names, quants,
                nbs_requested, nbs_success, seeds,
                method, n_attempted, rejection_reasons, source_nperiods) =
    BootstrapResult(
        samples, entry_samples, names, quants,
        nbs_requested, nbs_success, seeds,
        seeds[1:min(nbs_success, length(seeds))],
        method, n_attempted, rejection_reasons, source_nperiods,
    )

function percentile_ci(samples::AbstractMatrix{<:Real}, alpha::Real = 0.05)
    0 < alpha < 1 || throw(ArgumentError("alpha must lie in (0,1)"))
    p = size(samples, 2)
    lo, hi, med = fill(NaN, p), fill(NaN, p), fill(NaN, p)
    for j in 1:p
        col = filter(isfinite, Float64.(samples[:, j]))
        isempty(col) && continue
        lo[j] = quantile(col, alpha / 2)
        hi[j] = quantile(col, 1 - alpha / 2)
        med[j] = median(col)
    end
    return lo, hi, med
end

function summarize(res::BootstrapResult; alpha::Real = 0.05)
    lo, hi, med = percentile_ci(res.samples, alpha)
    p = length(res.names)
    means, sds, effective_n = fill(NaN, p), fill(NaN, p), zeros(Int, p)
    for j in 1:p
        col = filter(isfinite, res.samples[:, j])
        effective_n[j] = length(col)
        isempty(col) && continue
        means[j] = mean(col)
        length(col) >= 2 && (sds[j] = std(col))
    end
    return (
        names = res.names, mean = means, sd = sds,
        ci_lo = lo, ci_hi = hi, median = med,
        effective_n = effective_n, nbs_success = res.nbs_success,
        nbs_requested = res.nbs_requested,
        success_rate = res.nbs_requested == 0 ? 0.0 : res.nbs_success / res.nbs_requested,
        method = res.method, rejection_reasons = copy(res.rejection_reasons),
        alpha = alpha,
    )
end

_reject!(d, reason) = (d[reason] = get(d, reason, 0) + 1)

function _strict_store!(param_raw, entry_raw, ok, b, est, reasons, verbose)
    if !est.ok
        _reject!(reasons, "partial_or_failed")
        verbose && println("  [$b] reject: $(est.message)")
        return false
    end
    pvec = try
        Estimation.pack_params(est)
    catch err
        _reject!(reasons, "invalid_output")
        verbose && println("  [$b] reject: cannot pack output ($(sprint(showerror, err)))")
        return false
    end
    if length(pvec) != size(param_raw, 2) ||
       length(est.entry_values) != size(entry_raw, 2)
        _reject!(reasons, "dimension_mismatch")
        verbose && println("  [$b] reject: output dimension mismatch")
        return false
    end
    if !all(isfinite, pvec) || !all(isfinite, est.entry_values)
        _reject!(reasons, "nonfinite")
        verbose && println("  [$b] reject: nonfinite output")
        return false
    end
    param_raw[b, :] .= pvec
    entry_raw[b, :] .= est.entry_values
    ok[b] = true
    verbose && println("  [$b] ok")
    return true
end

function _finish(param_raw, entry_raw, ok, names, quants, nrequested, seeds,
                 method, attempted, reasons, source_nperiods)
    rows = findall(ok)
    return BootstrapResult(
        Matrix(param_raw[rows, :]), Matrix(entry_raw[rows, :]),
        copy(names), collect(Float64, quants), nrequested, length(rows), seeds,
        seeds[rows],
        method, attempted, reasons, source_nperiods,
    )
end

"""
    monte_carlo_ci(cfg; nbs, simulate_fn, rng, ...)

Repeatedly simulate a new industry and re-estimate it. This is a Monte Carlo
sampling experiment, not an empirical bootstrap. `bootstrap_ci(cfg; …)` now
throws rather than silently running this different inferential exercise.
"""
function monte_carlo_ci(cfg;
                        nbs::Int = cfg.nbs,
                        simulate_fn::Function = (c, r) -> DGPSim.simulate_dgp(c; rng = r),
                        rng::AbstractRNG = Random.default_rng(),
                        verbose::Bool = true,
                        checkpoint_path::Union{Nothing,AbstractString} = nothing,
                        est_kwargs...)
    nbs > 0 || throw(ArgumentError("nbs must be positive"))
    seeds = rand(rng, UInt64, nbs)
    p = length(Estimation.PACK_NAMES)
    q = length(cfg.quants)
    param_raw, entry_raw = fill(NaN, nbs, p), fill(NaN, nbs, q)
    ok = falses(nbs)
    reasons = Dict{String,Int}()
    verbose && println("Monte Carlo sampling experiment: n=$nbs")
    for b in 1:nbs
        rng_b = MersenneTwister(seeds[b])
        sim = try
            simulate_fn(cfg, rng_b)
        catch err
            _reject!(reasons, "simulation_exception")
            verbose && println("  [$b] simulation exception: $(sprint(showerror, err))")
            continue
        end
        est = try
            Estimation.estimate_from_sim(sim, cfg; rng = rng_b, est_kwargs...)
        catch err
            _reject!(reasons, "estimation_exception")
            verbose && println("  [$b] estimation exception: $(sprint(showerror, err))")
            continue
        end
        _strict_store!(param_raw, entry_raw, ok, b, est, reasons, verbose)
        checkpoint_path === nothing || Estimation.save_checkpoint(
            checkpoint_path,
            (; schema_version = 1, method = :monte_carlo, completed = b,
             seeds, param_raw, entry_raw, ok, reasons),
        )
    end
    return _finish(param_raw, entry_raw, ok, Estimation.PACK_NAMES, cfg.quants,
                   nbs, seeds, :monte_carlo, nbs, reasons, cfg.numtimes)
end

"""
    empirical_bootstrap(sample, cfg; nboot, block_length, ...)

Moving-block bootstrap of one fixed observed path. `sample` may be `BBLData` or
`SimulationData`; no new DGP is simulated. Artificial block boundaries are
marked invalid so transition and entry estimators never link unrelated periods.
"""
function empirical_bootstrap(sample, cfg;
                             nboot::Int = cfg.nbs,
                             block_length::Int = cfg.bootstrap_block_length,
                             circular::Bool = false,
                             rng::AbstractRNG = Random.default_rng(),
                             verbose::Bool = true,
                             estimate_fn::Union{Nothing,Function} = nothing,
                             checkpoint_path::Union{Nothing,AbstractString} = nothing,
                             est_kwargs...)
    data = if sample isa BBLData
        sample
    elseif sample isa DGPSim.SimulationData
        sample.data
    else
        throw(ArgumentError("sample must be BBLData or SimulationData"))
    end
    nboot > 0 || throw(ArgumentError("nboot must be positive"))
    1 <= block_length < data.numtimes || throw(ArgumentError(
        "block_length must lie in 1:(numtimes-1); a full-path block is a degenerate bootstrap",
    ))
    seeds = rand(rng, UInt64, nboot)
    p, q = length(Estimation.PACK_NAMES), length(cfg.quants)
    param_raw, entry_raw = fill(NaN, nboot, p), fill(NaN, nboot, q)
    ok = falses(nboot)
    reasons = Dict{String,Int}()
    verbose && println("Empirical moving-block bootstrap: n=$nboot, block=$block_length")
    for b in 1:nboot
        rng_b = MersenneTwister(seeds[b])
        idx = SubsampleSE.moving_block_indices(
            data.numtimes, block_length, rng_b; circular,
        )
        draw = SubsampleSE.resample_periods(sample, idx)
        est = try
            if estimate_fn === nothing
                draw isa BBLData ?
                    Estimation.estimate_from_data(draw, cfg; rng = rng_b, est_kwargs...) :
                    Estimation.estimate_from_sim(draw, cfg; rng = rng_b, est_kwargs...)
            else
                estimate_fn(draw, cfg; rng = rng_b, est_kwargs...)
            end
        catch err
            _reject!(reasons, "estimation_exception")
            verbose && println("  [$b] estimation exception: $(sprint(showerror, err))")
            continue
        end
        _strict_store!(param_raw, entry_raw, ok, b, est, reasons, verbose)
        checkpoint_path === nothing || Estimation.save_checkpoint(
            checkpoint_path,
            (; schema_version = 2, method = :empirical_moving_block, completed = b,
             block_length, seeds, param_raw, entry_raw, ok, reasons),
        )
    end
    return _finish(param_raw, entry_raw, ok, Estimation.PACK_NAMES, cfg.quants,
                   nboot, seeds, :empirical_moving_block, nboot, reasons, data.numtimes)
end

function bootstrap_ci(cfg; kwargs...)
    throw(ArgumentError(
        "an empirical bootstrap requires an observed BBLData or SimulationData sample; " *
        "call bootstrap_ci(sample, cfg; ...) or use monte_carlo_ci(cfg; ...) for a simulation experiment",
    ))
end
bootstrap_ci(sample, cfg; kwargs...) = empirical_bootstrap(sample, cfg; kwargs...)

function save_bootstrap(path::AbstractString, res::BootstrapResult; alpha = 0.05)
    summary = summarize(res; alpha)
    payload = Dict{String,Any}(
        "schema_version" => 2,
        "created_at" => string(now()),
        "method" => string(res.method),
        "requested" => res.nbs_requested,
        "successful" => res.nbs_success,
        "source_nperiods" => res.source_nperiods,
        "names" => res.names,
        "mean" => summary.mean,
        "sd" => summary.sd,
        "ci_lo" => summary.ci_lo,
        "ci_hi" => summary.ci_hi,
        "median" => summary.median,
        "effective_n" => summary.effective_n,
        "rejection_reasons" => res.rejection_reasons,
        "samples" => [collect(row) for row in eachrow(res.samples)],
        "entry_grid" => res.quants,
        "entry_samples" => [collect(row) for row in eachrow(res.entry_samples)],
        "seeds" => string.(res.seeds),
        "successful_seeds" => string.(res.successful_seeds),
    )
    mkpath(dirname(abspath(path)))
    tmp = path * ".tmp"
    open(tmp, "w") do io
        TOML.print(io, payload)
    end
    mv(tmp, path; force = true)
    return abspath(path)
end

end # module BootstrapCI
