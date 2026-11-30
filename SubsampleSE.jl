module SubsampleSE

using Random
using Statistics
using ..BBLTypes
using ..BBLConfig
using ..DGPSim
using ..Estimation

export SubsampleResult, block_subsample, subsample_se,
       moving_block_indices, resample_periods

struct SubsampleResult
    samples::Matrix{Float64}
    names::Vector{String}
    mean::Vector{Float64}
    se::Vector{Float64}
    cover_mask::Vector{Bool}
    subsamplen::Int
    numtimes::Int
    n_accepted::Int
    n_attempted::Int
    rejection_rate::Float64
    rejection_reasons::Dict{String,Int}
end

"""Draw concatenated moving-block indices of total length `nperiods`."""
function moving_block_indices(nperiods::Int, block_length::Int,
                              rng::AbstractRNG = Random.default_rng();
                              circular::Bool = false)
    nperiods > 0 || throw(ArgumentError("nperiods must be positive"))
    1 <= block_length <= nperiods || throw(ArgumentError(
        "block_length must lie in 1:nperiods",
    ))
    out = Int[]
    while length(out) < nperiods
        if circular
            start = rand(rng, 1:nperiods)
            append!(out, [mod1(start + ell, nperiods) for ell in 0:block_length-1])
        else
            start = rand(rng, 1:(nperiods - block_length + 1))
            append!(out, start:(start + block_length - 1))
        end
    end
    resize!(out, nperiods)
    return out
end

function _transition_links(original::BBLData, idx::AbstractVector{Int})
    links = falses(max(length(idx) - 1, 0))
    for t in eachindex(links)
        old = idx[t]
        links[t] = idx[t + 1] == old + 1 && old <= length(original.transition_valid) &&
                   original.transition_valid[old]
    end
    return links
end

"""Copy arbitrary periods into a new panel and mark artificial block boundaries."""
function resample_periods(data::BBLData, idx::AbstractVector{Int})
    validate_panel(data; allow_gaps = true)
    isempty(idx) && throw(ArgumentError("period index vector is empty"))
    all(i -> 1 <= i <= data.numtimes, idx) || throw(BoundsError(data.time_ids, idx))
    n = length(idx)
    return BBLData(
        data.rlnfirms, n, data.wmax, data.kmax,
        Matrix(data.dstate[idx, :]), Matrix(data.dfirmns[idx, :]),
        Matrix(data.dexit[idx, :]), Matrix(data.dinvest[idx, :]),
        Matrix(data.dquant[idx, :]), Matrix(data.dprice[idx, :]),
        zeros(0, 0), Float64[], BitMatrix(data.observed[idx, :]),
        copy(data.firm_ids), Matrix{Any}(data.firm_id_at[idx, :]),
        Any[(resampled_period = t, source_time = data.time_ids[idx[t]]) for t in 1:n],
        data.market_id,
        Matrix{Any}(data.cluster_ids[idx, :]),
        Array(data.demand_instruments[idx, :, :]),
        Array(data.cost_shifters[idx, :, :]),
        copy(data.demand_instrument_names), copy(data.cost_shifter_names),
        _transition_links(data, idx),
    )
end

function _rows_for_periods(rows, old_periods, idx, links; transitions::Bool = false)
    out = Vector{Vector{Float64}}()
    new_periods = Int[]
    for (new_t, old_t) in enumerate(idx)
        transitions && (new_t > length(links) || !links[new_t]) && continue
        for r in eachindex(rows)
            if old_periods[r] == old_t
                push!(out, copy(rows[r]))
                push!(new_periods, new_t)
            end
        end
    end
    return out, new_periods
end

function resample_periods(sim::DGPSim.SimulationData, idx::AbstractVector{Int})
    size(sim.demand_shock) == (sim.data.numtimes, sim.data.rlnfirms) ||
        throw(DimensionMismatch("SimulationData.demand_shock must be T×N"))
    size(sim.supply_instrument) == (sim.data.numtimes, sim.data.rlnfirms) ||
        throw(DimensionMismatch("SimulationData.supply_instrument must be T×N"))
    length(sim.entry_per_period) == sim.data.numtimes ||
        throw(DimensionMismatch("SimulationData.entry_per_period must have length T"))
    data = resample_periods(sim.data, idx)
    links = data.transition_valid
    raw_ep, p_ep = _rows_for_periods(
        sim.raw_obs_estproc, sim.period_idx_estproc, idx, links,
    )
    raw_gm, p_gm = _rows_for_periods(
        sim.raw_obs_gmopt, sim.period_idx_gmopt, idx, links; transitions = true,
    )
    entries = Vector{Union{Nothing,Tuple{Int,Bool}}}(undef, length(idx))
    for (new_t, old_t) in enumerate(idx)
        entries[new_t] = new_t <= length(links) && links[new_t] ?
                         sim.entry_per_period[old_t] : nothing
    end
    return DGPSim.SimulationData(
        data, raw_ep, raw_gm, p_ep, p_gm, entries,
        sim.profit_matrix_true, sim.model_params_true, sim.dgp,
        Matrix(sim.demand_shock[idx, :]), Matrix(sim.supply_instrument[idx, :]),
    )
end

block_subsample(data::BBLData, start_row::Int, subsamplen::Int) =
    resample_periods(data, start_row:(start_row + subsamplen - 1))

block_subsample(sim::DGPSim.SimulationData, start_row::Int, subsamplen::Int) =
    resample_periods(sim, start_row:(start_row + subsamplen - 1))

function _estimate(x, cfg, rng; kwargs...)
    return x isa BBLData ?
        Estimation.estimate_from_data(x, cfg; rng = rng, kwargs...) :
        Estimation.estimate_from_sim(x, cfg; rng = rng, kwargs...)
end

function _reject!(reasons::Dict{String,Int}, reason::String)
    reasons[reason] = get(reasons, reason, 0) + 1
end

"""
    subsample_se(sample, cfg; ...)

Contiguous-block subsampling for either fixed empirical `BBLData` or
`SimulationData`. Nonfinite and partial estimates are always rejected.
`rejection_rate`, attempts, and reason counts make the effective sample
explicit. The function returns NaN summaries rather than reducing an empty
accepted set.
"""
function subsample_se(sample, cfg;
                      nsubsamples::Int = cfg.nsubsamples,
                      subsamplen::Int = cfg.subsamplen,
                      rng::AbstractRNG = Random.default_rng(),
                      point_est::Union{Nothing,AbstractVector{<:Real}} = nothing,
                      maxbdiff::Union{Nothing,AbstractVector{<:Real}} = nothing,
                      max_attempts::Int = max(5 * nsubsamples, nsubsamples),
                      verbose::Bool = true,
                      estimate_fn::Union{Nothing,Function} = nothing,
                      est_kwargs...)
    data = if sample isa BBLData
        sample
    elseif sample isa DGPSim.SimulationData
        sample.data
    else
        throw(ArgumentError("sample must be BBLData or SimulationData"))
    end
    numtimes = data.numtimes
    1 <= subsamplen < numtimes || throw(ArgumentError(
        "subsamplen must be in 1:(numtimes-1)",
    ))
    nsubsamples > 0 || throw(ArgumentError("nsubsamples must be positive"))
    nstarts = numtimes - subsamplen + 1
    nsubsamples <= nstarts || throw(ArgumentError(
        "nsubsamples=$nsubsamples exceeds the $nstarts distinct contiguous blocks; " *
        "increase the panel length, shorten subsamplen, or request fewer subsamples",
    ))
    max_attempts > 0 || throw(ArgumentError("max_attempts must be positive"))
    n_params = length(Estimation.PACK_NAMES)
    point_est !== nothing && length(point_est) != n_params &&
        throw(ArgumentError("point_est length mismatch"))
    maxbdiff !== nothing && length(maxbdiff) != n_params &&
        throw(ArgumentError("maxbdiff length mismatch"))
    (point_est === nothing) == (maxbdiff === nothing) || throw(ArgumentError(
        "point_est and maxbdiff must be supplied together",
    ))
    point_est !== nothing && !all(isfinite, point_est) && throw(ArgumentError(
        "point_est must be finite",
    ))
    maxbdiff !== nothing &&
        !all(x -> !isnan(x) && x >= 0, maxbdiff) && throw(ArgumentError(
            "maxbdiff entries must be nonnegative or Inf",
        ))

    samples = fill(NaN, nsubsamples, n_params)
    accepted_mask = falses(nsubsamples)
    reasons = Dict{String,Int}()
    accepted = 0
    attempts = 0
    # True subsampling uses distinct data subsets. Randomize their order once,
    # then visit each at most once instead of over-weighting duplicate blocks.
    candidate_starts = randperm(rng, nstarts)
    attempt_limit = min(max_attempts, nstarts)
    verbose && println("Subsample SE: target=$nsubsamples, block=$subsamplen/$numtimes")

    while accepted < nsubsamples && attempts < attempt_limit
        attempts += 1
        start = candidate_starts[attempts]
        sub = block_subsample(sample, start, subsamplen)
        estimate_rng = MersenneTwister(rand(rng, UInt64))
        est = try
            estimate_fn === nothing ? _estimate(sub, cfg, estimate_rng; est_kwargs...) :
                estimate_fn(sub, cfg; rng = estimate_rng, est_kwargs...)
        catch err
            _reject!(reasons, "exception")
            verbose && println("  [reject $attempts] exception: $(sprint(showerror, err))")
            continue
        end
        if !est.ok
            _reject!(reasons, "partial_or_failed")
            verbose && println("  [reject $attempts] $(est.message)")
            continue
        end
        pvec = try
            Estimation.pack_params(est)
        catch err
            _reject!(reasons, "invalid_output")
            verbose && println("  [reject $attempts] invalid output: $(sprint(showerror, err))")
            continue
        end
        if length(pvec) != n_params || length(est.entry_values) != length(cfg.quants)
            _reject!(reasons, "dimension_mismatch")
            verbose && println("  [reject $attempts] output dimension mismatch")
            continue
        end
        if !all(isfinite, pvec) || !all(isfinite, est.entry_values)
            _reject!(reasons, "nonfinite")
            verbose && println("  [reject $attempts] nonfinite estimate")
            continue
        end
        if point_est !== nothing && maxbdiff !== nothing
            outside = any(k -> isfinite(maxbdiff[k]) &&
                              abs(pvec[k] - point_est[k]) > maxbdiff[k],
                          eachindex(point_est))
            if outside
                _reject!(reasons, "maxbdiff")
                verbose && println("  [reject $attempts] maxbdiff")
                continue
            end
        end
        accepted += 1
        samples[accepted, :] .= pvec
        accepted_mask[accepted] = true
        verbose && println("  [accept $accepted/$nsubsamples] start=$start")
    end

    accepted < nsubsamples && @warn(
        "Subsample SE accepted only $accepted/$nsubsamples after $attempts distinct blocks",
    )
    mean_vec = fill(NaN, n_params)
    se = fill(NaN, n_params)
    if accepted > 0
        used = @view samples[1:accepted, :]
        mean_vec .= vec(mean(used, dims = 1))
        if accepted >= 2
            centered = used .- transpose(mean_vec)
            sd = sqrt.(vec(sum(centered .^ 2, dims = 1)) ./ (accepted - 1))
            se .= sd .* sqrt(subsamplen / numtimes)
        end
    end
    rejection_rate = attempts == 0 ? 0.0 : (attempts - accepted) / attempts
    return SubsampleResult(
        samples, copy(Estimation.PACK_NAMES), mean_vec, se, accepted_mask,
        subsamplen, numtimes, accepted, attempts, rejection_rate, reasons,
    )
end

end # module SubsampleSE
