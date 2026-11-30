module Estimation

using Dates
using LinearAlgebra
using Random
using Serialization
using Statistics
using TOML
using ..BBLTypes
using ..BBLStateSpace
using ..BBLConfig
using ..BertrandProfitProc
using ..DemandCostProc
using ..EstProc
using ..GmOpt
using ..IneqProc
using ..WProc
using ..EstEntryProc
using ..DGPSim

export StageDiagnostic, PreparedEstimationData, EstimateResult,
       prepare_empirical_data, estimate_from_data, estimate_from_sim,
       pack_params, pipeline_estimate_fn, estimate_dict, save_estimate,
       save_checkpoint, load_checkpoint, PACK_NAMES

struct StageDiagnostic
    name::Symbol
    status::Symbol
    message::String
    metrics::Dict{String,Any}
end

struct PreparedEstimationData
    data::BBLData
    raw_obs_estproc::Vector{Vector{Float64}}
    raw_obs_gmopt::Vector{Vector{Float64}}
    period_idx_estproc::Vector{Int}
    period_idx_gmopt::Vector{Int}
    entry_per_period::Vector{Union{Nothing,Tuple{Int,Bool}}}
    source::Symbol
end

struct EstimateResult
    alpha_hat::Float64
    beta_hat::Float64
    estmc::Vector{Float64}
    dc_first_stage_f::Float64
    est_a::Float64
    est_delta::Float64
    est_xi_ineq::Float64
    est_phi_ineq::Float64
    ineq_obj::Float64
    md_xi::Float64
    md_phi::Float64
    md_obj::Float64
    entry_values::Vector{Float64}
    quants::Vector{Float64}
    ok::Bool
    message::String
    diagnostics::Dict{Symbol,StageDiagnostic}
end

# Compatibility with the original 16-field constructor.
EstimateResult(alpha_hat, beta_hat, estmc, dc_first_stage_f,
               est_a, est_delta, est_xi_ineq, est_phi_ineq, ineq_obj,
               md_xi, md_phi, md_obj, entry_values, quants, ok, message) =
    EstimateResult(alpha_hat, beta_hat, estmc, dc_first_stage_f,
                   est_a, est_delta, est_xi_ineq, est_phi_ineq, ineq_obj,
                   md_xi, md_phi, md_obj, entry_values, quants, ok, message,
                   Dict{Symbol,StageDiagnostic}())

const PACK_NAMES = ["md_xi", "md_phi", "ineq_xi", "ineq_phi",
                    "a", "delta", "alpha", "beta"]

pack_params(est::EstimateResult) = [est.md_xi, est.md_phi,
    est.est_xi_ineq, est.est_phi_ineq, est.est_a, est.est_delta,
    est.alpha_hat, est.beta_hat]

function _diag!(diagnostics, name::Symbol, status::Symbol, message::AbstractString = "";
                metrics...)
    diagnostics[name] = StageDiagnostic(
        name, status, String(message), Dict{String,Any}(string(k) => v for (k, v) in metrics),
    )
end

function _empty_result(cfg, diagnostics, message;
                       alpha = NaN, beta = NaN, estmc = Float64[], first_f = NaN,
                       a = NaN, delta = NaN, xi_ineq = NaN, phi_ineq = NaN,
                       ineq_obj = NaN, md_xi = NaN, md_phi = NaN, md_obj = NaN,
                       entry_values = fill(NaN, length(cfg.quants)))
    return EstimateResult(
        alpha, beta, estmc, first_f, a, delta,
        xi_ineq, phi_ineq, ineq_obj, md_xi, md_phi, md_obj,
        entry_values, collect(Float64, cfg.quants), false, String(message), diagnostics,
    )
end

function _state_and_ranks(data::BBLData, t::Int)
    N = data.rlnfirms
    by_firm = zeros(Int, N)
    for j in 1:N
        if data.observed[t, j]
            x = data.dstate[t, j]
            isfinite(x) || throw(ArgumentError("nonfinite observed state at time=$t firm=$j"))
            by_firm[j] = Int(round(x))
        end
    end
    perm = sortperm(by_firm; rev = true, alg = Base.Sort.MergeSort)
    sorted_state = by_firm[perm]
    rank_of_firm = zeros(Int, N)
    for (rank, firm) in enumerate(perm)
        rank_of_firm[firm] = rank
    end
    return sorted_state, rank_of_firm
end

function _active_firms(data::BBLData, t::Int)
    active = Dict{Any,Int}()
    for j in 1:data.rlnfirms
        data.observed[t, j] || continue
        data.dstate[t, j] > 0 || continue
        fid = data.firm_id_at[t, j]
        fid === nothing && throw(ArgumentError(
            "active cell has no persistent firm ID at time=$(repr(data.time_ids[t])) slot=$j",
        ))
        haskey(active, fid) && throw(ArgumentError(
            "persistent firm $(repr(fid)) occupies multiple active slots at time=$(repr(data.time_ids[t]))",
        ))
        active[fid] = j
    end
    return active
end

function _post_exit_state(data::BBLData, t::Int, rank_of_firm::Vector{Int})
    N = data.rlnfirms
    by_slot = zeros(Int, N)
    exits_by_rank = falses(N)
    active_by_rank = falses(N)
    for j in 1:N
        data.observed[t, j] || continue
        k = Int(round(data.dstate[t, j]))
        k > 0 || continue
        rank = rank_of_firm[j]
        active_by_rank[rank] = true
        exits_by_rank[rank] = data.dexit[t, j] >= 0.5
        by_slot[j] = exits_by_rank[rank] ? 0 : k
    end

    # The GAUSS simulation and counterfactual code use an ordered exit rule:
    # once a rank exits, every lower active rank exits in that period.
    first_exit = findfirst(exits_by_rank)
    if first_exit !== nothing
        for rank in first_exit:N
            if active_by_rank[rank] && !exits_by_rank[rank]
                throw(ArgumentError(
                    "exit actions violate the ordered-exit restriction at time=$(repr(data.time_ids[t])): " *
                    "rank $first_exit exits but lower active rank $rank does not",
                ))
            end
        end
    end
    sort!(by_slot; rev = true)
    return by_slot
end

function _scaled_bandwidth(bandwidth, nvars::Int, scale::Real, name::AbstractString)
    isfinite(scale) && scale > 0 || throw(ArgumentError("state scale must be finite and positive"))
    if bandwidth isa Real
        isfinite(bandwidth) && bandwidth > 0 || throw(ArgumentError("$name must be positive"))
        return Float64(bandwidth) * Float64(scale)
    end
    bw = Float64.(bandwidth)
    length(bw) == nvars || throw(DimensionMismatch(
        "$name must be scalar or have $nvars entries; got $(length(bw))",
    ))
    all(x -> isfinite(x) && x > 0, bw) || throw(ArgumentError("$name must be positive"))
    return bw .* Float64(scale)
end

function _isotonic_cdf(values::AbstractVector{<:Real})
    n = length(values)
    n == 0 && return Float64[]
    levels = Float64[]
    weights = Int[]
    starts = Int[]
    stops = Int[]
    for i in 1:n
        push!(levels, clamp(Float64(values[i]), 0.0, 1.0))
        push!(weights, 1)
        push!(starts, i)
        push!(stops, i)
        while length(levels) >= 2 && levels[end - 1] > levels[end]
            total_weight = weights[end - 1] + weights[end]
            merged = (weights[end - 1] * levels[end - 1] +
                      weights[end] * levels[end]) / total_weight
            levels[end - 1] = merged
            weights[end - 1] = total_weight
            stops[end - 1] = stops[end]
            pop!(levels)
            pop!(weights)
            pop!(starts)
            pop!(stops)
        end
    end
    fitted = Vector{Float64}(undef, n)
    for b in eachindex(levels)
        fitted[starts[b]:stops[b]] .= levels[b]
    end
    return fitted
end

"""
    prepare_empirical_data(data, cfg) -> PreparedEstimationData

Build rank-aware policy observations, persistent-firm transition observations,
and entry opportunities from a validated `BBLData`. Missing panel cells are
treated as vacant model slots, never as zero-valued observations. Transitions
are matched by `firm_id_at`, so an incumbent may move between sorted ranks or
dynamic slots. They are never linked across `data.transition_valid == false`.

An entry opportunity is evaluated after the period-t ordered exit decisions and
before investment/common-shock transitions. Its compact state is the sorted
post-exit incumbent state with the trailing vacancy removed. This is the
economically coherent version of the GAUSS `makeentrymat` convention and, in
particular, includes vacancies created by an incumbent exit.
"""
function prepare_empirical_data(data::BBLData, cfg)
    validate_panel(data; allow_gaps = true)
    data.rlnfirms == cfg.rlnfirms || throw(ArgumentError(
        "data has $(data.rlnfirms) firms but cfg.rlnfirms=$(cfg.rlnfirms)",
    ))
    data.kmax == cfg.kmax || throw(ArgumentError(
        "data.kmax=$(data.kmax) differs from cfg.kmax=$(cfg.kmax); construct matching cfg",
    ))

    raw_ep = Vector{Vector{Float64}}()
    raw_gm = Vector{Vector{Float64}}()
    idx_ep = Int[]
    idx_gm = Int[]
    entries = Vector{Union{Nothing,Tuple{Int,Bool}}}(undef, data.numtimes)
    fill!(entries, nothing)
    binom = gen_binom_matrix(cfg.rlnfirms, cfg.kmax)

    active_by_period = [_active_firms(data, t) for t in 1:data.numtimes]
    post_exit_by_period = Vector{Vector{Int}}(undef, data.numtimes)

    for t in 1:data.numtimes
        state, rank_of_firm = _state_and_ranks(data, t)
        post_exit_by_period[t] = _post_exit_state(data, t, rank_of_firm)
        state_w = Float64.(BBLConfig.rescale(state, cfg))
        for j in 1:data.rlnfirms
            data.observed[t, j] || continue
            data.dstate[t, j] > 0 || continue
            inv, ex = data.dinvest[t, j], data.dexit[t, j]
            isfinite(inv) && isfinite(ex) || continue
            obs = vcat(state_w, Float64(rank_of_firm[j]), inv, ex)
            push!(raw_ep, obs)
            push!(idx_ep, t)
        end

        if t < data.numtimes && data.transition_valid[t]
            current = active_by_period[t]
            following = active_by_period[t + 1]
            new_ids = [fid for fid in keys(following) if !haskey(current, fid)]
            length(new_ids) <= 1 || throw(ArgumentError(
                "more than one entrant becomes active between times $(repr(data.time_ids[t])) " *
                "and $(repr(data.time_ids[t + 1])); the BBL model permits one potential entrant per period",
            ))

            # Validate realized exit/continuation identities before constructing
            # transition observations. A data gap belongs in transition_valid,
            # not as an unrecorded economic exit.
            for (fid, j) in current
                exits = data.dexit[t, j] >= 0.5
                continues = haskey(following, fid)
                exits && continues && throw(ArgumentError(
                    "firm $(repr(fid)) is coded as exiting at time $(repr(data.time_ids[t])) but is active next period",
                ))
                !exits && !continues && throw(ArgumentError(
                    "firm $(repr(fid)) disappears after time $(repr(data.time_ids[t])) without a coded exit; " *
                    "mark the link invalid if this is attrition or a data gap",
                ))
            end

            post_exit = post_exit_by_period[t]
            has_opportunity = post_exit[end] == 0
            !has_opportunity && !isempty(new_ids) && throw(ArgumentError(
                "a new active firm appears after time $(repr(data.time_ids[t])) even though the post-exit state has no vacancy",
            ))
            if has_opportunity
                inc_idx = encode(@view(post_exit[1:cfg.rlnfirms-1]),
                                 binom, cfg.rlnfirms - 1)
                entries[t] = (inc_idx, !isempty(new_ids))
            end
        end
    end

    for t in 1:(data.numtimes - 1)
        data.transition_valid[t] || continue
        following = active_by_period[t + 1]
        period_changes = Int[]
        for (fid, j) in active_by_period[t]
            data.dexit[t, j] < 0.5 || continue
            haskey(following, fid) || continue # guarded above; keeps logic explicit
            jnext = following[fid]
            k = data.dstate[t, j]
            knext = data.dstate[t + 1, jnext]
            inv = data.dinvest[t, j]
            ex = data.dexit[t, j]
            all(isfinite, (k, knext, inv, ex)) || continue
            k > 0 && knext > 0 && ex < 0.5 || continue
            change = Int(round(knext - k))
            change in (-1, 0, 1) || throw(ArgumentError(
                "firm $(repr(fid)) changes state by $change between times $(repr(data.time_ids[t])) " *
                "and $(repr(data.time_ids[t + 1])); the maintained transition law permits only -1, 0, or 1",
            ))
            push!(period_changes, change)
            persistent_code = data.dfirmns[t, j]
            push!(raw_gm, [Float64(change), inv, k, persistent_code])
            push!(idx_gm, t)
        end
        1 in period_changes && -1 in period_changes && throw(ArgumentError(
            "period $(repr(data.time_ids[t])) contains both upward and downward uncensored state changes, " *
            "which is impossible under the common-shock transition law",
        ))
    end

    return PreparedEstimationData(data, raw_ep, raw_gm, idx_ep, idx_gm,
                                  entries, :empirical)
end

function _prepare_simulation(sim::DGPSim.SimulationData, cfg)
    size(sim.demand_shock) == (sim.data.numtimes, sim.data.rlnfirms) ||
        throw(DimensionMismatch("SimulationData.demand_shock must be T×N"))
    size(sim.supply_instrument) == (sim.data.numtimes, sim.data.rlnfirms) ||
        throw(DimensionMismatch("SimulationData.supply_instrument must be T×N"))

    # Reconstruct exactly what an empirical researcher can observe. This avoids
    # using latent or terminal-period simulation rows that are unavailable in a
    # real panel and keeps point estimation and resampling on the same path.
    prepared = prepare_empirical_data(sim.data, cfg)
    return PreparedEstimationData(
        prepared.data, prepared.raw_obs_estproc, prepared.raw_obs_gmopt,
        prepared.period_idx_estproc, prepared.period_idx_gmopt,
        prepared.entry_per_period, :monte_carlo,
    )
end

function _entry_statistics(entries, cfg)
    counts = zeros(Int, cfg.wmax2)
    yes = zeros(Int, cfg.wmax2)
    for entry in entries
        entry === nothing && continue
        compact_idx, did_enter = entry
        1 <= compact_idx <= cfg.wmax2 || throw(ArgumentError(
            "entry incumbent-state index $compact_idx outside 1:$(cfg.wmax2)",
        ))
        counts[compact_idx] += 1
        yes[compact_idx] += did_enter
    end
    total = sum(counts)
    total > 0 || return nothing
    frequencies = counts ./ total
    return frequencies, counts, yes
end

function _gmopt(data, period_ids)
    try
        return estimate_investment_params_optim(
            data; period_ids = period_ids, return_diagnostics = true,
        )
    catch err
        # Compatibility with older GmOpt while a user checks out mixed commits.
        if err isa MethodError && err.f === estimate_investment_params_optim
            a, delta = estimate_investment_params_optim(data)
            return a, delta, nothing
        end
        rethrow()
    end
end

function _estimate(prepared::PreparedEstimationData, cfg;
                   rng::AbstractRNG,
                   verbose::Bool,
                   replication_mode::Symbol,
                   ni_md::Int,
                   nsim_md::Int,
                   nsim_entry::Int,
                   ineq_max_states::Int,
                   ineq_nsim::Int,
                   ineq_nper::Int,
                   require_external_instruments::Bool,
                   demand_method::Symbol,
                   demand_cluster,
                   cost_structure::Symbol,
                   min_first_stage_f::Union{Nothing,Real},
                   fail_on_weak_first_stage::Bool,
                   gauss_exact::Bool = false)
    replication_mode in (:gauss, :extended) ||
        throw(ArgumentError("replication_mode must be :gauss or :extended"))
    gauss_exact && replication_mode !== :gauss &&
        throw(ArgumentError("gauss_exact=true requires replication_mode=:gauss"))
    rank_rule = gauss_exact ? :gauss : :relative
    diagnostics = Dict{Symbol,StageDiagnostic}()
    # Estimation uses `invmat` as stage-specific scratch storage. Work on a
    # private copy so point estimation never mutates the user's empirical panel
    # or a SimulationData object later reused by inference routines.
    data = deepcopy(prepared.data)
    binom = gen_binom_matrix(cfg.rlnfirms, cfg.kmax)
    min_first_stage_f !== nothing &&
        (!isfinite(min_first_stage_f) || min_first_stage_f < 0) &&
        throw(ArgumentError("min_first_stage_f must be nonnegative and finite, or nothing"))

    verbose && println("  [est] demand/cost")
    dc_est = try
        estimate_demand_and_cost(
            data, cfg; method = demand_method,
            cluster = demand_cluster,
            cost_structure = cost_structure,
            require_external_instruments = require_external_instruments,
        )
    catch err
        msg = "demand/cost threw: $(sprint(showerror, err))"
        _diag!(diagnostics, :demand_cost, :failed, msg)
        return _empty_result(cfg, diagnostics, msg)
    end
    if !dc_est.ok || !all(isfinite, [dc_est.alpha_hat, dc_est.beta_hat, dc_est.estmc...])
        msg = "demand/cost failed: $(dc_est.message)"
        _diag!(diagnostics, :demand_cost, :failed, msg;
               nobs = dc_est.nobs, instrument_source = string(dc_est.instrument_source))
        return _empty_result(cfg, diagnostics, msg)
    end
    weak_first_stage = demand_method === :iv && min_first_stage_f !== nothing &&
        (!isfinite(dc_est.first_stage_f) || dc_est.first_stage_f < min_first_stage_f)
    if weak_first_stage
        msg = "weak demand first stage: robust F=$(dc_est.first_stage_f), threshold=$min_first_stage_f"
        status = fail_on_weak_first_stage ? :failed : :warning
        _diag!(diagnostics, :demand_cost, status, msg;
               nobs = dc_est.nobs, first_stage_f = dc_est.first_stage_f,
               first_stage_threshold = min_first_stage_f,
               weak_first_stage = true, nclusters = dc_est.nclusters,
               instrument_source = string(dc_est.instrument_source),
               method = string(dc_est.method), cost_structure = string(cost_structure),
               alpha_se = dc_est.alpha_se, beta_se = dc_est.beta_se,
               j_stat = dc_est.j_stat, j_dof = dc_est.j_dof,
               cost_r2 = dc_est.cost_r2)
        if fail_on_weak_first_stage
            return _empty_result(cfg, diagnostics, msg;
                alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
                estmc = dc_est.estmc, first_f = dc_est.first_stage_f)
        end
    else
        _diag!(diagnostics, :demand_cost, :ok, dc_est.message;
               nobs = dc_est.nobs, first_stage_f = dc_est.first_stage_f,
               first_stage_threshold = demand_method !== :iv ? "not_applicable" :
                                       min_first_stage_f === nothing ? "disabled" : min_first_stage_f,
               weak_first_stage = false, nclusters = dc_est.nclusters,
               instrument_source = string(dc_est.instrument_source),
               method = string(dc_est.method), cost_structure = string(cost_structure),
               alpha_se = dc_est.alpha_se, beta_se = dc_est.beta_se,
               j_stat = dc_est.j_stat, j_dof = dc_est.j_dof,
               cost_r2 = dc_est.cost_r2)
    end

    model_params = ModelParams(
        cfg.rlnfirms, cfg.wmax, cfg.M, dc_est.estmc,
        cfg.income, dc_est.alpha_hat, dc_est.beta_hat, cfg.wstar,
        cfg.state_scale, cfg.state_intercept,
    )
    profit_matrix = try
        statprofs(model_params, cfg.kmax; replication_mode)
    catch err
        msg = "static-profit construction failed: $(sprint(showerror, err))"
        _diag!(diagnostics, :static_profit, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f)
    end
    all(isfinite, profit_matrix) || begin
        msg = "static-profit matrix contains nonfinite values"
        _diag!(diagnostics, :static_profit, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f)
    end
    _diag!(diagnostics, :static_profit, :ok; nstates = size(profit_matrix, 2),
           replication_mode = string(replication_mode))

    isempty(prepared.raw_obs_estproc) && begin
        msg = "no policy observations"
        _diag!(diagnostics, :policy, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f)
    end
    policy_obs = reduce(vcat, permutedims.(prepared.raw_obs_estproc))
    data.invmat = Matrix{Float64}(policy_obs)
    pol_invest, pol_exit = try
        inv_bw = _scaled_bandwidth(cfg.invbw, cfg.rlnfirms,
                                   cfg.state_scale, "invbw")
        exit_bw = _scaled_bandwidth(cfg.exitbw, cfg.rlnfirms,
                                    cfg.state_scale, "exitbw")
        estimate_policy_functions(
            data, inv_bw, exit_bw;
            state_scale = cfg.state_scale,
            state_intercept = cfg.state_intercept,
            standardize = false,
            replication_mode = replication_mode,
            rank_rule,
            verbose = verbose,
        )
    catch err
        msg = "policy estimation failed: $(sprint(showerror, err))"
        _diag!(diagnostics, :policy, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f)
    end
    if !all(isfinite, pol_invest) || !all(isfinite, pol_exit)
        msg = "policy estimates contain nonfinite values"
        _diag!(diagnostics, :policy, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f)
    end
    _diag!(diagnostics, :policy, :ok; nobs = length(prepared.raw_obs_estproc),
           replication_mode = string(replication_mode),
           rank_rule = string(rank_rule))

    isempty(prepared.raw_obs_gmopt) && begin
        msg = "no valid persistent-firm transition observations"
        _diag!(diagnostics, :transition, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f)
    end
    gm_obs = reduce(vcat, permutedims.(prepared.raw_obs_gmopt))
    data.invmat = Matrix{Float64}(gm_obs)
    est_a, est_delta, gm_diag = try
        _gmopt(data, prepared.period_idx_gmopt)
    catch err
        msg = "transition estimation failed: $(sprint(showerror, err))"
        _diag!(diagnostics, :transition, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f)
    end
    if !(isfinite(est_a) && isfinite(est_delta) && est_a > 0 && 0 <= est_delta <= 1)
        msg = "transition estimates are invalid (a=$est_a, delta=$est_delta)"
        _diag!(diagnostics, :transition, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f)
    end
    if gm_diag === nothing || !gm_diag.converged || gm_diag.likelihood != :joint ||
       gm_diag.n_groups < 2
        msg = gm_diag === nothing ?
              "transition estimator did not return grouped diagnostics" :
              "grouped transition likelihood invalid: likelihood=$(gm_diag.likelihood), converged=$(gm_diag.converged), groups=$(gm_diag.n_groups)"
        _diag!(diagnostics, :transition, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f,
            a = est_a, delta = est_delta)
    end
    gm_metrics = Dict{String,Any}("nobs" => length(prepared.raw_obs_gmopt))
    if gm_diag !== nothing
        for key in propertynames(gm_diag)
            gm_metrics[string(key)] = getproperty(gm_diag, key)
        end
    end
    diagnostics[:transition] = StageDiagnostic(:transition, :ok, "", gm_metrics)

    entry_stats = _entry_statistics(prepared.entry_per_period, cfg)
    entry_stats === nothing && begin
        msg = "no observed entry opportunities"
        _diag!(diagnostics, :entry_policy, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f,
            a = est_a, delta = est_delta)
    end
    frequencies1, entry_counts, entry_yes = entry_stats
    entryllrg, entry_policy_diag = try
        entry_bw = _scaled_bandwidth(cfg.entrybw, cfg.rlnfirms - 1,
                                     cfg.state_scale, "entrybw")
        out = EstProc.estimate_entry_policy(
            prepared.entry_per_period, cfg, entry_bw;
            state_scale = cfg.state_scale,
            state_intercept = cfg.state_intercept,
            verbose = verbose,
            return_diagnostics = true,
            rank_rule,
        )
        out isa Tuple ? (out[1], length(out) >= 2 ? out[2] : nothing) : (out, nothing)
    catch err
        if err isa MethodError && err.f === EstProc.estimate_entry_policy && !gauss_exact
            out = EstProc.estimate_entry_policy(
                prepared.entry_per_period, cfg,
                _scaled_bandwidth(cfg.entrybw, cfg.rlnfirms - 1,
                                  cfg.state_scale, "entrybw");
                state_scale = cfg.state_scale,
                state_intercept = cfg.state_intercept,
                verbose = verbose,
            )
            (out, nothing)
        else
            msg = "entry-policy estimation failed: $(sprint(showerror, err))"
            _diag!(diagnostics, :entry_policy, :failed, msg)
            return _empty_result(cfg, diagnostics, msg;
                alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
                estmc = dc_est.estmc, first_f = dc_est.first_stage_f,
                a = est_a, delta = est_delta)
        end
    end
    length(entryllrg) == cfg.wmax && all(isfinite, entryllrg) || begin
        msg = "entry-policy estimator did not return a finite full-wmax vector"
        _diag!(diagnostics, :entry_policy, :failed, msg)
        return _empty_result(cfg, diagnostics, msg;
            alpha = dc_est.alpha_hat, beta = dc_est.beta_hat,
            estmc = dc_est.estmc, first_f = dc_est.first_stage_f,
            a = est_a, delta = est_delta)
    end
    entry_metrics = Dict{String,Any}(
        "opportunities" => sum(entry_counts), "entries" => sum(entry_yes),
        "distinct_states" => count(>(0), entry_counts), "index_space" => "full_wmax",
    )
    if entry_policy_diag !== nothing
        for key in propertynames(entry_policy_diag)
            entry_metrics[string(key)] = getproperty(entry_policy_diag, key)
        end
    end
    diagnostics[:entry_policy] = StageDiagnostic(:entry_policy, :ok, "", entry_metrics)

    data.invmat = Matrix{Float64}(policy_obs)
    ineq_diag = nothing
    est_xi_ineq, est_phi_ineq, ineq_obj = try
        out = estimate_dynamic_params_ineq(
            data, pol_invest, pol_exit, profit_matrix, entryllrg, cfg;
            trans_params = (est_a, est_delta),
            alt_policies = default_alt_policy_family(),
            max_states = ineq_max_states, nsim = ineq_nsim,
            nper = ineq_nper, rng = rng, verbose = verbose,
            require_convergence = true, return_diagnostics = true,
        )
        if length(out) >= 4
            ineq_diag = out[4]
        end
        (out[1], out[2], out[3])
    catch err
        msg = "inequality estimation failed: $(sprint(showerror, err))"
        _diag!(diagnostics, :inequality, :failed, msg)
        (NaN, NaN, NaN)
    end
    ineq_ok = all(isfinite, (est_xi_ineq, est_phi_ineq, ineq_obj)) &&
              ineq_diag !== nothing && ineq_diag.step1_converged &&
              ineq_diag.step2_converged && !ineq_diag.weak_identification
    if ineq_ok
        metrics = Dict{String,Any}("objective" => ineq_obj)
        if ineq_diag !== nothing
            for key in propertynames(ineq_diag)
                metrics[string(key)] = getproperty(ineq_diag, key)
            end
        end
        diagnostics[:inequality] = StageDiagnostic(:inequality, :ok, "", metrics)
    elseif !haskey(diagnostics, :inequality)
        reason = !all(isfinite, (est_xi_ineq, est_phi_ineq, ineq_obj)) ?
                 "nonfinite inequality result" :
                 ineq_diag === nothing ? "missing inequality diagnostics" :
                 !(ineq_diag.step1_converged && ineq_diag.step2_converged) ?
                 "inequality optimizer did not converge" :
                 "inequality moments are weakly identified"
        metrics = Dict{String,Any}("objective" => ineq_obj)
        if ineq_diag !== nothing
            for key in propertynames(ineq_diag)
                metrics[string(key)] = getproperty(ineq_diag, key)
            end
        end
        diagnostics[:inequality] = StageDiagnostic(:inequality, :failed, reason, metrics)
        est_xi_ineq = est_phi_ineq = NaN
    end

    active_pairs = Tuple{Int,Int,Vector{Int},Int}[]
    for t in 1:data.numtimes
        state, rank_of_firm = _state_and_ranks(data, t)
        for j in 1:data.rlnfirms
            if data.observed[t, j] && data.dstate[t, j] > 0
                push!(active_pairs, (t, j, state, rank_of_firm[j]))
            end
        end
    end
    md_xi = md_phi = md_obj = NaN
    if isempty(active_pairs)
        _diag!(diagnostics, :minimum_distance, :failed, "no active firm-state pairs")
    else
        ni_eff = min(cfg.ni, ni_md)
        alt_inv = cfg.sd1 .* randn(rng, ni_eff)
        alt_exit = cfg.sd2 .* randn(rng, ni_eff)
        states = Vector{Vector{Int}}(undef, ni_eff)
        me = Vector{Int}(undef, ni_eff)
        for i in 1:ni_eff
            pair = active_pairs[rand(rng, eachindex(active_pairs))]
            states[i] = copy(pair[3])
            me[i] = pair[4]
        end
        wp = WSimParams(
            cfg.rlnfirms, cfg.kmax, cfg.entry_k, nsim_md, cfg.nper, cfg.betad,
            [est_a, est_delta], pol_invest, pol_exit, profit_matrix, entryllrg,
        )
        try
            wvector, simsigma = WProc.compute_wvector(
                alt_inv, alt_exit, states, me, wp, binom; rng = rng,
            )
            md_out = WProc.estimate_md_params(
                wvector; b0 = [-1.0, cfg.phi], rng = rng,
                return_diagnostics = true,
            )
            b_md, md_obj = md_out[1], md_out[2]
            md_diag = length(md_out) >= 3 ? md_out[3] : nothing
            md_xi, md_phi = -b_md[1], b_md[2]
            md_valid = all(isfinite, (md_xi, md_phi, md_obj)) &&
                       b_md[1] < 0.0 && md_phi >= 0.0 &&
                       md_diag !== nothing && md_diag.converged &&
                       !md_diag.weak_identification
            if md_valid
                metrics = Dict{String,Any}(
                    "objective" => md_obj, "n_moments" => size(wvector, 1),
                    "simulation_variance_trace" => tr(simsigma),
                )
                if md_diag !== nothing
                    for key in propertynames(md_diag)
                        metrics[string(key)] = getproperty(md_diag, key)
                    end
                end
                diagnostics[:minimum_distance] = StageDiagnostic(
                    :minimum_distance, :ok, "", metrics,
                )
            else
                reason = !all(isfinite, (md_xi, md_phi, md_obj)) ? "nonfinite MD result" :
                         md_diag === nothing ? "missing MD diagnostics" :
                         !md_diag.converged ? "MD optimizer did not converge" :
                         "MD moments are weakly identified"
                metrics = Dict{String,Any}("objective" => md_obj)
                if md_diag !== nothing
                    for key in propertynames(md_diag)
                        metrics[string(key)] = getproperty(md_diag, key)
                    end
                end
                diagnostics[:minimum_distance] = StageDiagnostic(
                    :minimum_distance, :failed, reason, metrics,
                )
                md_xi = md_phi = md_obj = NaN
            end
        catch err
            _diag!(diagnostics, :minimum_distance, :failed,
                   "MD estimation failed: $(sprint(showerror, err))")
        end
    end

    entry_values = fill(NaN, length(cfg.quants))
    if isfinite(md_xi) && isfinite(md_phi)
        # GAUSS estentryqs selects states with at least one observed entry.
        entry_support = gauss_exact ? Float64.(entry_yes) : frequencies1
        ep = EntryParams(
            cfg.rlnfirms, cfg.wmax2, nsim_entry, cfg.nper, cfg.kmax,
            cfg.entry_k, cfg.betad, entry_support, entryllrg,
            pol_invest, pol_exit, profit_matrix, [est_a, est_delta],
        )
        try
            raw_entry_values, entry_diag = estentryqs(
                collect(Float64, cfg.quants), cfg.entrycostbw,
                [md_xi, md_phi], ep; rng = rng, verbose = verbose,
                return_diagnostics = true,
                monotone = !gauss_exact, bound = !gauss_exact, rank_rule,
            )
            if all(isfinite, raw_entry_values)
                entry_values = gauss_exact ? copy(raw_entry_values) :
                               _isotonic_cdf(raw_entry_values)
                max_adjustment = entry_diag.monotone_max_adjustment
                n_outside = count(entry_diag.outside_value_support)
                _diag!(diagnostics, :entry_cost, n_outside > 0 ? :warning : :ok,
                       n_outside > 0 ? "entry CDF grid extends outside simulated entry-value support" :
                       max_adjustment > 1e-10 ? "monotone CDF projection applied" : "";
                       ngrid = length(entry_values),
                       n_observed_states = length(entry_diag.observed_states),
                       value_support = entry_diag.value_support,
                       n_grid_outside_value_support = n_outside,
                       kernel_effective_states = entry_diag.kernel_effective_states,
                       monotone_projection_max_adjustment = max_adjustment,
                       gauss_exact = gauss_exact)
            else
                _diag!(diagnostics, :entry_cost, :failed, "entry CDF contains nonfinite values")
            end
        catch err
            _diag!(diagnostics, :entry_cost, :failed,
                   "entry-cost estimation failed: $(sprint(showerror, err))")
        end
    else
        _diag!(diagnostics, :entry_cost, :failed, "MD payoff estimates unavailable")
    end

    required = (:demand_cost, :static_profit, :policy, :transition,
                :entry_policy, :inequality, :minimum_distance, :entry_cost)
    failed = [name for name in required
              if !haskey(diagnostics, name) ||
                 !(diagnostics[name].status in (:ok, :warning))]
    warnings = [name for name in required
                if haskey(diagnostics, name) && diagnostics[name].status == :warning]
    ok = isempty(failed) && all(isfinite, pack_params(EstimateResult(
        dc_est.alpha_hat, dc_est.beta_hat, dc_est.estmc, dc_est.first_stage_f,
        est_a, est_delta, est_xi_ineq, est_phi_ineq, ineq_obj,
        md_xi, md_phi, md_obj, entry_values, collect(Float64, cfg.quants),
        true, "", diagnostics,
    ))) && all(isfinite, entry_values)
    message = ok ? (isempty(warnings) ? "ok" :
                    "ok with warnings: $(join(string.(warnings), ", "))") :
                   "failed/partial stages: $(join(string.(failed), ", "))"
    return EstimateResult(
        dc_est.alpha_hat, dc_est.beta_hat, dc_est.estmc, dc_est.first_stage_f,
        est_a, est_delta, est_xi_ineq, est_phi_ineq, ineq_obj,
        md_xi, md_phi, md_obj, entry_values, collect(Float64, cfg.quants),
        ok, message, diagnostics,
    )
end

function estimate_from_sim(sim::DGPSim.SimulationData, cfg;
                           rng::AbstractRNG = Random.default_rng(),
                           verbose::Bool = false,
                           replication_mode::Symbol = :extended,
                           ni_md::Int = 120, nsim_md::Int = 400,
                           nsim_entry::Int = cfg.nentrysim,
                           ineq_max_states::Int = 24,
                           ineq_nsim::Int = 30,
                           ineq_nper::Int = 24,
                           require_external_instruments::Bool = false,
                           demand_method::Symbol = :iv,
                           demand_cluster = :time,
                           cost_structure::Symbol = :symmetric,
                           min_first_stage_f::Union{Nothing,Real} = 10.0,
                           fail_on_weak_first_stage::Bool = false,
                           gauss_exact::Bool = false)
    return _estimate(_prepare_simulation(sim, cfg), cfg;
        rng, verbose, replication_mode, ni_md, nsim_md, nsim_entry,
        ineq_max_states, ineq_nsim, ineq_nper,
        require_external_instruments, demand_method, demand_cluster,
        cost_structure,
        min_first_stage_f, fail_on_weak_first_stage, gauss_exact)
end

function estimate_from_data(data::BBLData, cfg;
                            rng::AbstractRNG = Random.default_rng(),
                            verbose::Bool = false,
                            replication_mode::Symbol = :extended,
                            ni_md::Int = 120, nsim_md::Int = 400,
                            nsim_entry::Int = cfg.nentrysim,
                            ineq_max_states::Int = 24,
                            ineq_nsim::Int = 30,
                            ineq_nper::Int = 24,
                            require_external_instruments::Bool = true,
                            demand_method::Symbol = :iv,
                            demand_cluster = :time,
                            cost_structure::Symbol = :symmetric,
                            min_first_stage_f::Union{Nothing,Real} = 10.0,
                            fail_on_weak_first_stage::Bool = true,
                            gauss_exact::Bool = false)
    prepared = prepare_empirical_data(data, cfg)
    return _estimate(prepared, cfg;
        rng, verbose, replication_mode, ni_md, nsim_md, nsim_entry,
        ineq_max_states, ineq_nsim, ineq_nper,
        require_external_instruments, demand_method, demand_cluster,
        cost_structure,
        min_first_stage_f, fail_on_weak_first_stage, gauss_exact)
end

pipeline_estimate_fn(x, cfg; kwargs...) = x isa BBLData ?
    estimate_from_data(x, cfg; kwargs...) : estimate_from_sim(x, cfg; kwargs...)

function _toml_value(x)
    x isa Symbol && return String(x)
    x isa AbstractMatrix && return [_toml_value(collect(row)) for row in eachrow(x)]
    x isa AbstractArray && return [_toml_value(v) for v in x]
    x isa AbstractDict && return Dict(string(k) => _toml_value(v) for (k, v) in x)
    x isa NamedTuple && return Dict(string(k) => _toml_value(v) for (k, v) in pairs(x))
    x === nothing && return ""
    return x
end

function estimate_dict(est::EstimateResult; metadata = Dict())
    diagnostics = Dict{String,Any}()
    for (name, d) in est.diagnostics
        diagnostics[string(name)] = Dict(
            "status" => string(d.status), "message" => d.message,
            "metrics" => _toml_value(d.metrics),
        )
    end
    return Dict{String,Any}(
        "schema_version" => 1,
        "created_at" => string(now()),
        "ok" => est.ok,
        "message" => est.message,
        "parameters" => Dict(name => value for (name, value) in zip(PACK_NAMES, pack_params(est))),
        "marginal_costs" => est.estmc,
        "first_stage_f" => est.dc_first_stage_f,
        "entry_grid" => est.quants,
        "entry_cdf" => est.entry_values,
        "diagnostics" => diagnostics,
        "metadata" => _toml_value(metadata),
    )
end

function save_estimate(path::AbstractString, est::EstimateResult; metadata = Dict())
    dir = dirname(abspath(path))
    mkpath(dir)
    tmp = path * ".tmp"
    open(tmp, "w") do io
        TOML.print(io, estimate_dict(est; metadata))
    end
    mv(tmp, path; force = true)
    return abspath(path)
end

function save_checkpoint(path::AbstractString, payload)
    mkpath(dirname(abspath(path)))
    tmp = path * ".tmp"
    open(tmp, "w") do io
        serialize(io, payload)
    end
    mv(tmp, path; force = true)
    return abspath(path)
end

function load_checkpoint(path::AbstractString)
    isfile(path) || throw(ArgumentError("checkpoint does not exist: $path"))
    return open(deserialize, path)
end

end # module Estimation
