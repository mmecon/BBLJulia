module DGPSim

using Random
using Statistics
using Distributions
using ..BBLTypes
using ..BBLStateSpace
using ..BBLConfig
using ..BertrandProfitProc

export simulate_dgp, SimulationData, DGPParams

"""
    DGPParams

DGP tuning knobs separated from `cfg` so bootstrap drivers can vary them.
Matches the hard-coded values used in `run_bbl2.jl`.
"""
Base.@kwdef struct DGPParams
    inv_cost_base::Float64 = 1.0      # true ξ
    cost_sigma::Float64    = 0.2      # LogNormal(0, σ) cost shock
    scrap_value::Float64   = 6.0      # true ϕ
    exit_shock_scale::Float64 = 0.0   # optional private scrap shock; zero matches BBL MC
    demand_sigma::Float64 = 0.06      # additive log-demand shock
    supply_cost_scale::Float64 = 0.25 # loading on observed excluded cost shifter
    init_state::Vector{Int} = [10, 10, 10]
end

"""
    SimulationData

Everything downstream needs. `period_idx_*` let us block-subsample the
observation-level matrices by picking a contiguous slice of periods.

- `entry_per_period[t] = (inc_idx, did_enter::Bool)` when period t had an entry
  opportunity, else `nothing`. Used to re-aggregate entry stats after a
  subsample.
- `data.dfirmns[t, rank]` stores the persistent firm identifier occupying each
  sorted rank. `period_idx_gmopt` groups transition rows by period and the
  optional fourth element of each transition row is that persistent ID.
- `demand_shock` and `supply_instrument` expose the mutually independent
  demand innovation and excluded marginal-cost shifter used in the static DGP.
"""
struct SimulationData
    data::BBLData
    raw_obs_estproc::Vector{Vector{Float64}}
    raw_obs_gmopt::Vector{Vector{Float64}}
    period_idx_estproc::Vector{Int}
    period_idx_gmopt::Vector{Int}
    entry_per_period::Vector{Union{Nothing, Tuple{Int, Bool}}}
    profit_matrix_true::Matrix{Float64}
    model_params_true::ModelParams
    dgp::DGPParams
    demand_shock::Matrix{Float64}
    supply_instrument::Matrix{Float64}
end

# Backward-compatible constructor used by block-subsampling code.  A subsample
# that predates the shock fields retains correctly shaped zero placeholders.
function SimulationData(data::BBLData,
                        raw_obs_estproc::Vector{Vector{Float64}},
                        raw_obs_gmopt::Vector{Vector{Float64}},
                        period_idx_estproc::Vector{Int},
                        period_idx_gmopt::Vector{Int},
                        entry_per_period::Vector{Union{Nothing, Tuple{Int, Bool}}},
                        profit_matrix_true::Matrix{Float64},
                        model_params_true::ModelParams,
                        dgp::DGPParams)
    z = zeros(data.numtimes, data.rlnfirms)
    return SimulationData(data, raw_obs_estproc, raw_obs_gmopt,
                          period_idx_estproc, period_idx_gmopt,
                          entry_per_period, profit_matrix_true,
                          model_params_true, dgp, copy(z), z)
end

function _solve_optimal_investment(k_own::Int,
                                   k_others::Vector{Int},
                                   profit_matrix::Matrix{Float64},
                                   cfg, cost_shock::Float64,
                                   binom::Matrix{Int})
    (k_own == 0 || k_own >= cfg.kmax) && return 0.0

    full_state_now = vcat(k_own, k_others)
    state_vec_now = sort(full_state_now, rev=true)
    idx_now = encode(state_vec_now, binom, cfg.rlnfirms)
    rank_now = findfirst(==(k_own), state_vec_now)
    pi_now = profit_matrix[rank_now, idx_now]

    state_vec_next = copy(full_state_now)
    state_vec_next[1] = min(k_own + 1, cfg.kmax)
    sort!(state_vec_next, rev=true)
    idx_next = encode(state_vec_next, binom, cfg.rlnfirms)
    rank_next = findfirst(==(min(k_own + 1, cfg.kmax)), state_vec_next)
    pi_next = profit_matrix[rank_next, idx_next]

    delta_V = max(0.0, (pi_next - pi_now) / (1.0 - cfg.betad))
    term = (cfg.a * cfg.betad * delta_V) / cost_shock
    term <= 1.0 && return 0.0
    return min((sqrt(term) - 1.0) / cfg.a, 10.0)
end

function _approx_entry_value(state::Vector{Int},
                             profit_matrix::Matrix{Float64},
                             cfg, binom::Matrix{Int})
    # The semi-structural DGP uses the static-profit perpetuity approximation,
    # but respects BBL timing: the date-t cost is compared with beta times the
    # expected date-(t+1) incumbent value.
    expected_next_value = 0.0
    for S in 0:1
        prob = S == 1 ? cfg.delta : (1.0 - cfg.delta)
        hyp = copy(state)
        @inbounds for j in 1:(cfg.rlnfirms - 1)
            if hyp[j] > 0
                hyp[j] = clamp(hyp[j] - S, 1, cfg.kmax)
            end
        end
        hyp[end] = clamp(cfg.entry_k - S, 1, cfg.kmax)
        entrant_rank = BBLStateSpace.sort_and_track!(hyp, cfg.rlnfirms)
        h_idx = encode(hyp, binom, cfg.rlnfirms)
        expected_next_value += prob *
            profit_matrix[entrant_rank, h_idx] / (1.0 - cfg.betad)
    end
    return cfg.betad * expected_next_value
end

"""
    simulate_dgp(cfg; rng, dgp) -> SimulationData

Reproduces the semi-structural DGP from `run_bbl2.jl`. Tracks period index per
observation so callers can block-subsample by consecutive periods.
"""
function simulate_dgp(cfg;
                      rng::AbstractRNG = MersenneTwister(2026),
                      dgp::DGPParams = DGPParams())

    BBLConfig.validate_config(cfg)
    length(dgp.init_state) == cfg.rlnfirms ||
        throw(ArgumentError("init_state must have length rlnfirms"))
    all(k -> 0 <= k <= cfg.kmax, dgp.init_state) ||
        throw(ArgumentError("init_state entries must lie in 0:kmax"))
    isfinite(dgp.inv_cost_base) && dgp.inv_cost_base > 0 ||
        throw(ArgumentError("inv_cost_base must be finite and positive"))
    isfinite(dgp.cost_sigma) && dgp.cost_sigma >= 0 ||
        throw(ArgumentError("cost_sigma must be finite and nonnegative"))
    isfinite(dgp.scrap_value) && dgp.scrap_value >= 0 ||
        throw(ArgumentError("scrap_value must be finite and nonnegative"))
    isfinite(dgp.exit_shock_scale) && dgp.exit_shock_scale >= 0 ||
        throw(ArgumentError("exit_shock_scale must be finite and nonnegative"))
    isfinite(dgp.demand_sigma) && dgp.demand_sigma >= 0 ||
        throw(ArgumentError("demand_sigma must be finite and nonnegative"))
    isfinite(dgp.supply_cost_scale) && dgp.supply_cost_scale >= 0 ||
        throw(ArgumentError("supply_cost_scale must be finite and nonnegative"))

    model_params_true = ModelParams(
        cfg.rlnfirms, cfg.wmax, cfg.M,
        fill(cfg.mc, cfg.rlnfirms),
        cfg.income, cfg.alpha, cfg.beta, cfg.wstar,
        cfg.state_scale, cfg.state_intercept,
    )
    profit_matrix_true = statprofs(model_params_true, cfg.kmax)

    data = BBLData(cfg.rlnfirms, cfg.numtimes, cfg.wmax, cfg.kmax)
    # DGP storage is the anonymous sorted-state representation; dfirmns and
    # cluster_ids carry the persistent identity occupying each rank over time.
    data.firm_ids = Any[Symbol("rank_$(r)") for r in 1:cfg.rlnfirms]
    data.observed .= false
    data.demand_instruments = zeros(cfg.numtimes, cfg.rlnfirms, 1)
    data.cost_shifters = zeros(cfg.numtimes, cfg.rlnfirms, 1)
    data.demand_instrument_names = [:supply_cost_shifter]
    data.cost_shifter_names = [:marginal_cost_shifter]
    binom = gen_binom_matrix(cfg.rlnfirms, cfg.kmax)

    initial_perm = sortperm(dgp.init_state; rev = true, alg = Base.Sort.MergeSort)
    current_state = dgp.init_state[initial_perm]
    current_ids = [current_state[r] > 0 ? initial_perm[r] : 0
                   for r in 1:cfg.rlnfirms]
    next_firm_id = cfg.rlnfirms + 1

    demand_shocks = zeros(cfg.numtimes, cfg.rlnfirms)
    supply_instruments = zeros(cfg.numtimes, cfg.rlnfirms)

    raw_obs_estproc  = Vector{Vector{Float64}}()
    raw_obs_gmopt    = Vector{Vector{Float64}}()
    period_idx_ep    = Int[]
    period_idx_gm    = Int[]
    entry_per_period = Vector{Union{Nothing, Tuple{Int, Bool}}}(undef, cfg.numtimes)
    fill!(entry_per_period, nothing)

    for t in 1:cfg.numtimes
        data.dstate[t, :] .= current_state
        data.dfirmns[t, :] .= current_ids
        @inbounds for r in 1:cfg.rlnfirms
            is_active = current_state[r] > 0
            data.observed[t, r] = is_active
            data.cluster_ids[t, r] = is_active ? current_ids[r] : nothing
            # `dfirmns` is retained for compatibility with the translated
            # Gauss routines, while `firm_id_at` is the authoritative
            # identity map used by empirical panel/transition code.
            data.firm_id_at[t, r] = is_active ? current_ids[r] : nothing
        end
        data.dprice[t, :] .= 0.0
        data.dquant[t, :] .= 0.0

        active_idxs = findall(>(0), current_state)
        if !isempty(active_idxs)
            n_active = length(active_idxs)
            w_active = BBLConfig.rescale(current_state[active_idxs], cfg)
            xi = dgp.demand_sigma .* randn(rng, n_active)
            z_cost = randn(rng, n_active)
            mc_active = clamp.(cfg.mc .+ dgp.supply_cost_scale .* z_cost,
                               0.01, cfg.income - 1e-4)
            active_params = ModelParams(
                n_active, num_states(n_active, cfg.kmax), cfg.M,
                mc_active,
                cfg.income, cfg.alpha, cfg.beta, cfg.wstar,
                cfg.state_scale, cfg.state_intercept,
            )
            p_active, s_active, _ = solve_market(
                w_active, active_params; demand_shock = xi,
            )
            for j in 1:n_active
                idx = active_idxs[j]
                data.dprice[t, idx] = p_active[j]
                data.dquant[t, idx] = cfg.M * s_active[j]
                demand_shocks[t, idx] = xi[j]
                supply_instruments[t, idx] = z_cost[j]
                data.demand_instruments[t, idx, 1] = z_cost[j]
                data.cost_shifters[t, idx, 1] = z_cost[j]
            end
        end

        investments  = zeros(Float64, cfg.rlnfirms)
        exits        = zeros(Float64, cfg.rlnfirms)

        for i in 1:cfg.rlnfirms
            k = current_state[i]
            if k == 0
                investments[i] = 0.0
                exits[i] = 0.0
                continue
            end
            s_idx = encode(current_state, binom, cfg.rlnfirms)
            rank  = findfirst(==(k), current_state)
            curr_profit = profit_matrix_true[rank, s_idx]
            continuation_val = curr_profit / (1 - cfg.betad)

            exit_shock = dgp.exit_shock_scale > 0 ?
                         rand(rng) * dgp.exit_shock_scale : 0.0
            if continuation_val < (dgp.scrap_value + exit_shock)
                exits[i] = 1.0
                investments[i] = 0.0
                data.dexit[t, i] = 1.0
                obs = BBLConfig.rescale(current_state, cfg)
                push!(obs, Float64(i))
                push!(obs, 0.0)
                push!(obs, 1.0)
                push!(raw_obs_estproc, obs)
                push!(period_idx_ep, t)
                continue
            end

            others = [current_state[j] for j in 1:cfg.rlnfirms if j != i]
            cost_shock = dgp.inv_cost_base * rand(rng, LogNormal(0, dgp.cost_sigma))
            x_star = _solve_optimal_investment(k, others, profit_matrix_true,
                                               cfg, cost_shock, binom)
            investments[i] = x_star
            exits[i] = 0.0

            data.dinvest[t, i] = x_star
            data.dexit[t, i]   = 0.0

            obs = BBLConfig.rescale(current_state, cfg)
            push!(obs, Float64(i))
            push!(obs, x_star)
            push!(obs, 0.0)
            push!(raw_obs_estproc, obs)
            push!(period_idx_ep, t)
        end

        # Official Gauss timing: incumbent exits are applied first.  The
        # potential entrant observes this post-exit state, so an exit-created
        # vacancy is a valid entry opportunity. Entry precedes realization of
        # investment successes and the common shock, which determine t+1.
        post_exit_state = copy(current_state)
        post_exit_ids = copy(current_ids)
        for i in 1:cfg.rlnfirms
            if current_state[i] == 0 || exits[i] == 1.0
                post_exit_state[i] = 0
                post_exit_ids[i] = 0
            end
        end
        perm_exit = sortperm(post_exit_state; rev = true, alg = Base.Sort.MergeSort)
        post_exit_state = post_exit_state[perm_exit]
        post_exit_ids = post_exit_ids[perm_exit]

        # No entry or transition observation is identifiable from the final
        # panel row.  Contemporaneous incumbent actions above remain usable.
        if t == cfg.numtimes
            current_state = post_exit_state
            current_ids = post_exit_ids
            continue
        end

        entrant_id = 0
        if post_exit_state[end] == 0
            inc_idx = encode(@view(post_exit_state[1:cfg.rlnfirms-1]),
                             binom, cfg.rlnfirms - 1)
            entry_value = _approx_entry_value(post_exit_state,
                                              profit_matrix_true, cfg, binom)
            did_enter = entry_value > rand(rng, Uniform(cfg.x_entryl, cfg.x_entryh))
            entry_per_period[t] = (inc_idx, did_enter)
            if did_enter
                empty_slot = findlast(==(0), post_exit_state)
                post_exit_state[empty_slot] = cfg.entry_k
                entrant_id = next_firm_id
                post_exit_ids[empty_slot] = entrant_id
                next_firm_id += 1
                perm_entry = sortperm(post_exit_state; rev = true,
                                      alg = Base.Sort.MergeSort)
                post_exit_state = post_exit_state[perm_entry]
                post_exit_ids = post_exit_ids[perm_entry]
            end
        end

        global_shock = rand(rng) < cfg.delta
        state_by_id = Dict(current_ids[i] => current_state[i]
                           for i in eachindex(current_ids) if current_ids[i] > 0)
        inv_by_id = Dict(current_ids[i] => investments[i]
                         for i in eachindex(current_ids) if current_ids[i] > 0)
        next_state = zeros(Int, cfg.rlnfirms)
        next_ids = copy(post_exit_ids)
        for i in 1:cfg.rlnfirms
            k = post_exit_state[i]
            id = post_exit_ids[i]
            k == 0 && continue
            inv = id == entrant_id ? 0.0 : inv_by_id[id]
            prob_success = (cfg.a * inv) / (1.0 + cfg.a * inv)
            success = id != entrant_id && rand(rng) < prob_success
            next_state[i] = clamp(k + (success ? 1 : 0) -
                                  (global_shock ? 1 : 0), 1, cfg.kmax)
            if id != entrant_id
                observed_change = next_state[i] - state_by_id[id]
                push!(raw_obs_gmopt,
                      [Float64(observed_change), inv, Float64(state_by_id[id]),
                       Float64(id)])
                push!(period_idx_gm, t)
            end
        end
        perm = sortperm(next_state; rev = true, alg = Base.Sort.MergeSort)
        current_state = next_state[perm]
        current_ids = next_ids[perm]
    end

    return SimulationData(
        data, raw_obs_estproc, raw_obs_gmopt,
        period_idx_ep, period_idx_gm,
        entry_per_period, profit_matrix_true,
        model_params_true, dgp, demand_shocks, supply_instruments,
    )
end

end # module
