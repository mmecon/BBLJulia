module IneqProc

using Random
using LinearAlgebra
import Optim
using ..BBLTypes
using ..BBLStateSpace
using ..MomentIdentification: moment_identification

export AltPolicy, InequalityDiagnostics, default_alt_policy_family,
       estimate_dynamic_params_ineq

struct AltPolicy
    name::String
    inv_scale::Float64
    inv_shift::Float64
    inv_ownk::Float64
    inv_rival::Float64
    inv_active::Float64
    exit_shift::Float64
    exit_ownk::Float64
    exit_active::Float64
end

struct InequalityDiagnostics
    step1_converged::Bool
    step2_converged::Bool
    n_states::Int
    n_alternatives::Int
    n_moments::Int
    n_violated_moments::Int
    violation_share::Float64
    weak_identification::Bool
    step1_objective::Float64
    step2_objective::Float64
    loading_rank::Int
    active_loading_rank::Int
    min_curvature::Float64
    curvature_ratio::Float64
    low_violation_share::Bool
end

function default_alt_policy_family()
    return AltPolicy[
        AltPolicy("inv_scale_up",      1.20,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00),
        AltPolicy("inv_scale_down",    0.80,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00),
        AltPolicy("inv_shift_up",      1.00,  0.45,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00),
        AltPolicy("inv_shift_down",    1.00, -0.45,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00),
        AltPolicy("catch_up",          1.00,  0.00, -1.20,  0.00,  0.00,  0.00,  0.00,  0.00),
        AltPolicy("leader_bias",       1.00,  0.00,  1.20,  0.00,  0.00,  0.00,  0.00,  0.00),
        AltPolicy("competitive_push",  1.00,  0.00,  0.00,  0.90,  0.00,  0.00,  0.00,  0.00),
        AltPolicy("market_crowd_out",  1.00,  0.00,  0.00,  0.00, -0.50,  0.00,  0.00,  0.00),
        AltPolicy("aggressive_exit",   1.00,  0.00,  0.00,  0.00,  0.00,  0.25,  0.00,  0.00),
        AltPolicy("patient_exit",      1.00,  0.00,  0.00,  0.00,  0.00, -0.25,  0.00,  0.00),
        AltPolicy("small_firm_exit",   1.00,  0.00,  0.00,  0.00,  0.00,  0.00, -0.50,  0.00),
        AltPolicy("crowded_exit",      1.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.40),
    ]
end

@inline function _w_to_k(w::Real, cfg)
    scale = hasproperty(cfg, :state_scale) ? cfg.state_scale : 1.5
    intercept = hasproperty(cfg, :state_intercept) ? cfg.state_intercept : -25.0
    isfinite(scale) && scale > 0 ||
        throw(ArgumentError("cfg.state_scale must be finite and positive"))
    k = Int(round((Float64(w) - intercept) / scale))
    return clamp(k, 0, cfg.kmax)
end

@inline function _state_features(state::Vector{Int}, me_idx::Int, cfg)
    own_k = state[me_idx]
    rival_sum = 0.0
    rival_n = 0
    active_n = 0

    @inbounds for i in 1:length(state)
        k = state[i]
        if k > 0
            active_n += 1
        end
        if i != me_idx
            rival_sum += k
            rival_n += 1
        end
    end

    own_k_c = own_k / cfg.kmax - 0.5
    rival_mean = rival_n > 0 ? rival_sum / rival_n : 0.0
    rival_c = rival_mean / cfg.kmax - 0.5
    active_c = active_n / cfg.rlnfirms - 0.5
    return own_k_c, rival_c, active_c
end

@inline function _state_instruments!(out::Vector{Float64}, state::Vector{Int}, me_idx::Int, cfg)
    own_k = state[me_idx] / cfg.kmax
    rival_sum = 0.0
    active_n = 0
    @inbounds for i in eachindex(state)
        active_n += state[i] > 0
        if i != me_idx
            rival_sum += state[i]
        end
    end
    rival_mean = length(state) > 1 ? rival_sum / (length(state) - 1) : 0.0

    # Instruments multiplying a conditional moment inequality must be
    # nonnegative. The former centered features changed the inequality's sign
    # over half of the state space.
    out[1] = 1.0
    out[2] = clamp(own_k, 0.0, 1.0)
    out[3] = clamp(rival_mean / cfg.kmax, 0.0, 1.0)
    out[4] = clamp(active_n / cfg.rlnfirms, 0.0, 1.0)
    return out
end

@inline function _entry_probability(entryllrg::AbstractVector{<:Real},
                                    state::AbstractVector{<:Integer},
                                    binom::Matrix{Int},
                                    n_firms::Int,
                                    kmax::Int)
    full_size = BBLStateSpace.num_states(n_firms, kmax)
    compact_size = BBLStateSpace.num_states(n_firms - 1, kmax)
    if length(entryllrg) == full_size
        idx = BBLStateSpace.encode(state, binom, n_firms)
        return clamp(Float64(entryllrg[idx]), 0.0, 1.0)
    elseif length(entryllrg) == compact_size
        state[end] == 0 || return 0.0
        idx = BBLStateSpace.encode(@view(state[1:n_firms - 1]),
                                   binom, n_firms - 1)
        return clamp(Float64(entryllrg[idx]), 0.0, 1.0)
    end
    throw(DimensionMismatch("entryllrg must have length $full_size (official full-state convention) or $compact_size (legacy compact convention); got $(length(entryllrg))"))
end

@inline function _alt_investment(base_inv::Float64,
                                 state::Vector{Int},
                                 me_idx::Int,
                                 cfg,
                                 alt::AltPolicy)
    own_k_c, rival_c, active_c = _state_features(state, me_idx, cfg)
    inv = alt.inv_scale * base_inv +
          alt.inv_shift +
          alt.inv_ownk * own_k_c +
          alt.inv_rival * rival_c +
          alt.inv_active * active_c
    return clamp(inv, 0.0, 10.0)
end

@inline function _alt_exit(base_exit::Float64,
                           state::Vector{Int},
                           me_idx::Int,
                           cfg,
                           alt::AltPolicy)
    own_k_c, _, active_c = _state_features(state, me_idx, cfg)
    exit_index = base_exit +
                 alt.exit_shift +
                 alt.exit_ownk * own_k_c +
                 alt.exit_active * active_c
    return exit_index > 0.5
end

function _collect_moment_states(invmat::Matrix{Float64},
                                cfg,
                                binom::Matrix{Int},
                                max_states::Int)
    n_firms = cfg.rlnfirms
    if size(invmat, 2) < n_firms + 3
        return Int[], Int[], Float64[]
    end

    rank_col = n_firms + 1
    counts = Dict{Tuple{Int, Int}, Int}()
    state = zeros(Int, n_firms)

    for i in 1:size(invmat, 1)
        rank = Int(round(invmat[i, rank_col]))
        (1 <= rank <= n_firms) || continue

        @inbounds for j in 1:n_firms
            state[j] = _w_to_k(invmat[i, j], cfg)
        end
        sort!(state, rev = true)
        state[rank] > 0 || continue

        w_idx = BBLStateSpace.encode(state, binom, n_firms)
        key = (w_idx, rank)
        counts[key] = get(counts, key, 0) + 1
    end

    isempty(counts) && return Int[], Int[], Float64[]

    keys_vec = collect(keys(counts))
    sort!(keys_vec, by = k -> counts[k], rev = true)
    n_keep = min(max_states, length(keys_vec))

    widxs = Vector{Int}(undef, n_keep)
    ranks = Vector{Int}(undef, n_keep)
    weights = Vector{Float64}(undef, n_keep)
    denom = 0.0

    @inbounds for i in 1:n_keep
        key = keys_vec[i]
        widxs[i] = key[1]
        ranks[i] = key[2]
        weights[i] = counts[key]
        denom += counts[key]
    end

    @inbounds for i in 1:n_keep
        weights[i] /= denom
    end

    return widxs, ranks, weights
end

function _simulate_value(start_state::Vector{Int},
                         start_me_idx::Int,
                         xi::Float64,
                         phi::Float64,
                         trans_a::Float64,
                         trans_delta::Float64,
                         cfg,
                         binom::Matrix{Int},
                         pol_invest::Matrix{Float64},
                         pol_exit::Matrix{Float64},
                         profit_matrix::Matrix{Float64},
                         entryllrg::Vector{Float64},
                         inv_draws::Array{Float64, 3},
                         outside_draws::Matrix{Float64},
                         entry_draws::Matrix{Float64},
                         alt_policy::Union{Nothing, AltPolicy})
    n_firms = cfg.rlnfirms
    n_sim = size(outside_draws, 1)
    n_per = size(outside_draws, 2)

    total_value = 0.0
    wthis = zeros(Int, n_firms)
    wtrans = zeros(Int, n_firms)
    wentry = zeros(Int, n_firms)

    for s in 1:n_sim
        wthis .= start_state
        me_idx = start_me_idx
        sim_profit = 0.0
        disc = 1.0
        active = true

        for t in 1:n_per
            active || break
            w_idx = BBLStateSpace.encode(wthis, binom, n_firms)
            global_shock = outside_draws[s, t] < trans_delta
            inv_me = 0.0
            focal_idx = me_idx
            wentry .= wthis

            @inbounds for k in 1:n_firms
                if wthis[k] > 0
                    base_inv = max(pol_invest[k, w_idx], 0.0)
                    inv = base_inv
                    if alt_policy !== nothing && k == me_idx
                        inv = _alt_investment(base_inv, wthis, me_idx, cfg, alt_policy)
                    end

                    if k == me_idx
                        inv_me = inv
                    end

                    p_success = (trans_a * inv) / (1.0 + trans_a * inv)
                    success = inv_draws[s, t, k] < p_success
                    next_k = wthis[k] + (success ? 1 : 0) - (global_shock ? 1 : 0)
                    wtrans[k] = clamp(next_k, 1, cfg.kmax)
                else
                    wtrans[k] = 0
                end
            end

            # Ordered exit cascade, matching libwproc.c/WProc: once a rank
            # exits, every lower rank exits in the same period. The flag resets
            # next period.
            exited_flag = false
            focal_exited = false
            @inbounds for k in 1:n_firms
                wthis[k] > 0 || continue
                base_exit = pol_exit[k, w_idx]
                exit_now = base_exit > 0.5
                if alt_policy !== nothing && k == focal_idx
                    exit_now = _alt_exit(base_exit, wthis, focal_idx, cfg, alt_policy)
                end
                if exit_now || exited_flag
                    wtrans[k] = 0
                    wentry[k] = 0
                    exited_flag = true
                    if k == focal_idx
                        focal_exited = true
                        me_idx = -1
                    end
                end
            end

            if focal_exited
                sim_profit += phi * disc
                active = false
            else
                sim_profit += (profit_matrix[focal_idx, w_idx] - xi * inv_me) * disc
            end

            active || break

            if wtrans[n_firms] == 0
                entry_prob = _entry_probability(
                    entryllrg, wentry, binom, n_firms, cfg.kmax,
                )
                if entry_draws[s, t] < entry_prob
                    wtrans[n_firms] = max(cfg.entry_k - (global_shock ? 1 : 0), 1)
                end
            end

            me_idx = BBLStateSpace.sort_and_track!(wtrans, me_idx)

            wthis .= wtrans
            disc *= cfg.betad
        end

        total_value += sim_profit
    end

    return total_value / n_sim
end

@inline function _negpart(v::Vector{Float64})
    out = similar(v)
    @inbounds for i in eachindex(v)
        out[i] = v[i] < 0.0 ? v[i] : 0.0
    end
    return out
end

function estimate_dynamic_params_ineq(data::BBLData,
                                      pol_invest::Matrix{Float64},
                                      pol_exit::Matrix{Float64},
                                      profit_matrix::Matrix{Float64},
                                      entryllrg::Vector{Float64},
                                      cfg;
                                      trans_params::Tuple{Float64, Float64} = (cfg.a, cfg.delta),
                                      alt_policies::Vector{AltPolicy} = default_alt_policy_family(),
                                      max_states::Int = 35,
                                      nsim::Int = 50,
                                      nper::Int = 30,
                                      iter_step1::Int = 250,
                                      iter_step2::Int = 250,
                                      w_shrink::Float64 = 0.15,
                                      ridge_w::Float64 = 1e-6,
                                      min_violation_share::Float64 = 0.05,
                                      require_convergence::Bool = true,
                                      return_diagnostics::Bool = false,
                                      verbose::Bool = true,
                                      rng::AbstractRNG = MersenneTwister(2026))
    n_firms = cfg.rlnfirms
    max_states > 0 || throw(ArgumentError("max_states must be positive"))
    nsim > 0 && nper > 0 || throw(ArgumentError("nsim and nper must be positive"))
    iter_step1 > 0 && iter_step2 > 0 ||
        throw(ArgumentError("optimizer iteration limits must be positive"))
    0 <= w_shrink <= 1 || throw(ArgumentError("w_shrink must lie in [0,1]"))
    ridge_w > 0 || throw(ArgumentError("ridge_w must be positive"))
    0 <= min_violation_share <= 1 ||
        throw(ArgumentError("min_violation_share must lie in [0,1]"))
    trans_params[1] > 0 || throw(ArgumentError("transition a must be positive"))
    0 <= trans_params[2] <= 1 || throw(ArgumentError("transition delta must lie in [0,1]"))
    expected_wmax = BBLStateSpace.num_states(n_firms, cfg.kmax)
    expected_wmax2 = BBLStateSpace.num_states(n_firms - 1, cfg.kmax)
    expected_policy_size = (n_firms, expected_wmax)
    size(pol_invest) == expected_policy_size ||
        throw(DimensionMismatch("pol_invest must have size $expected_policy_size"))
    size(pol_exit) == expected_policy_size ||
        throw(DimensionMismatch("pol_exit must have size $expected_policy_size"))
    size(profit_matrix) == expected_policy_size ||
        throw(DimensionMismatch("profit_matrix must have size $expected_policy_size"))
    length(entryllrg) in (expected_wmax, expected_wmax2) ||
        throw(DimensionMismatch("entryllrg must have full-wmax or compact-wmax2 length"))
    binom = BBLStateSpace.gen_binom_matrix(n_firms, cfg.kmax)
    trans_a = trans_params[1]
    trans_delta = trans_params[2]

    widxs, ranks, weights = _collect_moment_states(data.invmat, cfg, binom, max_states)
    isempty(widxs) && throw(ArgumentError("no active moment states available"))
    isempty(alt_policies) && throw(ArgumentError("at least one alternative policy is required"))

    n_states = length(widxs)
    n_alts = length(alt_policies)
    n_inst = 4
    n_moms = n_alts * n_inst

    start_states = [BBLStateSpace.decode(widxs[i], binom, n_firms) for i in 1:n_states]
    instruments = zeros(n_states, n_inst)
    zbuf = zeros(4)
    for i in 1:n_states
        _state_instruments!(zbuf, start_states[i], ranks[i], cfg)
        instruments[i, :] .= zbuf
    end

    inv_draws_by_state = [rand(rng, nsim, nper, n_firms) for _ in 1:n_states]
    outside_draws_by_state = [rand(rng, nsim, nper) for _ in 1:n_states]
    entry_draws_by_state = [rand(rng, nsim, nper) for _ in 1:n_states]

    function compute_moments(theta::Vector{Float64}; return_contrib::Bool = false)
        xi = max(theta[1], 1e-6)
        phi = max(theta[2], 0.0)

        v_obs = zeros(n_states)
        @inbounds for i in 1:n_states
            v_obs[i] = _simulate_value(
                start_states[i], ranks[i], xi, phi, trans_a, trans_delta, cfg, binom,
                pol_invest, pol_exit, profit_matrix, entryllrg,
                inv_draws_by_state[i], outside_draws_by_state[i], entry_draws_by_state[i],
                nothing,
            )
        end

        h = return_contrib ? zeros(n_states, n_moms) : zeros(0, 0)
        g = zeros(n_moms)

        @inbounds for j in 1:n_alts
            alt = alt_policies[j]
            base = (j - 1) * n_inst
            for i in 1:n_states
                v_alt = _simulate_value(
                    start_states[i], ranks[i], xi, phi, trans_a, trans_delta, cfg, binom,
                    pol_invest, pol_exit, profit_matrix, entryllrg,
                    inv_draws_by_state[i], outside_draws_by_state[i], entry_draws_by_state[i],
                    alt,
                )

                dv = v_obs[i] - v_alt
                wt = weights[i]
                for m in 1:n_inst
                    idx = base + m
                    val = dv * instruments[i, m]
                    g[idx] += wt * val
                    if return_contrib
                        h[i, idx] = val
                    end
                end
            end
        end

        return g, h
    end

    criterion = function(theta::Vector{Float64}, W::Matrix{Float64})
        g, _ = compute_moments(theta; return_contrib = false)
        gneg = _negpart(g)
        return dot(gneg, W * gneg)
    end

    lower = [0.0, 0.0]
    upper = [20.0, 30.0]
    x0 = [1.0, cfg.phi]

    verbose && println("Estimating dynamic payoff parameters with BBL-style policy-process inequalities...")
    verbose && println("    Moment states: $n_states, alternatives: $n_alts, instruments: $n_inst")

    W1 = Matrix{Float64}(I, n_moms, n_moms)
    obj1 = θ -> criterion(θ, W1)
    res1 = Optim.optimize(
        obj1, lower, upper, x0,
        Optim.Fminbox(Optim.NelderMead()),
        Optim.Options(iterations = iter_step1, show_trace = false),
    )
    θ1 = Optim.minimizer(res1)
    q1 = Optim.minimum(res1)
    isfinite(q1) || error("inequality step 1 returned a nonfinite objective")

    g1, h1 = compute_moments(θ1; return_contrib = true)
    S = zeros(n_moms, n_moms)
    @inbounds for i in 1:n_states
        centered = h1[i, :] .- g1
        S .+= weights[i] * (centered * transpose(centered))
    end
    diagS = max.(diag(S), ridge_w)
    S = (1 - w_shrink) * S + w_shrink * Matrix(Diagonal(diagS))
    S .+= ridge_w * I(n_moms)
    W2 = pinv(S)
    wscale = max(tr(W2) / n_moms, ridge_w)
    W2 ./= wscale

    obj2 = θ -> criterion(θ, W2)
    res2 = Optim.optimize(
        obj2, lower, upper, θ1,
        Optim.Fminbox(Optim.NelderMead()),
        Optim.Options(iterations = iter_step2, show_trace = false),
    )

    θ2 = Optim.minimizer(res2)
    q2 = Optim.minimum(res2)
    isfinite(q2) || error("inequality step 2 returned a nonfinite objective")

    converged1 = Optim.converged(res1)
    converged2 = Optim.converged(res2)
    if require_convergence && !(converged1 && converged2)
        error("inequality optimization did not converge (step1=$converged1, step2=$converged2)")
    end

    g2, _ = compute_moments(Vector{Float64}(θ2); return_contrib = false)
    n_violated = count(<(0.0), g2)
    violation_share = n_violated / length(g2)
    # Policies and random draws are fixed: payoff moments are affine in ξ, ϕ.
    # Unit differences away from the parameter clamps recover their loadings.
    g_ref, _ = compute_moments([1.0, 1.0])
    g_xi, _ = compute_moments([2.0, 1.0])
    g_phi, _ = compute_moments([1.0, 2.0])
    loadings = hcat(g_xi .- g_ref, g_phi .- g_ref)
    identification = moment_identification(loadings, g2; weight = W2)
    diagnostics = InequalityDiagnostics(
        converged1, converged2, n_states, n_alts, n_moms,
        n_violated, violation_share,
        identification.weak_identification,
        q1, q2,
        identification.loading_rank, identification.active_loading_rank,
        identification.min_curvature, identification.curvature_ratio,
        violation_share < min_violation_share,
    )

    verbose && println("    Inequality criterion: step1=$(round(q1, digits=6)), step2=$(round(q2, digits=6))")
    result = (θ2[1], θ2[2], q2)
    return return_diagnostics ? (result..., diagnostics) : result
end

end # module IneqProc
