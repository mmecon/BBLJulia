module ContinuousTime

# ==============================================================================
# Doraszelski–Judd (2012, QE) style continuous-time MPE solver + event-time
# simulator for the Ericson–Pakes / BBL dynamic oligopoly.
#
# Primitives in continuous time:
#   - Discount rate ρ (annualised; ρ = −log(βd) recovers the DT geometric factor).
#   - Global depreciation: single Poisson event at rate λ_d moves ALL active
#     firms' k down by 1 simultaneously.
#   - Own investment: firm i at investment intensity x_i ≥ 0 draws "up" jumps
#     at Poisson rate h(x_i) = a·x_i/(1 + a·x_i). Concave hazard → interior FOC.
#   - Flow profit π(ω) from static Bertrand equilibrium (reused from
#     BertrandProfitProc.statprofs, period-less).
#   - Exit: optimal stopping at scrap value ϕ.
#   - Entry: when trailing slot empty, potential entrant arrives at rate λ_E;
#     entry probability per arrival = clamp((EV_entrant − x_entryl)/span, 0, 1).
#     Effective entry rate η(ω) = λ_E · Pr[entry].
#
# HJB (for firm i active at ω, not exiting):
#   ρ·V_i(ω) = π_i(ω) − x_i
#            + h(x_i)         · [V_i(ω^{up_i}) − V_i(ω)]
#            + Σ_{k≠i} h(x_k) · [V_i(ω^{up_k}) − V_i(ω)]
#            + λ_d            · [V_i(ω^{down}) − V_i(ω)]
#            + η(ω)           · [V_i(ω^{entry}) − V_i(ω)]    (if applicable)
#
# Rearranged for fixed-point update (with last-iter V on RHS):
#   V_i(ω) = (π_i(ω) − x_i + Σ_e λ_e · V_i(ω_e)) / (ρ + Σ_e λ_e)
# where the sum runs over all transition events e with rate λ_e.
#
# FOC for x_i (maximize -x + h(x)·ΔV_i in continuous time):
#   x_i* = (sqrt(a · ΔV_i) − 1) / a    if a·ΔV_i > 1 else 0
# Note: no discount factor in the FOC — unlike the DT analog x* = (√(a·βd·ΔV)−1)/a,
# the CT FOC has no ρ because the HJB already ρ-discounts V. Dividing ΔV by ρ
# (as in an earlier draft of this file) inflates x by ~1/√ρ and breaks
# convergence. Keep: x* = (√(a·ΔV)−1)/a.
# ==============================================================================

using Random
using Statistics
using LinearAlgebra
using ..BBLTypes
using ..BBLStateSpace
using ..BertrandProfitProc

export CTConfig, CTMPEResult, CTEventLog,
       ct_config_from_dt, solve_ct_mpe, simulate_ct

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
"""
    CTConfig

Continuous-time primitives. `from_dt(cfg)` calibrates these so one period of
the DT model ≈ one time unit of CT (matching small-dt transition probs).
"""
Base.@kwdef struct CTConfig
    rlnfirms::Int
    kmax::Int
    wmax::Int
    M::Float64
    mc::Float64
    income::Float64
    alpha::Float64
    beta::Float64
    wstar::Float64
    state_scale::Float64 = 1.5
    state_intercept::Float64 = -25.0
    phi::Float64
    entry_k::Int
    x_entryl::Float64
    x_entryh::Float64
    # CT-specific rates / discounting
    rho::Float64      # discount rate
    lambda_d::Float64 # global depreciation rate
    lambda_E::Float64 # entrant-arrival rate (Poisson; modulated by entry prob)
    a::Float64        # hazard scale  h(x) = a x / (1 + a x)
end

"""
    ct_config_from_dt(cfg) -> CTConfig

Rate-calibration from the discrete-time `BBLConfig.get_params()` output.
- ρ = −log(βd)          (so e^{−ρ·1} = βd over one "period")
- λ_d = −log(1−δ)       (so Pr[no down over unit time] = 1−δ)
- λ_E = 1 per unit time (one potential entrant per period on average)
- a, ϕ, entry bounds, market primitives copied verbatim.
"""
function ct_config_from_dt(cfg)
    0.0 < cfg.betad < 1.0 || throw(ArgumentError("betad must lie in (0,1)"))
    0.0 <= cfg.delta < 1.0 ||
        throw(ArgumentError("delta must lie in [0,1) for a finite CT rate"))
    return CTConfig(
        rlnfirms = cfg.rlnfirms, kmax = cfg.kmax, wmax = cfg.wmax,
        M = cfg.M, mc = cfg.mc, income = cfg.income,
        alpha = cfg.alpha, beta = cfg.beta, wstar = cfg.wstar,
        state_scale = cfg.state_scale, state_intercept = cfg.state_intercept,
        phi = cfg.phi, entry_k = cfg.entry_k,
        x_entryl = cfg.x_entryl, x_entryh = cfg.x_entryh,
        rho = -log(cfg.betad),
        lambda_d = -log(1 - cfg.delta),
        lambda_E = 1.0,
        a = cfg.a,
    )
end

# ------------------------------------------------------------------
# Results
# ------------------------------------------------------------------
"""
    CTMPEResult

Same field naming as PakesMcGuire.MPEResult so downstream consumers can swap
between CT and DT solutions.
"""
struct CTMPEResult
    v::Matrix{Float64}          # (nf × wmax)
    x::Matrix{Float64}          # (nf × wmax)   investment intensity
    h::Matrix{Float64}          # (nf × wmax)   hazard h(x) = a x / (1+ax)
    isexit::Matrix{Bool}        # (nf × wmax)
    isentry::Vector{Float64}    # (wmax,)       entry PROBABILITY per arrival
    eta::Vector{Float64}        # (wmax,)       entry RATE η(ω) = λ_E · isentry
    profit::Matrix{Float64}
    share::Matrix{Float64}
    sprice::Matrix{Float64}
    squant::Matrix{Float64}
    iter::Int
    converged::Bool
    max_diff::Float64
end

# ------------------------------------------------------------------
# Solver
# ------------------------------------------------------------------
"""
    solve_ct_mpe(ctcfg; tol=1e-4, maxiter=500, damp=0.3, verbose=true)

Damped Gauss–Seidel on V, X, isexit, η. Returns CTMPEResult.
"""
function solve_ct_mpe(ctcfg::CTConfig;
                      tol::Float64   = 1e-4,
                      maxiter::Int   = 500,
                      damp::Float64  = 0.3,
                      verbose::Bool  = true,
                      V_init         = nothing,
                      X_init         = nothing)

    0.0 <= damp < 1.0 || throw(ArgumentError("damp must satisfy 0 <= damp < 1"))
    tol > 0.0 || throw(ArgumentError("tol must be positive"))
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    ctcfg.rlnfirms >= 1 || throw(ArgumentError("rlnfirms must be positive"))
    ctcfg.kmax >= 1 || throw(ArgumentError("kmax must be positive"))
    1 <= ctcfg.entry_k <= ctcfg.kmax ||
        throw(ArgumentError("entry_k must lie in 1:kmax"))
    expected_wmax = num_states(ctcfg.rlnfirms, ctcfg.kmax)
    ctcfg.wmax == expected_wmax || throw(ArgumentError(
        "ctcfg.wmax=$(ctcfg.wmax) is inconsistent with the state space $expected_wmax",
    ))
    isfinite(ctcfg.rho) && ctcfg.rho > 0.0 ||
        throw(ArgumentError("rho must be finite and positive"))
    isfinite(ctcfg.lambda_d) && ctcfg.lambda_d >= 0.0 ||
        throw(ArgumentError("lambda_d must be finite and nonnegative"))
    isfinite(ctcfg.lambda_E) && ctcfg.lambda_E >= 0.0 ||
        throw(ArgumentError("lambda_E must be finite and nonnegative"))
    isfinite(ctcfg.a) && ctcfg.a > 0.0 ||
        throw(ArgumentError("a must be finite and positive"))
    isfinite(ctcfg.phi) || throw(ArgumentError("phi must be finite"))
    isfinite(ctcfg.x_entryl) && isfinite(ctcfg.x_entryh) ||
        throw(ArgumentError("entry-cost support must be finite"))
    ctcfg.x_entryh > ctcfg.x_entryl ||
        throw(ArgumentError("x_entryh must exceed x_entryl"))

    nf   = ctcfg.rlnfirms
    wmax = ctcfg.wmax
    if V_init !== nothing
        V_init isa AbstractMatrix || throw(ArgumentError("V_init must be a matrix"))
        size(V_init) == (nf, wmax) || throw(ArgumentError(
            "V_init must have size $((nf, wmax)); got $(size(V_init))",
        ))
        all(isfinite, V_init) || throw(ArgumentError("V_init must be finite"))
    end
    if X_init !== nothing
        X_init isa AbstractMatrix || throw(ArgumentError("X_init must be a matrix"))
        size(X_init) == (nf, wmax) || throw(ArgumentError(
            "X_init must have size $((nf, wmax)); got $(size(X_init))",
        ))
        all(isfinite, X_init) && all(>=(0), X_init) ||
            throw(ArgumentError("X_init must be finite and nonnegative"))
    end
    binom = gen_binom_matrix(nf, ctcfg.kmax)

    mp = ModelParams(nf, wmax, ctcfg.M, fill(ctcfg.mc, nf),
                     ctcfg.income, ctcfg.alpha, ctcfg.beta, ctcfg.wstar,
                     ctcfg.state_scale, ctcfg.state_intercept)
    profit_mat = statprofs(mp, ctcfg.kmax)
    share_mat, sprice_mat, squant_mat = _market_summaries(mp, binom)

    # Initial guess: perpetuity of flow profit at ρ, clipped below by ϕ.
    V = V_init === nothing ?
        max.(profit_mat ./ ctcfg.rho, ctcfg.phi) :
        Matrix{Float64}(V_init)
    X = X_init === nothing ? fill(0.1, nf, wmax) : Matrix{Float64}(X_init)
    isexit  = falses(nf, wmax)
    isentry = zeros(wmax)
    eta     = zeros(wmax)
    _seed_inactive!(V, X, isexit, ctcfg, binom)

    diff = Inf
    iter_last = 0
    for iter in 1:maxiter
        V_prev = copy(V)
        X_prev = copy(X)
        exit_prev = copy(isexit)
        eta_prev = copy(eta)
        raw_residual = _hjb_sweep!(V, X, isexit, eta_prev, profit_mat, ctcfg, binom;
                                   V_prev = V_prev, X_prev = X_prev,
                                   damp = damp)
        _ct_entry_sweep!(isentry, eta, V, ctcfg, binom)
        isfinite(raw_residual) && all(isfinite, V) && all(isfinite, X) &&
            all(isfinite, eta) || error(
                "CT MPE iteration produced non-finite values at iteration $iter",
            )

        step_diff = max(maximum(abs.(V .- V_prev)), maximum(abs.(X .- X_prev)))
        eta_diff = maximum(abs.(eta .- eta_prev))
        policies_stable = isexit == exit_prev
        diff = max(raw_residual, eta_diff)
        iter_last = iter
        if verbose && (iter ≤ 5 || iter % 20 == 0)
            println("  iter $iter  step=$(round(step_diff, sigdigits=4))  " *
                    "HJB=$(round(raw_residual, sigdigits=4))  " *
                    "entry-rate=$(round(eta_diff, sigdigits=4))")
        end
        if raw_residual < tol && eta_diff < tol && policies_stable
            verbose && println("  Converged at iter $iter (max residual = $(round(diff, sigdigits=4)))")
            return _finalize(V, X, isexit, isentry, eta, profit_mat,
                             share_mat, sprice_mat, squant_mat,
                             ctcfg, iter, true, diff)
        end
    end
    verbose && println("  Did NOT converge in $maxiter iters (last Δ = $(round(diff, sigdigits=4)))")
    return _finalize(V, X, isexit, isentry, eta, profit_mat,
                     share_mat, sprice_mat, squant_mat,
                     ctcfg, iter_last, false, diff)
end

function _finalize(V, X, isexit, isentry, eta, profit, share, sprice, squant,
                   ctcfg, iter, converged, diff)
    h = @. ctcfg.a * X / (1 + ctcfg.a * X)
    return CTMPEResult(V, X, h, isexit, isentry, eta, profit,
                       share, sprice, squant, iter, converged, diff)
end

# ------------------------------------------------------------------
# Per-state HJB update
# ------------------------------------------------------------------
function _hjb_sweep!(V, X, isexit, eta, profit_mat, ctcfg, binom;
                     V_prev, X_prev, damp::Float64)
    nf = ctcfg.rlnfirms
    state_buf = zeros(Int, nf)
    raw_residual = 0.0
    for w in 1:ctcfg.wmax
        decode!(state_buf, w, binom, nf)
        for i in 1:nf
            state_buf[i] == 0 && continue

            # Exit is an instantaneous event.  If rivals exit at this state,
            # no positive-duration flow or jump can occur first; a continuing
            # firm moves directly to the post-exit state.  The simulator applies
            # the same simultaneous transition.
            exiting_rival = any(k -> k != i && state_buf[k] > 0 &&
                                     isexit[k, w], 1:nf)
            if exiting_rival
                post = copy(state_buf)
                @inbounds for k in 1:nf
                    if k != i && post[k] > 0 && isexit[k, w]
                        post[k] = 0
                    end
                end
                me_post = sort_and_track!(post, i)
                w_post = encode(post, binom, nf)
                continue_value = V_prev[me_post, w_post]
                if ctcfg.phi >= continue_value
                    V_upd = ctcfg.phi
                    isexit[i, w] = true
                else
                    V_upd = continue_value
                    isexit[i, w] = false
                end
                X_upd = 0.0
                V[i, w] = damp * V_prev[i, w] + (1 - damp) * V_upd
                X[i, w] = damp * X_prev[i, w] + (1 - damp) * X_upd
                raw_residual = max(raw_residual, abs(V_upd - V_prev[i, w]),
                                   abs(X_upd - X_prev[i, w]))
                continue
            end

            # Neighbor values for firm i:
            V_up_i   = _neighbor_V(state_buf, i, :own_up,   i, V_prev, ctcfg, binom)
            V_down_i = _neighbor_V(state_buf, i, :down,     i, V_prev, ctcfg, binom)
            V_stay_i = V_prev[i, w]

            ΔV_i = V_up_i - V_stay_i
            aΔV = ctcfg.a * ΔV_i
            x_new = aΔV > 1.0 ? (sqrt(aΔV) - 1.0) / ctcfg.a : 0.0
            h_i   = ctcfg.a * x_new / (1.0 + ctcfg.a * x_new)

            # Sum contributions from competitor jumps, global down, entry
            num = profit_mat[i, w] - x_new
            den = ctcfg.rho
            # firm i's own jump
            num += h_i * V_up_i
            den += h_i
            # other active firms' up jumps
            @inbounds for k in 1:nf
                k == i && continue
                state_buf[k] == 0 && continue
                isexit[k, w] && continue
                xk = X_prev[k, w]
                h_k = ctcfg.a * xk / (1.0 + ctcfg.a * xk)
                V_up_k = _neighbor_V(state_buf, k, :own_up, i, V_prev, ctcfg, binom)
                num += h_k * V_up_k
                den += h_k
            end
            # global depreciation
            num += ctcfg.lambda_d * V_down_i
            den += ctcfg.lambda_d
            # entry (if state has trailing 0 — entry event is applied to CURRENT ω)
            if state_buf[nf] == 0
                V_entry_i = _neighbor_V(state_buf, 0, :entry, i, V_prev, ctcfg, binom)
                num += eta[w] * V_entry_i
                den += eta[w]
            end

            V_hjb = num / den

            if ctcfg.phi ≥ V_hjb
                V_upd = ctcfg.phi
                X_upd = 0.0
                isexit[i, w] = true
            else
                V_upd = V_hjb
                X_upd = x_new
                isexit[i, w] = false
            end
            V[i, w] = damp * V_prev[i, w] + (1 - damp) * V_upd
            X[i, w] = damp * X_prev[i, w] + (1 - damp) * X_upd
            raw_residual = max(raw_residual, abs(V_upd - V_prev[i, w]),
                               abs(X_upd - X_prev[i, w]))
        end
    end
    return raw_residual
end

# Compute V_i at the state that results when the specified event fires.
#   event = :own_up   → actor's k increments by 1 (clamp to kmax)
#   event = :down     → ALL active firms' k decrement by 1 (clamp to 1)
#   event = :entry    → entrant fills trailing slot with entry_k
# `me` is the index whose value is queried (tracks across sort).
# `actor` is the acting firm (for :own_up; ignored for :down and :entry).
function _neighbor_V(state::Vector{Int}, actor::Int, event::Symbol,
                     me::Int, V, ctcfg, binom)
    nf = ctcfg.rlnfirms
    ns = copy(state)
    if event === :own_up
        ns[actor] = clamp(state[actor] + 1, 1, ctcfg.kmax)
    elseif event === :down
        @inbounds for j in 1:nf
            if ns[j] > 0
                ns[j] = max(ns[j] - 1, 1)
            end
        end
    elseif event === :entry
        ns[nf] = ctcfg.entry_k  # trailing slot (sorted) is the empty one
    else
        error("unknown event $event")
    end
    me_s = sort_and_track!(ns, me)
    w_post = encode(ns, binom, nf)
    return V[me_s, w_post]
end

# Entry rate sweep: for states with trailing 0, compute expected entrant V,
# map to entry probability, multiply by λ_E.
function _ct_entry_sweep!(isentry, eta, V, ctcfg, binom)
    nf   = ctcfg.rlnfirms
    span = ctcfg.x_entryh - ctcfg.x_entryl
    state_buf = zeros(Int, nf)
    for w in 1:ctcfg.wmax
        decode!(state_buf, w, binom, nf)
        if state_buf[nf] != 0
            isentry[w] = 0.0
            eta[w] = 0.0
            continue
        end
        ns = copy(state_buf)
        ns[nf] = ctcfg.entry_k
        me_final = sort_and_track!(ns, nf)
        w_full = encode(ns, binom, nf)
        V_ent = V[me_final, w_full]
        p_entry = clamp((V_ent - ctcfg.x_entryl) / span, 0.0, 1.0)
        isentry[w] = p_entry
        eta[w]     = ctcfg.lambda_E * p_entry
    end
end

# ------------------------------------------------------------------
# Seed inactive cells
# ------------------------------------------------------------------
function _seed_inactive!(V, X, isexit, ctcfg, binom)
    nf = ctcfg.rlnfirms
    state_buf = zeros(Int, nf)
    for w in 1:ctcfg.wmax
        decode!(state_buf, w, binom, nf)
        for i in 1:nf
            if state_buf[i] == 0
                V[i, w] = ctcfg.phi
                X[i, w] = 0.0
                isexit[i, w] = true
            end
        end
    end
end

# ------------------------------------------------------------------
# Market summaries (prices, shares, quantities) — same as PakesMcGuire
# ------------------------------------------------------------------
function _market_summaries(mp::ModelParams, binom::Matrix{Int})
    N = mp.rlnfirms
    wmax = mp.wmax
    share  = zeros(N, wmax)
    sprice = zeros(N, wmax)
    squant = zeros(N, wmax)
    state_buf = zeros(Int, N)
    w_vec     = zeros(Float64, N)
    for w in 1:wmax
        decode!(state_buf, w, binom, N)
        @inbounds for j in 1:N
            w_vec[j] = mp.state_scale * state_buf[j] + mp.state_intercept
        end
        p_star, σ_star, _ = solve_market(copy(w_vec), mp;
                                             active_mask = state_buf .> 0)
        for j in 1:N
            sprice[j, w] = p_star[j]
            share[j, w]  = σ_star[j]
            squant[j, w] = mp.M * σ_star[j]
        end
    end
    return share, sprice, squant
end

# ==============================================================================
# Event-time simulator (Gillespie algorithm)
# ==============================================================================
"""
    CTEventLog

Time-stamped log of state transitions. Each event has:
  - `times[k]`        absolute time of event k
  - `actor[k]`        acting rank before the event (0 for :down/:entry/:censor)
  - `actor_id[k]`     persistent firm identifier (0 for aggregate/censor events)
  - `event[k]`        :own_up | :down | :entry | :exit
  - `w_before[k]`     state index before event
  - `w_after[k]`      state index after event
  - `duration[k]`     τ_k, the waiting time that preceded this event
  - `flow_profit_firms[k,:]` is indexed by rank in `w_before[k]`;
    `firm_ids_before[k,:]` maps those rank columns to persistent IDs.
  - A final `:censor` row records exposure from the last event through `T_end`.
"""
struct CTEventLog
    times::Vector{Float64}
    actor::Vector{Int}
    actor_id::Vector{Int}
    event::Vector{Symbol}
    w_before::Vector{Int}
    w_after::Vector{Int}
    duration::Vector{Float64}
    flow_profit_firms::Matrix{Float64}  # (n_events × rlnfirms)  π_j(ω_before)·τ
    firm_ids_before::Matrix{Int}        # rank-to-persistent-ID map per row
    T_end::Float64
    start_state::Vector{Int}
end

"""
    simulate_ct(res, ctcfg; T_end=200.0, start_state=[10,10,10], rng,
                allow_nonconverged=false) -> CTEventLog

Gillespie-style event simulation from a solved CT MPE. Events:
  :own_up   firm `actor` transitions k → k+1 (investment success)
  :down     ALL active firms transition k → k−1 (global depreciation)
  :entry    entrant fills trailing slot with `entry_k`
  :exit     firm `actor` exits (k → 0); triggered deterministically when that
            firm's isexit flag is true at the current state (fired at τ=0).
"""
function simulate_ct(res::CTMPEResult, ctcfg::CTConfig;
                     T_end::Real = 200.0,
                     start_state::AbstractVector{<:Integer} = fill(10, ctcfg.rlnfirms),
                     rng::AbstractRNG = Random.default_rng(),
                     allow_nonconverged::Bool = false)
    nf = ctcfg.rlnfirms
    !res.converged && !allow_nonconverged &&
        throw(ArgumentError("refusing to simulate a non-converged CT solution; " *
                            "pass allow_nonconverged=true to override"))
    nf >= 1 || throw(ArgumentError("rlnfirms must be positive"))
    ctcfg.kmax >= 1 || throw(ArgumentError("kmax must be positive"))
    expected_wmax = num_states(nf, ctcfg.kmax)
    ctcfg.wmax == expected_wmax || throw(ArgumentError(
        "ctcfg.wmax=$(ctcfg.wmax) is inconsistent with state space $expected_wmax",
    ))
    isfinite(ctcfg.rho) && ctcfg.rho > 0 ||
        throw(ArgumentError("rho must be finite and positive"))
    isfinite(ctcfg.lambda_d) && ctcfg.lambda_d >= 0 ||
        throw(ArgumentError("lambda_d must be finite and nonnegative"))
    isfinite(ctcfg.lambda_E) && ctcfg.lambda_E >= 0 ||
        throw(ArgumentError("lambda_E must be finite and nonnegative"))
    isfinite(ctcfg.a) && ctcfg.a > 0 ||
        throw(ArgumentError("a must be finite and positive"))
    1 <= ctcfg.entry_k <= ctcfg.kmax ||
        throw(ArgumentError("entry_k must lie in 1:kmax"))
    for (name, field) in ((:v, res.v), (:x, res.x), (:h, res.h),
                          (:isexit, res.isexit), (:profit, res.profit))
        size(field) == (nf, ctcfg.wmax) || throw(ArgumentError(
            "result.$name has size $(size(field)); expected $((nf, ctcfg.wmax))",
        ))
    end
    length(res.isentry) == ctcfg.wmax ||
        throw(ArgumentError("result.isentry length must equal wmax"))
    length(res.eta) == ctcfg.wmax ||
        throw(ArgumentError("result.eta length must equal wmax"))
    isfinite(T_end) && T_end >= 0.0 ||
        throw(ArgumentError("T_end must be finite and nonnegative"))
    T_stop = Float64(T_end)
    length(start_state) == nf ||
        throw(ArgumentError("start_state length must equal rlnfirms"))
    all(k -> 0 <= k <= ctcfg.kmax, start_state) ||
        throw(ArgumentError("start_state entries must lie in 0:kmax"))
    all(isfinite, res.v) || throw(ArgumentError("result.v must be finite"))
    all(isfinite, res.x) && all(>=(0), res.x) ||
        throw(ArgumentError("result.x must be finite and nonnegative"))
    all(isfinite, res.h) && all(>=(0), res.h) ||
        throw(ArgumentError("result.h must be finite and nonnegative"))
    all(isfinite, res.profit) || throw(ArgumentError("result.profit must be finite"))
    all(x -> isfinite(x) && 0 <= x <= 1, res.isentry) ||
        throw(ArgumentError("result.isentry must lie in [0,1]"))
    all(x -> isfinite(x) && x >= 0, res.eta) ||
        throw(ArgumentError("result.eta must be finite and nonnegative"))
    all(isapprox.(res.eta, ctcfg.lambda_E .* res.isentry;
                  atol = 1e-10, rtol = 1e-8)) || throw(ArgumentError(
        "result.eta must equal lambda_E * result.isentry",
    ))
    binom = gen_binom_matrix(nf, ctcfg.kmax)

    initial_perm = sortperm(start_state; rev = true, alg = Base.Sort.MergeSort)
    state = Int.(start_state[initial_perm])
    firm_ids = [state[r] > 0 ? initial_perm[r] : 0 for r in 1:nf]
    next_firm_id = nf + 1
    t = 0.0

    times      = Float64[]
    actor_log  = Int[]
    actor_id_log = Int[]
    event_log  = Symbol[]
    w_before   = Int[]
    w_after    = Int[]
    dur_log    = Float64[]
    flow_rows  = Vector{Vector{Float64}}()
    id_rows    = Vector{Vector{Int}}()

    safety = 0
    while t < T_stop
        safety += 1
        safety > 10_000_000 && error("simulate_ct: safety cap hit")

        w = encode(state, binom, nf)

        # 0. Apply all date-state deterministic exits simultaneously.  Ranks
        # and persistent IDs are captured before sorting the post-exit state.
        exit_ranks = [j for j in 1:nf if state[j] > 0 && res.isexit[j, w]]
        if !isempty(exit_ranks)
            ids_before = copy(firm_ids)
            exit_ids = firm_ids[exit_ranks]
            @inbounds for j in exit_ranks
                state[j] = 0
                firm_ids[j] = 0
            end
            perm = sortperm(state; rev = true, alg = Base.Sort.MergeSort)
            state = state[perm]
            firm_ids = firm_ids[perm]
            w_new = encode(state, binom, nf)
            @inbounds for q in eachindex(exit_ranks)
                push!(times, t)
                push!(actor_log, exit_ranks[q])
                push!(actor_id_log, exit_ids[q])
                push!(event_log, :exit)
                push!(w_before, w)
                push!(w_after, w_new)
                push!(dur_log, 0.0)
                push!(flow_rows, zeros(Float64, nf))
                push!(id_rows, copy(ids_before))
            end
            continue
        end

        # 1. Build event-rate list.
        rates  = Float64[]
        actors = Int[]
        evs    = Symbol[]

        # Own-up jumps for each active firm (no exit, since exits fired above).
        @inbounds for j in 1:nf
            if state[j] > 0
                # A positive hazard at kmax would generate a self-loop event.
                # Correct solutions set it to zero; excluding it here also
                # makes hand-supplied policies safe for exposure accounting.
                if state[j] < ctcfg.kmax && res.h[j, w] > 0.0
                    push!(rates, res.h[j, w]); push!(actors, j); push!(evs, :own_up)
                end
            end
        end
        # Global down — only meaningful if at least one active firm > 1.
        if any(k -> k > 1, state)
            push!(rates, ctcfg.lambda_d); push!(actors, 0); push!(evs, :down)
        end
        # Entry.
        if state[nf] == 0 && res.eta[w] > 0
            push!(rates, res.eta[w]); push!(actors, 0); push!(evs, :entry)
        end

        Λ = sum(rates)
        if Λ <= 0.0
            # Absorbing state: retain the final exposure through T_end.
            remaining = T_stop - t
            if remaining > 0.0
                flow = [state[j] > 0 ? res.profit[j, w] * remaining : 0.0
                        for j in 1:nf]
                push!(times, T_stop); push!(actor_log, 0); push!(actor_id_log, 0)
                push!(event_log, :censor); push!(w_before, w); push!(w_after, w)
                push!(dur_log, remaining); push!(flow_rows, flow)
                push!(id_rows, copy(firm_ids))
            end
            break
        end
        τ = randexp(rng) / Λ
        if t + τ > T_stop
            remaining = T_stop - t
            if remaining > 0.0
                flow = [state[j] > 0 ? res.profit[j, w] * remaining : 0.0
                        for j in 1:nf]
                push!(times, T_stop); push!(actor_log, 0); push!(actor_id_log, 0)
                push!(event_log, :censor); push!(w_before, w); push!(w_after, w)
                push!(dur_log, remaining); push!(flow_rows, flow)
                push!(id_rows, copy(firm_ids))
            end
            break
        end

        # 2. Draw event.
        u = rand(rng) * Λ
        csum = 0.0
        chosen = 1
        @inbounds for k in eachindex(rates)
            csum += rates[k]
            if u <= csum
                chosen = k
                break
            end
        end
        ev = evs[chosen]
        act = actors[chosen]
        acting_id = act > 0 ? firm_ids[act] : 0
        ids_before = copy(firm_ids)

        # 3. Record flow profit over duration τ (before state changes).
        flow = zeros(Float64, nf)
        @inbounds for j in 1:nf
            if state[j] > 0
                flow[j] = res.profit[j, w] * τ
            end
        end

        # 4. Apply event.
        t += τ
        if ev === :own_up
            state[act] = clamp(state[act] + 1, 1, ctcfg.kmax)
        elseif ev === :down
            @inbounds for j in 1:nf
                if state[j] > 0
                    state[j] = max(state[j] - 1, 1)
                end
            end
        elseif ev === :entry
            state[nf] = ctcfg.entry_k
            firm_ids[nf] = next_firm_id
            acting_id = next_firm_id
            next_firm_id += 1
        end
        perm = sortperm(state; rev = true, alg = Base.Sort.MergeSort)
        state = state[perm]
        firm_ids = firm_ids[perm]
        w_new = encode(state, binom, nf)

        push!(times, t); push!(actor_log, act); push!(actor_id_log, acting_id)
        push!(event_log, ev)
        push!(w_before, w); push!(w_after, w_new); push!(dur_log, τ)
        push!(flow_rows, flow)
        push!(id_rows, ids_before)
    end

    n = length(times)
    flow_mat = Matrix{Float64}(undef, n, nf)
    id_mat = Matrix{Int}(undef, n, nf)
    for k in 1:n
        flow_mat[k, :] .= flow_rows[k]
        id_mat[k, :] .= id_rows[k]
    end
    return CTEventLog(times, actor_log, actor_id_log, event_log, w_before, w_after,
                      dur_log, flow_mat, id_mat, T_stop, Int.(start_state))
end

# Local aliases for BBLStateSpace in-place helpers.
const decode!        = BBLStateSpace.decode!
const rescale!       = BBLStateSpace.rescale!
const sort_and_track! = BBLStateSpace.sort_and_track!

end # module
