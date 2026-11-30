module PakesMcGuire

# ==============================================================================
# Pakes–McGuire (1994) MPE solver for the Ericson–Pakes / BBL dynamic oligopoly.
#
# Primitives:
#   - N = cfg.rlnfirms firms, per-firm capital k ∈ {0,...,kmax}, k=0 means empty.
#   - Industry state ω = sorted-desc N-vector of k's, encoded to linear index 1..wmax.
#   - Static: Bertrand–Nash logit oligopoly (statprofs from BertrandProfitProc).
#   - Investment success:  p(x) = a·x / (1 + a·x).
#   - Global shock: S ~ Bernoulli(δ) each period; active firm k' = clamp(k + u - S, 1, kmax).
#   - Exit: scrap value ϕ. Firm exits if continuation ≤ ϕ.
#   - Entry: at most one entrant per period, placed in trailing empty slot.
#     Entry cost ξ ~ Uniform[x_entryl, x_entryh]; entrant starts at entry_k - S.
#
# Timing (matches run_bbl_equil.jl so the solver output is drop-in for LoadEquil):
#   1) Observe ω.
#   2) Incumbents choose investment/exit from the original state and exits are
#      applied. A potential entrant observes the resulting vacancy state and
#      decides using beta*E[V_e(omega_{t+1})]. Thus exits can create entry.
#   3) Static profit π(i, ω) is realized for continuing incumbents.
#   4) Shocks S and u_j fire; incumbents and a successful entrant transition.
#   5) Next period begins.
#
# Iteration: Gauss–Seidel on V, X, isexit, isentry with linear damping.
# ==============================================================================

using ..BBLTypes
using ..BBLStateSpace
using ..BertrandProfitProc

export MPEResult, solve_mpe

"""
    MPEResult

Fields mirror `LoadEquil.EquilibriumData` where meaningful so downstream code
can consume a computed MPE in the same way as the loaded Gauss binaries.
"""
struct MPEResult
    v::Matrix{Float64}          # (nf × wmax)
    x::Matrix{Float64}          # (nf × wmax)
    p_success::Matrix{Float64}  # (nf × wmax)   p = ax/(1+ax)
    isexit::Matrix{Bool}        # (nf × wmax)
    isentry::Vector{Float64}    # (wmax,)  defined on states with trailing 0
    profit::Matrix{Float64}     # (nf × wmax)
    share::Matrix{Float64}      # (nf × wmax)
    sprice::Matrix{Float64}     # (nf × wmax)
    squant::Matrix{Float64}     # (nf × wmax)
    iter::Int
    converged::Bool
    max_diff::Float64
end

# ------------------------------------------------------------------
# Public entry point
# ------------------------------------------------------------------
"""
    solve_mpe(cfg; tol=1e-4, maxiter=500, damp=0.3, verbose=true)

Iterate to the MPE. `damp ∈ [0,1)` is a convex-combination smoothing on V and X
(new = (1-damp)·update + damp·old). `damp=0` is pure Gauss–Seidel.
"""
function solve_mpe(cfg;
                   tol::Float64   = 1e-4,
                   maxiter::Int   = 500,
                   damp::Float64  = 0.3,
                   verbose::Bool  = true,
                   V_init         = nothing,
                   X_init         = nothing)

    0.0 <= damp < 1.0 || throw(ArgumentError("damp must satisfy 0 <= damp < 1"))
    tol > 0.0 || throw(ArgumentError("tol must be positive"))
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    cfg.rlnfirms >= 1 || throw(ArgumentError("rlnfirms must be positive"))
    cfg.kmax >= 1 || throw(ArgumentError("kmax must be positive"))
    1 <= cfg.entry_k <= cfg.kmax || throw(ArgumentError("entry_k must lie in 1:kmax"))
    expected_wmax = num_states(cfg.rlnfirms, cfg.kmax)
    cfg.wmax == expected_wmax || throw(ArgumentError(
        "cfg.wmax=$(cfg.wmax) is inconsistent with the state space $expected_wmax",
    ))
    0.0 < cfg.betad < 1.0 || throw(ArgumentError("betad must lie in (0,1)"))
    0.0 <= cfg.delta <= 1.0 || throw(ArgumentError("delta must lie in [0,1]"))
    isfinite(cfg.a) && cfg.a > 0.0 ||
        throw(ArgumentError("a must be finite and positive"))
    isfinite(cfg.phi) || throw(ArgumentError("phi must be finite"))
    isfinite(cfg.x_entryl) && isfinite(cfg.x_entryh) ||
        throw(ArgumentError("entry-cost support must be finite"))
    cfg.x_entryh > cfg.x_entryl ||
        throw(ArgumentError("x_entryh must exceed x_entryl"))

    nf   = cfg.rlnfirms
    wmax = cfg.wmax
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
    binom = gen_binom_matrix(nf, cfg.kmax)

    # Static Bertrand–Nash profit and market summaries.
    mp = ModelParams(nf, wmax, cfg.M, fill(cfg.mc, nf),
                     cfg.income, cfg.alpha, cfg.beta, cfg.wstar,
                     cfg.state_scale, cfg.state_intercept)
    profit_mat = statprofs(mp, cfg.kmax)
    share_mat, sprice_mat, squant_mat = _market_summaries(mp, binom)

    # State.
    V = V_init === nothing ?
        max.(profit_mat ./ (1.0 - cfg.betad), cfg.phi) :
        Matrix{Float64}(V_init)
    X = X_init === nothing ? fill(0.1, nf, wmax) : Matrix{Float64}(X_init)
    isexit  = falses(nf, wmax)
    isentry = zeros(wmax)
    _seed_inactive!(V, X, isexit, cfg, binom)

    diff = Inf
    iter_last = 0
    for iter in 1:maxiter
        V_prev = copy(V)
        X_prev = copy(X)
        exit_prev = copy(isexit)
        entry_prev = copy(isentry)
        raw_residual = _bellman_sweep!(V, X, isexit, entry_prev, profit_mat, cfg, binom;
                                       V_prev = V_prev, X_prev = X_prev,
                                       damp = damp)
        _entry_sweep!(isentry, V, X, isexit, cfg, binom)
        isfinite(raw_residual) && all(isfinite, V) && all(isfinite, X) &&
            all(isfinite, isentry) || error(
                "DT MPE iteration produced non-finite values at iteration $iter",
            )

        step_diff = max(maximum(abs.(V .- V_prev)), maximum(abs.(X .- X_prev)))
        entry_diff = maximum(abs.(isentry .- entry_prev))
        policies_stable = isexit == exit_prev
        diff = max(raw_residual, entry_diff)
        iter_last = iter
        if verbose && (iter ≤ 5 || iter % 20 == 0)
            println("  iter $iter  step=$(round(step_diff, sigdigits=4))  " *
                    "Bellman=$(round(raw_residual, sigdigits=4))  " *
                    "entry=$(round(entry_diff, sigdigits=4))")
        end
        if raw_residual < tol && entry_diff < tol && policies_stable
            diff = max(raw_residual, entry_diff)
            verbose && println("  Converged at iter $iter (max residual = $(round(diff, sigdigits=4)))")
            return _finalize(V, X, isexit, isentry, profit_mat,
                             share_mat, sprice_mat, squant_mat, cfg, iter, true, diff)
        end
    end
    verbose && println("  Did NOT converge in $maxiter iters (last Δ = $(round(diff, sigdigits=4)))")
    return _finalize(V, X, isexit, isentry, profit_mat,
                     share_mat, sprice_mat, squant_mat, cfg, iter_last, false, diff)
end

function _finalize(V, X, isexit, isentry, profit, share, sprice, squant,
                   cfg, iter, converged, diff)
    p = @. cfg.a * X / (1.0 + cfg.a * X)
    return MPEResult(V, X, p, isexit, isentry, profit, share, sprice, squant,
                     iter, converged, diff)
end

# ------------------------------------------------------------------
# Per-state Bellman update
# ------------------------------------------------------------------
function _bellman_sweep!(V, X, isexit, isentry, profit_mat, cfg, binom;
                         V_prev, X_prev, damp::Float64)
    nf = cfg.rlnfirms
    state_buf = zeros(Int, nf)
    raw_residual = 0.0
    for w in 1:cfg.wmax
        decode!(state_buf, w, binom, nf)
        for i in 1:nf
            state_buf[i] == 0 && continue
            EV_up, EV_nop = _conditional_ev(i, state_buf, w, V_prev, X_prev,
                                            isexit, isentry, cfg, binom)
            ΔV = EV_up - EV_nop
            aβΔV = cfg.a * cfg.betad * ΔV
            x_new = aβΔV > 1.0 ? (sqrt(aβΔV) - 1.0) / cfg.a : 0.0
            p_x   = cfg.a * x_new / (1.0 + cfg.a * x_new)
            EV_opt = p_x * EV_up + (1.0 - p_x) * EV_nop
            stay_value = profit_mat[i, w] + cfg.betad * EV_opt - x_new
            if cfg.phi ≥ stay_value
                V_upd = cfg.phi
                X_upd = 0.0
                isexit[i, w] = true
            else
                V_upd = stay_value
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

# Returns (EV | u_i=1), (EV | u_i=0) for firm i at state `state` (full decoded
# N-vector). Enumerates global shock S and other active-non-exiting firms'
# up-shocks. `X` is lagged while `isexit` is updated in Gauss-Seidel order;
# the latter avoids the two-cycle generated by synchronous exit best responses.
function _conditional_ev(i::Int, state::Vector{Int}, w::Int,
                         V, X, isexit, isentry, cfg, binom)
    nf = cfg.rlnfirms

    # Stochastic other firms (active and not exiting)
    other_idx = Int[]
    other_p   = Float64[]
    @inbounds for j in 1:nf
        j == i && continue
        if state[j] > 0 && !isexit[j, w]
            push!(other_idx, j)
            xj = X[j, w]
            push!(other_p, cfg.a * xj / (1.0 + cfg.a * xj))
        end
    end
    m = length(other_idx)
    nbranches = 1 << m

    ev_up  = 0.0
    ev_nop = 0.0
    next_k = zeros(Int, nf)
    # Official Gauss timing evaluates entry after incumbent exits.  Therefore
    # a full current state can still generate an entry opportunity when a
    # rival exits.  The focal firm is evaluated conditional on staying.
    post_exit = copy(state)
    @inbounds for j in 1:nf
        if j != i && post_exit[j] > 0 && isexit[j, w]
            post_exit[j] = 0
        end
    end
    sort!(post_exit; rev = true, alg = Base.Sort.MergeSort)
    w_post_exit = encode(post_exit, binom, nf)
    p_entry_now = post_exit[nf] == 0 ? isentry[w_post_exit] : 0.0

    for S in 0:1
        p_S = S == 1 ? cfg.delta : (1.0 - cfg.delta)
        for mask in 0:(nbranches - 1)
            prob_br = 1.0
            @inbounds for j in 1:nf
                next_k[j] = 0
            end
            # Fill stochastic others
            @inbounds for idx in 1:m
                j = other_idx[idx]
                u_j = (mask >> (idx - 1)) & 1
                prob_br *= u_j == 1 ? other_p[idx] : (1.0 - other_p[idx])
                nxt = state[j] + u_j - S
                next_k[j] = clamp(nxt, 1, cfg.kmax)
            end
            # u_i = 1
            next_k[i] = clamp(state[i] + 1 - S, 1, cfg.kmax)
            ev_up  += p_S * prob_br * _terminal_value(next_k, i, V, p_entry_now,
                                                       cfg, binom, S)
            # u_i = 0
            next_k[i] = clamp(state[i] + 0 - S, 1, cfg.kmax)
            ev_nop += p_S * prob_br * _terminal_value(next_k, i, V, p_entry_now,
                                                       cfg, binom, S)
        end
    end
    return ev_up, ev_nop
end

# Evaluate V at (sorted next state, firm i's new rank), integrating over the
# entry event if the trailing slot is empty. `S` is passed for the entrant's
# starting state entry_k - S.
function _terminal_value(next_k::Vector{Int}, me::Int,
                         V, p_entry::Float64, cfg, binom, S::Int)
    nf = cfg.rlnfirms
    ns = copy(next_k)
    me_s = sort_and_track!(ns, me)
    w_post = encode(ns, binom, nf)
    if ns[nf] == 0 && p_entry > 0.0
        v_no = V[me_s, w_post]
        kE = max(cfg.entry_k - S, 1)
        ns2 = copy(ns)
        ns2[nf] = kE
        me_final = sort_and_track!(ns2, me_s)
        w_with = encode(ns2, binom, nf)
        v_with = V[me_final, w_with]
        return p_entry * v_with + (1 - p_entry) * v_no
    else
        return V[me_s, w_post]
    end
end

# ------------------------------------------------------------------
# Entry update
# ------------------------------------------------------------------
# For each post-exit date-t state with a vacancy, compute the entrant's expected
# date-(t+1) incumbent value conditional on entry. The expectation integrates
# the common shock and survivor investment successes. BBL eq. (8) compares the
# date-t entry cost with beta * E[V_e(s_{t+1}) | entry].
function _entry_sweep!(isentry, V, X, isexit, cfg, binom)
    nf = cfg.rlnfirms
    span = cfg.x_entryh - cfg.x_entryl
    state_buf = zeros(Int, nf)
    for w in 1:cfg.wmax
        decode!(state_buf, w, binom, nf)
        if state_buf[nf] != 0
            isentry[w] = 0.0
            continue
        end
        EV_ent = _entrant_continuation(state_buf, w, V, X, cfg, binom)
        entry_value = cfg.betad * EV_ent
        isentry[w] = clamp((entry_value - cfg.x_entryl) / span, 0.0, 1.0)
    end
end

function _entrant_continuation(state::Vector{Int}, w::Int,
                               V, X, cfg, binom)
    nf = cfg.rlnfirms
    incumbent_idx = Int[]
    incumbent_p = Float64[]
    @inbounds for j in 1:(nf - 1)
        # `state` is already the post-exit opportunity state. Applying the
        # exit policy again here would create a spurious second exit round.
        if state[j] > 0
            push!(incumbent_idx, j)
            xj = max(X[j, w], 0.0)
            push!(incumbent_p, cfg.a * xj / (1.0 + cfg.a * xj))
        end
    end

    m = length(incumbent_idx)
    nbranches = 1 << m
    next_k = zeros(Int, nf)
    EV_ent = 0.0
    for S in 0:1
        p_S = S == 1 ? cfg.delta : (1.0 - cfg.delta)
        for mask in 0:(nbranches - 1)
            fill!(next_k, 0)
            prob = p_S
            @inbounds for idx in 1:m
                j = incumbent_idx[idx]
                up = (mask >> (idx - 1)) & 1
                pj = incumbent_p[idx]
                prob *= up == 1 ? pj : (1.0 - pj)
                next_k[j] = clamp(state[j] + up - S, 1, cfg.kmax)
            end
            next_k[nf] = clamp(cfg.entry_k - S, 1, cfg.kmax)
            entrant_rank = sort_and_track!(next_k, nf)
            w_next = encode(next_k, binom, nf)
            EV_ent += prob * V[entrant_rank, w_next]
        end
    end
    return EV_ent
end

# ------------------------------------------------------------------
# Inactive-cell seeding and market summaries
# ------------------------------------------------------------------
function _seed_inactive!(V, X, isexit, cfg, binom)
    nf = cfg.rlnfirms
    state_buf = zeros(Int, nf)
    for w in 1:cfg.wmax
        decode!(state_buf, w, binom, nf)
        for i in 1:nf
            if state_buf[i] == 0
                V[i, w] = cfg.phi
                X[i, w] = 0.0
                isexit[i, w] = true
            end
        end
    end
end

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

# BBLStateSpace's decode!/rescale!/sort_and_track! are package-private.
# Re-export local bindings so the functions above can call them directly.
const decode!        = BBLStateSpace.decode!
const rescale!       = BBLStateSpace.rescale!
const sort_and_track! = BBLStateSpace.sort_and_track!

end # module
