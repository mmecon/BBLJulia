module BertrandProfitProc

using LinearAlgebra
using Statistics
using StaticArrays
using ForwardDiff
using ..BBLTypes
using ..BBLStateSpace

export statprofs, solve_market

# ======================================================================
# 1. Helper Functions
# ======================================================================

@inline function eg(w, p::ModelParams)
    term = @. (p.wstar - w)^4 / (5 * p.wstar)^3
    return @. exp(p.betain * (p.wstar - term))
end

# Logit shares.  Work in log utility and include the outside option in a
# log-sum-exp denominator.  The direct `exp(quality) * (income-price)^alpha`
# implementation overflowed for perfectly admissible empirical state scales.
function calculate_shares(p_vec::SVector{N, T}, w::SVector{N, Float64}, p::ModelParams,
                          demand_shock::SVector{N, Float64} = zeros(SVector{N, Float64})) where {N, T}
    term = @. (p.wstar - w)^4 / (5 * p.wstar)^3
    log_quality = @. p.betain * (p.wstar - term)
    price_gap = max.(p.income .- p_vec, 1e-12)
    log_util = log_quality .+ demand_shock .+ p.alphain .* log.(price_gap)
    shift = max(zero(eltype(log_util)), maximum(log_util))
    scaled = exp.(log_util .- shift)
    denom = exp(-shift) + sum(scaled)
    return scaled ./ denom
end

function _validate_model_params(p::ModelParams, n::Int)
    n >= 1 || throw(ArgumentError("market dimension must be positive"))
    p.rlnfirms == n || throw(ArgumentError(
        "model rlnfirms ($(p.rlnfirms)) must match market dimension ($n)",
    ))
    length(p.estmc) == n || throw(ArgumentError(
        "estmc length ($(length(p.estmc))) must match market dimension ($n)",
    ))
    isfinite(p.M) && p.M > 0 || throw(ArgumentError("market size M must be finite and positive"))
    isfinite(p.income) || throw(ArgumentError("income must be finite"))
    isfinite(p.alphain) && p.alphain > 0 || throw(ArgumentError("alphain must be finite and positive"))
    isfinite(p.betain) || throw(ArgumentError("betain must be finite"))
    isfinite(p.wstar) && p.wstar > 0 || throw(ArgumentError("wstar must be finite and positive"))
    isfinite(p.state_scale) && p.state_scale > 0 ||
        throw(ArgumentError("state_scale must be finite and positive"))
    isfinite(p.state_intercept) || throw(ArgumentError("state_intercept must be finite"))
    all(isfinite, p.estmc) || throw(ArgumentError("marginal costs must be finite"))
    all(p.estmc .< p.income) ||
        throw(ArgumentError("each marginal cost must be strictly below income"))
    return p
end

# ======================================================================
# 2. Bertrand–Nash FOCs
# ======================================================================

function foc_system(p_vec::SVector{N, T}, w::SVector{N, Float64}, p::ModelParams,
                    estmc::SVector{N, Float64},
                    demand_shock::SVector{N, Float64} = zeros(SVector{N, Float64})) where {N, T}
    σ = calculate_shares(p_vec, w, p, demand_shock)
    
    # diffY
    diffY = p.income .- p_vec
    diffY = max.(diffY, 1e-6)

    dlnu_dp = .-p.alphain ./ diffY
    
    # GAUSS funk divides the profit FOC by the product's share. Keep that
    # normalization so a tiny share cannot make an arbitrary price pass the
    # absolute convergence tolerance.
    residuals = map(1:N) do i
        1 + (p_vec[i] - estmc[i]) * (1 - σ[i]) * dlnu_dp[i]
    end

    return SVector{N, T}(residuals)
end

# ======================================================================
# 3. Newton Solver
# ======================================================================

function solve_equilibrium(w::SVector{N, Float64}, p::ModelParams,
                           estmc::SVector{N, Float64}, ::Val{N};
                           demand_shock::SVector{N, Float64} = zeros(SVector{N, Float64}),
                           strict::Bool = true) where {N}
    _validate_model_params(p, N)
    all(isfinite, w) || throw(ArgumentError("product states/qualities must be finite"))
    all(isfinite, estmc) || throw(ArgumentError("marginal costs must be finite"))
    all(estmc .< p.income) || throw(ArgumentError("each marginal cost must be below income"))

    # Start strictly inside the economically meaningful interval.  The old
    # hard-coded value 4.0 could start outside the domain after a primitive
    # override and then enter the flat branch of `soft_util`.
    lo = estmc .+ 1e-8
    hi = fill(p.income - 1e-8, N)
    all(lo .< hi) || throw(ArgumentError(
        "each marginal cost must leave a nonempty price interval below income",
    ))
    p_curr = SVector{N, Float64}((lo .+ hi) ./ 2)
    tol = 1e-8
    maxiter = 50
    foc_wrapper = pp -> foc_system(pp, w, p, estmc, demand_shock)

    for _ in 1:maxiter
        f_val = foc_system(p_curr, w, p, estmc, demand_shock)
        if maximum(abs.(f_val)) < tol
            return p_curr
        end

        # Capture w and estmc in closure
        J = ForwardDiff.jacobian(foc_wrapper, p_curr)
        
        try
            step = J \ f_val

            # Backtrack until the FOC residual falls and prices remain in the
            # domain.  This is cheap for the small markets used by BBL and
            # prevents a Newton step from crossing price = income.
            base_norm = maximum(abs.(f_val))
            accepted = false
            step_scale = 1.0
            for _ in 1:20
                candidate = clamp.(p_curr - step_scale * step, lo, hi)
                candidate_s = SVector{N, Float64}(candidate)
                cand_norm = maximum(abs.(foc_system(candidate_s, w, p, estmc,
                                                     demand_shock)))
                if isfinite(cand_norm) && cand_norm < base_norm
                    p_curr = candidate_s
                    accepted = true
                    break
                end
                step_scale *= 0.5
            end
            if !accepted
                strict && error("Bertrand line search failed (FOC residual=$base_norm)")
                return p_curr
            end
        catch err
            strict && rethrow(err)
            @warn "Bertrand solve failed; returning current price vector." exception=(err, catch_backtrace())
            return p_curr
        end
    end

    residual = maximum(abs.(foc_system(p_curr, w, p, estmc, demand_shock)))
    strict && error("Bertrand solver did not converge in $maxiter iterations " *
                    "(FOC residual=$residual)")
    return p_curr
end

# ======================================================================
# 4. Main Interface
# ======================================================================

"""Static profits; `:gauss` retains the reference zero-state products in demand.
The default `:extended` convention treats zero states as absent products."""
function statprofs(p::ModelParams, kmax::Int; verbose::Bool = false,
                   replication_mode::Symbol = :extended)
    replication_mode in (:gauss, :extended) ||
        throw(ArgumentError("replication_mode must be :gauss or :extended"))
    kmax >= 1 || throw(ArgumentError("kmax must be positive"))
    _validate_model_params(p, p.rlnfirms)
    expected = BBLStateSpace.num_states(p.rlnfirms, kmax)
    p.wmax == expected || throw(ArgumentError(
        "p.wmax=$(p.wmax) is inconsistent with rlnfirms=$(p.rlnfirms), kmax=$kmax (expected $expected)",
    ))
    # Dispatch on Val(N) to allow optimized SVector usage
    _statprofs_inner(p, kmax, Val(p.rlnfirms), verbose, replication_mode)
end

function _statprofs_inner(p::ModelParams, kmax::Int, ::Val{N}, verbose::Bool,
                          replication_mode::Symbol) where N
    binom = BBLStateSpace.gen_binom_matrix(N, kmax)
    wmax = BBLStateSpace.num_states(N, kmax)
    profit_mat = zeros(Float64, N, wmax)

    verbose && println("Calculating static Bertrand profits...")

    # Per-thread buffers to avoid allocations in the state decode/rescale steps
    nthreads = Threads.maxthreadid()
    state_bufs = [zeros(Int, N) for _ in 1:nthreads]
    w_bufs = [zeros(Float64, N) for _ in 1:nthreads]

    Threads.@threads for i in 1:wmax
        tid = Threads.threadid()
        raw_state = state_bufs[tid]
        w_vals = w_bufs[tid]

        BBLStateSpace.decode!(raw_state, i, binom, N)
        @inbounds for j in 1:N
            w_vals[j] = p.state_scale * raw_state[j] + p.state_intercept
        end
        
        active_mask = replication_mode === :gauss ? trues(N) : raw_state .> 0
        _, _, prof_vec = solve_market(copy(w_vals), p; active_mask = active_mask)
        profit_mat[:, i] .= prof_vec
    end

    return profit_mat
end

"""
    solve_market(w, p; active_mask=trues(length(w)), demand_shock=zeros(length(w)))

Solve the static Bertrand market for active products only.  Returned price,
share, and profit vectors retain the original slot layout; inactive slots are
exactly zero.  Passing an explicit mask is essential for encoded BBL states,
where `k == 0` denotes an empty slot rather than a very-low-quality product.
"""
function solve_market(w::AbstractVector{<:Real}, p::ModelParams;
                      active_mask::AbstractVector{Bool} = trues(length(w)),
                      demand_shock::AbstractVector{<:Real} = zeros(length(w)),
                      strict::Bool = true)
    N = length(w)
    _validate_model_params(p, N)
    all(isfinite, w) || throw(ArgumentError("product states/qualities must be finite"))
    length(active_mask) == N ||
        throw(ArgumentError("active_mask length must match w length"))
    length(demand_shock) == N ||
        throw(ArgumentError("demand_shock length must match w length"))
    all(isfinite, demand_shock) || throw(ArgumentError("demand shocks must be finite"))

    prices = zeros(Float64, N)
    shares = zeros(Float64, N)
    profits = zeros(Float64, N)
    active = findall(active_mask)
    isempty(active) && return prices, shares, profits

    na = length(active)
    w_active = SVector{na, Float64}(Float64.(w[active]))
    mc_active_vec = p.estmc[active]
    mc_active = SVector{na, Float64}(mc_active_vec)
    shock_active = SVector{na, Float64}(Float64.(demand_shock[active]))
    p_active = ModelParams(na, 1, p.M, mc_active_vec, p.income,
                           p.alphain, p.betain, p.wstar,
                           p.state_scale, p.state_intercept)
    p_star = solve_equilibrium(w_active, p_active, mc_active, Val(na);
                               demand_shock = shock_active, strict = strict)
    σ_star = calculate_shares(p_star, w_active, p_active, shock_active)
    prof_vec = p.M .* (p_star .- mc_active) .* σ_star

    @inbounds for (local_idx, original_idx) in enumerate(active)
        prices[original_idx] = p_star[local_idx]
        shares[original_idx] = σ_star[local_idx]
        profits[original_idx] = prof_vec[local_idx]
    end
    return prices, shares, profits
end

end # module BertrandProfitProc
