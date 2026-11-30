module GmOpt

using LinearAlgebra
import Optim
using ..BBLTypes

export InvestmentTransitionDiagnostics, estimate_investment_params_optim

struct InvestmentTransitionDiagnostics
    likelihood::Symbol
    converged::Bool
    n_groups::Int
    n_rows::Int
    objective::Float64
end

@inline function _logistic(x::Real)
    if x >= 0
        return 1.0 / (1.0 + exp(-x))
    end
    ex = exp(x)
    return ex / (1.0 + ex)
end

@inline function _transition_parameters(raw)
    return exp(raw[1]), _logistic(raw[2])
end

function _composite_neg_log_likelihood(raw,
                                       invmat::AbstractMatrix{<:Real},
                                       kmax::Int)
    a, delta = _transition_parameters(raw)
    nll = 0.0
    used = 0
    @inbounds for i in axes(invmat, 1)
        change_raw = invmat[i, 1]
        change_raw in (-1.0, 0.0, 1.0) || continue
        investment = max(Float64(invmat[i, 2]), 0.0)
        k_now = Float64(invmat[i, 3])
        k_now > 0.0 || continue
        change = round(Int, change_raw)

        ax = a * investment
        p_success = ax / (1.0 + ax)
        p_up = p_success * (1.0 - delta)
        p_down = (1.0 - p_success) * delta
        p_same = (1.0 - p_success) * (1.0 - delta) + p_success * delta

        likelihood = change == 1 ? p_up : change == -1 ? p_down : p_same
        if change == 0 && k_now >= kmax
            likelihood += p_up
        elseif change == 0 && k_now <= 1.0
            likelihood += p_down
        end
        nll -= log(max(likelihood, eps(Float64)))
        used += 1
    end
    return nll, used
end

function _period_groups(period_ids::AbstractVector)
    order = Any[]
    groups = Dict{Any, Vector{Int}}()
    for (i, period) in pairs(period_ids)
        if !haskey(groups, period)
            groups[period] = Int[]
            push!(order, period)
        end
        push!(groups[period], i)
    end
    return [groups[period] for period in order]
end

"""
Joint period likelihood for the common outside shock in the BBL transition
law. Conditional on no outside decline, observed changes can only be 0 or +1;
conditional on a decline, they can only be -1 or 0. Summing those two joint
probabilities also handles the all-zero ambiguous case in official `invlik`.
"""
function _joint_neg_log_likelihood(raw,
                                   invmat::AbstractMatrix{<:Real},
                                   groups::AbstractVector,
                                   kmax::Int)
    a, delta = _transition_parameters(raw)
    nll = 0.0
    groups_used = 0
    rows_used = 0

    for idxs in groups
        usable = Int[]
        boundary = false
        for i in idxs
            change = invmat[i, 1]
            change in (-1.0, 0.0, 1.0) || continue
            k_now = Float64(invmat[i, 3])
            k_now > 0.0 || continue
            boundary |= k_now <= 1.0 || k_now >= kmax
            push!(usable, i)
        end
        isempty(usable) && continue
        # This exactly follows the official GAUSS likelihood, which drops a
        # period when top/bottom censoring makes the common shock ambiguous.
        boundary && continue

        prob_no_decline = 1.0 - delta
        prob_decline = delta
        @inbounds for i in usable
            change = round(Int, invmat[i, 1])
            investment = max(Float64(invmat[i, 2]), 0.0)
            ax = a * investment
            p_success = ax / (1.0 + ax)

            if change == 1
                prob_no_decline *= p_success
                prob_decline = 0.0
            elseif change == -1
                prob_no_decline = 0.0
                prob_decline *= 1.0 - p_success
            else
                prob_no_decline *= 1.0 - p_success
                prob_decline *= p_success
            end
        end

        likelihood = prob_no_decline + prob_decline
        nll -= log(max(likelihood, eps(Float64)))
        groups_used += 1
        rows_used += length(usable)
    end
    return nll, groups_used, rows_used
end

"""
    estimate_investment_params_optim(data; period_ids=nothing,
                                     return_diagnostics=false)

Estimate `(a, delta)`. When `period_ids` is supplied, observations sharing a
period are evaluated with the official joint likelihood for the common outside
shock. Without identifiers, the historical independent-row composite
likelihood is retained as an explicitly labeled compatibility fallback.

The default return remains `(a, delta)`. With `return_diagnostics=true`, the
return is `(a, delta, InvestmentTransitionDiagnostics)`.
"""
function estimate_investment_params_optim(data::BBLData;
                                           period_ids::Union{Nothing, AbstractVector} = nothing,
                                           return_diagnostics::Bool = false,
                                           iterations::Int = 1000,
                                           verbose::Bool = false)
    invmat = data.invmat
    if size(invmat, 1) == 0
        diagnostics = InvestmentTransitionDiagnostics(
            period_ids === nothing ? :composite : :joint,
            false, 0, 0, NaN,
        )
        result = (NaN, NaN)
        return return_diagnostics ? (result..., diagnostics) : result
    end

    mode = period_ids === nothing ? :composite : :joint
    groups = nothing
    if period_ids === nothing
        verbose && @warn "No period_ids supplied; using independent-row composite transition likelihood"
    else
        length(period_ids) == size(invmat, 1) ||
            throw(DimensionMismatch("period_ids must have one entry per invmat row"))
        groups = _period_groups(period_ids)
    end

    if mode === :joint
        _, initial_groups, _ = _joint_neg_log_likelihood(
            [log(1.0), log(0.2 / 0.8)], invmat, groups, data.kmax,
        )
        initial_groups > 0 ||
            throw(ArgumentError("no uncensored period groups are available for the joint transition likelihood"))
    else
        _, initial_rows = _composite_neg_log_likelihood(
            [log(1.0), log(0.2 / 0.8)], invmat, data.kmax,
        )
        initial_rows > 0 ||
            throw(ArgumentError("no valid transition rows are available for the composite likelihood"))
    end

    function objective(raw)
        if mode === :joint
            value, _, _ = _joint_neg_log_likelihood(raw, invmat, groups, data.kmax)
            return value
        end
        value, _ = _composite_neg_log_likelihood(raw, invmat, data.kmax)
        return value
    end

    lower = [log(1e-8), log(1e-8 / (1.0 - 1e-8))]
    upper = [log(100.0), log((1.0 - 1e-8) / 1e-8)]
    initial = [log(1.0), log(0.2 / 0.8)]
    result = Optim.optimize(
        objective, lower, upper, initial,
        Optim.Fminbox(Optim.BFGS()),
        Optim.Options(iterations = iterations, show_trace = false),
    )
    a_est, delta_est = _transition_parameters(Optim.minimizer(result))

    n_groups, n_rows = if mode === :joint
        _, ng, nr = _joint_neg_log_likelihood(
            Optim.minimizer(result), invmat, groups, data.kmax,
        )
        (ng, nr)
    else
        _, nr = _composite_neg_log_likelihood(
            Optim.minimizer(result), invmat, data.kmax,
        )
        (nr, nr)
    end

    diagnostics = InvestmentTransitionDiagnostics(
        mode, Optim.converged(result), n_groups, n_rows, Optim.minimum(result),
    )
    return return_diagnostics ? (a_est, delta_est, diagnostics) : (a_est, delta_est)
end

end # module GmOpt
