module EstEntryProc

using Random
using ..BBLTypes
using ..BBLStateSpace
using ..LLReg

export estentryqs

# Fit separately from value simulation so bandwidth/support diagnostics use
# exactly the same simulated values. Each distinct observed state has one
# observation, as in GAUSS estentryqs (frequencies select support, not weights).
function _fit_entry_cdf(quants, bandwidth, edv, probabilities; monotone = true,
                        bound = true, rank_rule::Symbol = :relative)
    ngrid = length(quants)
    raw = fill(NaN, ngrid)
    effective_states = zeros(ngrid)
    fallback = falses(ngrid)
    support = isempty(edv) ? (NaN, NaN) : extrema(edv)
    outside = [isempty(edv) || q < support[1] || q > support[2] for q in quants]
    if !isempty(edv)
        all(isfinite, edv) && all(isfinite, probabilities) ||
            throw(ArgumentError("entry values and probabilities must be finite"))
        X = reshape(edv, 1, :)
        for i in eachindex(quants)
            raw[i], ll_diag = llreg([Float64(quants[i])], Float64(bandwidth),
                X, probabilities, [1.0]; return_diagnostics = true, rank_rule)
            fallback[i] = ll_diag.used_fallback
            logw = -0.5 .* ((edv .- quants[i]) ./ bandwidth).^2
            weights = exp.(logw .- maximum(logw))
            effective_states[i] = sum(weights)^2 / sum(abs2, weights)
        end
    end
    bounded = bound ? clamp.(raw, 0.0, 1.0) : copy(raw)
    out = copy(bounded)
    if monotone && length(out) > 1 && !isempty(edv)
        order = sortperm(quants; alg = Base.Sort.MergeSort)
        out[order] .= _isotonic_increasing(out[order])
    end
    diagnostics = (; value_support = collect(support), outside_value_support = outside,
        kernel_effective_states = effective_states, local_linear_fallback = fallback,
        raw_cdf = raw, bounded_cdf = bounded,
        monotone_max_adjustment = isempty(edv) ? NaN : maximum(abs.(out .- bounded); init = 0.0))
    return out, diagnostics
end

function _isotonic_increasing(y::Vector{Float64})
    n = length(y)
    n <= 1 && return copy(y)
    level = Vector{Float64}(undef, n)
    weight = Vector{Int}(undef, n)
    first_idx = Vector{Int}(undef, n)
    last_idx = Vector{Int}(undef, n)
    blocks = 0
    for i in 1:n
        blocks += 1
        level[blocks] = y[i]
        weight[blocks] = 1
        first_idx[blocks] = i
        last_idx[blocks] = i
        while blocks > 1 && level[blocks - 1] > level[blocks]
            total_weight = weight[blocks - 1] + weight[blocks]
            level[blocks - 1] =
                (weight[blocks - 1] * level[blocks - 1] +
                 weight[blocks] * level[blocks]) / total_weight
            weight[blocks - 1] = total_weight
            last_idx[blocks - 1] = last_idx[blocks]
            blocks -= 1
        end
    end
    out = similar(y)
    for b in 1:blocks
        out[first_idx[b]:last_idx[b]] .= level[b]
    end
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
        full_idx = BBLStateSpace.encode(state, binom, n_firms)
        return clamp(Float64(entryllrg[full_idx]), 0.0, 1.0)
    elseif length(entryllrg) == compact_size
        # Compatibility for older callers. The official GAUSS convention is a
        # full-wmax vector evaluated at states whose last component is zero.
        state[end] == 0 || return 0.0
        compact_idx = BBLStateSpace.encode(@view(state[1:n_firms - 1]),
                                           binom, n_firms - 1)
        return clamp(Float64(entryllrg[compact_idx]), 0.0, 1.0)
    end
    throw(DimensionMismatch("entryllrg must have length $full_size (official full-state convention) or $compact_size (legacy compact convention); got $(length(entryllrg))"))
end

"""
    estentryqs(quants, entrycostbw, dynparams, p; rng, monotone=true,
               verbose=true, return_diagnostics=false)

Estimate the entry-cost CDF at `quants`. For each observed incumbent state,
`edventry` simulates the expected discounted value conditional on entering
now. A local-linear regression then estimates

    Pr(entry | expected entry value = q).

`p.frequencies1` remains indexed by the `(n_firms-1)` incumbent state.
`p.entryllrg` should use the official full-state `wmax` convention; a compact
`wmax2` vector is accepted for backwards compatibility. By default, the
bounded local-linear estimates are projected onto the cone of nondecreasing
functions using equal-weight isotonic regression, because the result is a CDF.
Set `monotone=false` to omit rearrangement and `bound=false` to omit the
[0,1] clamp. `return_diagnostics=true` additionally returns simulated values,
observed states, raw fits, effective state counts, and extrapolation flags.

The official GAUSS `estentryqs` output corresponds to `monotone=false,
bound=false, rank_rule=:gauss` with `p.frequencies1` positive only at states
with at least one observed entry (GAUSS `frequencies1 = entries/opportunities`).
Common random numbers across states remain a departure.
"""
function estentryqs(quants::AbstractVector{<:Real},
                    entrycostbw::Real,
                    dynparams::AbstractVector{<:Real},
                    p::EntryParams;
                    rng::AbstractRNG = Random.default_rng(),
                    monotone::Bool = true,
                    bound::Bool = true,
                    rank_rule::Symbol = :relative,
                    return_diagnostics::Bool = false,
                    verbose::Bool = true)
    rank_rule in (:relative, :gauss) ||
        throw(ArgumentError("rank_rule must be :relative or :gauss"))
    isfinite(entrycostbw) && entrycostbw > 0 ||
        throw(ArgumentError("entrycostbw must be finite and positive"))
    length(dynparams) >= 2 ||
        throw(DimensionMismatch("dynparams must contain [xi, phi]"))
    all(isfinite, quants) || throw(ArgumentError("entry-cost evaluation points must be finite"))
    all(isfinite, dynparams[1:2]) && dynparams[1] >= 0 && dynparams[2] >= 0 ||
        throw(ArgumentError("dynamic cost and scrap parameters must be finite and nonnegative"))
    p.nentrysim > 0 && p.nper > 0 ||
        throw(ArgumentError("entry simulation counts must be positive"))
    0 < p.betad < 1 || throw(ArgumentError("entry simulation discount factor must lie in (0,1)"))
    length(p.invparams) >= 2 && p.invparams[1] > 0 && 0 <= p.invparams[2] <= 1 ||
        throw(ArgumentError("invparams must contain a>0 and delta in [0,1]"))
    length(p.frequencies1) >= p.wmax2 ||
        throw(DimensionMismatch("frequencies1 must contain p.wmax2 entries"))
    all(x -> isfinite(x) && x >= 0, p.frequencies1[1:p.wmax2]) ||
        throw(ArgumentError("entry-state frequencies must be finite and nonnegative"))
    expected_wmax = BBLStateSpace.num_states(p.rlnfirms, p.kmax)
    length(p.entryllrg) in (expected_wmax, p.wmax2) ||
        throw(DimensionMismatch("entryllrg must use full-wmax or compact-wmax2 indexing"))
    size(p.predinvest) == (p.rlnfirms, expected_wmax) ||
        throw(DimensionMismatch("predinvest must be rlnfirms × wmax"))
    size(p.predexit) == (p.rlnfirms, expected_wmax) ||
        throw(DimensionMismatch("predexit must be rlnfirms × wmax"))
    size(p.newprofit) == (p.rlnfirms, expected_wmax) ||
        throw(DimensionMismatch("newprofit must be rlnfirms × wmax"))

    valid_states = findall(i -> p.frequencies1[i] > 0, 1:p.wmax2)
    if isempty(valid_states)
        out, fit_diag = _fit_entry_cdf(quants, entrycostbw, Float64[], Float64[]; monotone, bound, rank_rule)
        diagnostics = merge(fit_diag, (; observed_states = valid_states,
            frequencies = Float64[], entry_values = Float64[], probabilities = Float64[]))
        return return_diagnostics ? (out, diagnostics) : out
    end

    estentryprob = Vector{Float64}(undef, length(valid_states))
    edv = Vector{Float64}(undef, length(valid_states))
    binom = BBLStateSpace.gen_binom_matrix(p.rlnfirms, p.kmax)
    n_firms = p.rlnfirms
    total_draws = p.nper * p.nentrysim

    # Common random numbers across starting states reduce noise in the CDF fit.
    binvestdraws = rand(rng, total_draws, n_firms)
    boutsidedraws = rand(rng, total_draws)
    bentrydraws = rand(rng, total_draws)

    incumbents_buf = zeros(Int, n_firms - 1)
    starting_state = zeros(Int, n_firms)
    wthis = zeros(Int, n_firms)
    wtrans = zeros(Int, n_firms)

    verbose && println("Simulating entry values with GAUSS-compatible timing...")

    for (result_idx, incumbent_idx) in enumerate(valid_states)
        BBLStateSpace.decode2!(incumbents_buf, incumbent_idx, binom, n_firms)
        starting_state[1:end - 1] .= incumbents_buf
        starting_state[end] = 0
        me_idx = BBLStateSpace.sort_and_track!(starting_state, n_firms)

        edv[result_idx] = edventry(
            starting_state, me_idx, Float64.(dynparams), p, binom,
            binvestdraws, boutsidedraws, bentrydraws, wthis, wtrans,
        )
        estentryprob[result_idx] = _entry_probability(
            p.entryllrg, starting_state, binom, n_firms, p.kmax,
        )
    end

    out, fit_diag = _fit_entry_cdf(quants, entrycostbw, edv, estentryprob; monotone, bound, rank_rule)
    diagnostics = merge(fit_diag, (; observed_states = valid_states,
        frequencies = Float64.(p.frequencies1[valid_states]),
        entry_values = edv, probabilities = estentryprob))
    return return_diagnostics ? (out, diagnostics) : out
end

"""
    edventry(...)

Forward-simulate the value of entering now. Timing follows official
`estentry.prg`: the potential entrant starts in the trailing zero slot, is
inserted at the end of period 1 at `entry_k - outside_shock`, receives no
period-1 payoff, and first receives a payoff in period 2 discounted by `betad`.
"""
function edventry(startingstate::Vector{Int},
                  start_me_idx::Int,
                  dynparams::Vector{Float64},
                  p::EntryParams,
                  binom::Matrix{Int},
                  binvestdraws::Matrix{Float64},
                  boutsidedraws::Vector{Float64},
                  bentrydraws::Vector{Float64},
                  wthis::Vector{Int},
                  wtrans::Vector{Int})
    n_firms = p.rlnfirms
    total_value = 0.0
    xi, phi = dynparams[1], dynparams[2]

    for s in 1:p.nentrysim
        wthis .= startingstate
        me_idx = start_me_idx
        sim_profit = 0.0
        disc = 1.0

        for t in 1:p.nper
            me_idx == -1 && break
            draw_idx = (s - 1) * p.nper + t
            w_idx = BBLStateSpace.encode(wthis, binom, n_firms)
            outside_shock = boutsidedraws[draw_idx] < p.invparams[2]

            # Investment and the common outside shock occur before reordering.
            @inbounds for k in 1:n_firms
                if wthis[k] > 0
                    investment = max(p.predinvest[k, w_idx], 0.0)
                    ax = max(p.invparams[1], 0.0) * investment
                    success = binvestdraws[draw_idx, k] < ax / (1.0 + ax)
                    next_k = wthis[k] + (success ? 1 : 0) -
                             (outside_shock ? 1 : 0)
                    wtrans[k] = clamp(next_k, 1, p.kmax)
                else
                    wtrans[k] = 0
                end
            end

            if t == 1
                # Official code applies exit only to incumbents in the entry
                # period; the focal entrant has not yet begun operating.
                @inbounds for k in 1:n_firms - 1
                    if wthis[k] > 0 && p.predexit[k, w_idx] > 0.5
                        wtrans[k] = 0
                    end
                end
            else
                focal_exits = p.predexit[me_idx, w_idx] > 0.5
                @inbounds for k in 1:n_firms
                    if wthis[k] > 0 && p.predexit[k, w_idx] > 0.5
                        wtrans[k] = 0
                    end
                end

                if focal_exits
                    sim_profit += phi * disc
                    me_idx = -1
                else
                    investment = max(p.predinvest[me_idx, w_idx], 0.0)
                    sim_profit += (p.newprofit[me_idx, w_idx] - xi * investment) * disc
                end
            end

            me_idx == -1 && break

            # Later entry opportunities are for other firms. As in the GAUSS
            # code, the probability is evaluated at a full state ending in 0.
            if t > 1 && wtrans[end] == 0
                entry_state = copy(wthis)
                entry_state[end] = 0
                prob_entry = _entry_probability(
                    p.entryllrg, entry_state, binom, n_firms, p.kmax,
                )
                if bentrydraws[draw_idx] < prob_entry
                    wtrans[end] = max(p.entry_k - (outside_shock ? 1 : 0), 1)
                end
            end

            # The focal entrant is inserted unconditionally in period 1.
            if t == 1
                wtrans[end] = max(p.entry_k - (outside_shock ? 1 : 0), 1)
            end

            wthis .= wtrans
            me_idx = BBLStateSpace.sort_and_track!(wthis, me_idx)
            disc *= p.betad
        end
        total_value += sim_profit
    end

    return total_value / p.nentrysim
end

end # module EstEntryProc
