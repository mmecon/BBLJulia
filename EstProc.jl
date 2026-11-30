module EstProc

using Statistics
using LinearAlgebra
using ..BBLTypes
using ..BBLStateSpace
using ..LLReg

export EntryPolicyDiagnostics, estimate_policy_functions, estimate_entry_policy

const Bandwidth = Union{Real, AbstractVector{<:Real}}

struct EntryPolicyDiagnostics
    n_opportunities::Int
    n_distinct_states::Int
    n_entries::Int
    empirical_entry_rate::Float64
    bandwidth::Vector{Float64}
    n_local_linear_fallbacks::Int
    n_clipped_predictions::Int
end

@inline _positive_bandwidth(bw::Real) = isfinite(bw) && bw > 0
@inline _positive_bandwidth(bw::AbstractVector{<:Real}) =
    !isempty(bw) && all(x -> isfinite(x) && x > 0, bw)

"""
    estimate_entry_policy(entry_per_period, cfg, bandwidth; verbose=true)

Local-linear estimate of the entry CCP over incumbent-state geometry, matching
official GAUSS `doentryest`. `entry_per_period` contains either `nothing` or
`(compact_incumbent_state_index, did_enter)`. The returned vector uses the
official full-`wmax` convention and is populated only at full states whose last
component is zero.

`bandwidth` is in transformed (quality) units. `rank_rule=:gauss` applies the
official `llreg2` absolute-tolerance rank test; because that test depends on
regressor units, the fit is then evaluated in GAUSS state-index units `k`
(bandwidth divided by `state_scale`). Full-rank predictions are unchanged by
this affine change of units. Opportunity construction (post-exit incumbent
states, no terminal record) still differs from `makeentrymat`.
"""
function estimate_entry_policy(entry_per_period::AbstractVector,
                               cfg,
                               bandwidth::Bandwidth;
                               state_scale::Real = hasproperty(cfg, :state_scale) ? cfg.state_scale : 1.0,
                               state_intercept::Real = hasproperty(cfg, :state_intercept) ? cfg.state_intercept : 0.0,
                               return_diagnostics::Bool = false,
                               rank_rule::Symbol = :relative,
                               verbose::Bool = true)
    _positive_bandwidth(bandwidth) ||
        throw(ArgumentError("entry bandwidths must be finite and positive"))
    isfinite(state_scale) && state_scale > 0 && isfinite(state_intercept) ||
        throw(ArgumentError("state_scale must be positive and state_intercept finite"))
    rank_rule in (:relative, :gauss) ||
        throw(ArgumentError("rank_rule must be :relative or :gauss"))
    gauss_units = rank_rule === :gauss
    # Under the GAUSS rule, regress in state-index units: k = (w - b) / s.
    unit_scale = gauss_units ? 1.0 : Float64(state_scale)
    unit_intercept = gauss_units ? 0.0 : Float64(state_intercept)
    fit_bandwidth = gauss_units ? bandwidth ./ state_scale : bandwidth
    n_firms = cfg.rlnfirms
    n_vars = n_firms - 1
    binom = BBLStateSpace.gen_binom_matrix(n_firms, cfg.kmax)

    incumbent_indices = Int[]
    outcomes = Float64[]
    for record in entry_per_period
        record === nothing && continue
        incumbent_idx, did_enter = record
        1 <= incumbent_idx <= cfg.wmax2 ||
            throw(ArgumentError("incumbent entry-state index $incumbent_idx is outside 1:$(cfg.wmax2)"))
        push!(incumbent_indices, incumbent_idx)
        push!(outcomes, Bool(did_enter) ? 1.0 : 0.0)
    end
    isempty(outcomes) && throw(ArgumentError("entry CCP requires at least one entry opportunity"))

    X = Matrix{Float64}(undef, n_vars, length(outcomes))
    incumbent_state = zeros(Int, n_vars)
    for (i, incumbent_idx) in enumerate(incumbent_indices)
        BBLStateSpace.decode2!(incumbent_state, incumbent_idx, binom, n_firms)
        @inbounds for j in 1:n_vars
            X[j, i] = unit_scale * incumbent_state[j] + unit_intercept
        end
    end

    entryllrg = zeros(Float64, cfg.wmax)
    full_state = zeros(Int, n_firms)
    x_eval = zeros(Float64, n_vars)
    raw_scales = ones(Float64, n_vars) # bandwidths are in configured state units.
    n_clipped = 0
    n_fallbacks = 0
    for full_idx in 1:cfg.wmax
        BBLStateSpace.decode!(full_state, full_idx, binom, n_firms)
        full_state[end] == 0 || continue
        @inbounds for j in 1:n_vars
            x_eval[j] = unit_scale * full_state[j] + unit_intercept
        end
        raw_prediction, ll_diag = llreg(
            x_eval, fit_bandwidth, X, outcomes, raw_scales;
            return_diagnostics = true, rank_rule,
        )
        n_fallbacks += ll_diag.used_fallback
        n_clipped += !(0.0 <= raw_prediction <= 1.0)
        entryllrg[full_idx] = clamp(raw_prediction, 0.0, 1.0)
    end
    verbose && println("Estimated entry CCP on $(length(outcomes)) opportunities (full-state indexing).")
    diagnostics = EntryPolicyDiagnostics(
        length(outcomes), length(unique(incumbent_indices)),
        round(Int, sum(outcomes)), sum(outcomes) / length(outcomes),
        bandwidth isa Real ? fill(Float64(bandwidth), n_vars) : Float64.(bandwidth),
        n_fallbacks, n_clipped,
    )
    return return_diagnostics ? (entryllrg, diagnostics) : entryllrg
end

"""
    estimate_policy_functions(data, bw_invest, bw_exit; state_scale,
                              state_intercept, standardize=false,
                              replication_mode=:extended)

Estimate rank-specific investment and exit policies by Gaussian local-linear
regression. The state columns in `data.invmat` and the evaluation states use
the configured affine transform. Bandwidths therefore must be expressed in
those transformed units. `standardize=false` matches GAUSS `llreg2`; setting it
to true additionally multiplies each bandwidth by that state column's sample
standard deviation.

`:gauss` pools all active firms in own-state/rival-state coordinates and
retains the raw exit index for additive counterfactual shifts. `:extended`
preserves the rank-specific fits and bounded exit predictions.

`rank_rule=:gauss` (only with `replication_mode=:gauss` and
`standardize=false`) applies the official `llreg2` absolute-tolerance rank
test, evaluated in GAUSS state-index units `k`; see `LLReg.llreg`. The default
`:relative` rule is scale-invariant and extrapolates linearly where GAUSS falls
back to the kernel-weighted mean.
"""
function estimate_policy_functions(data::BBLData,
                                   bw_invest::Bandwidth,
                                   bw_exit::Bandwidth;
                                   state_scale::Real = 1.5,
                                   state_intercept::Real = -25.0,
                                   standardize::Bool = false,
                                   replication_mode::Symbol = :extended,
                                   rank_rule::Symbol = :relative,
                                   verbose::Bool = true)
    replication_mode in (:gauss, :extended) ||
        throw(ArgumentError("replication_mode must be :gauss or :extended"))
    rank_rule in (:relative, :gauss) ||
        throw(ArgumentError("rank_rule must be :relative or :gauss"))
    rank_rule === :gauss && (replication_mode !== :gauss || standardize) &&
        throw(ArgumentError("rank_rule=:gauss requires replication_mode=:gauss and standardize=false"))
    _positive_bandwidth(bw_invest) && _positive_bandwidth(bw_exit) ||
        throw(ArgumentError("bandwidths must be finite and positive"))
    isfinite(state_scale) && state_scale > 0 && isfinite(state_intercept) ||
        throw(ArgumentError("state_scale must be positive and state_intercept finite"))
    inv_mat = data.invmat
    n_firms = data.rlnfirms
    if replication_mode === :gauss
        return _pooled_policy_functions(data, bw_invest, bw_exit;
            state_scale, state_intercept, standardize, verbose, rank_rule)
    end
    if isempty(inv_mat)
        return zeros(n_firms, data.wmax), zeros(n_firms, data.wmax)
    end

    n_cols = size(inv_mat, 2)
    state_cols = 1:n_firms

    # GAUSS `llreg2` applies bandwidths directly in state units. Optional
    # standardization is retained for applications that deliberately want it,
    # but it must never silently alter the paper-calibration bandwidths.
    scales = ones(Float64, n_firms)
    if standardize
        scales .= vec(std(inv_mat[:, state_cols], dims = 1; corrected = false))
        @inbounds for j in eachindex(scales)
            if !isfinite(scales[j]) || scales[j] <= 0.0
                scales[j] = 1.0
            end
        end
    end

    binom = BBLStateSpace.gen_binom_matrix(data.rlnfirms, data.kmax)

    @inline function transform_state!(dest::Vector{Float64}, src::Vector{Int})
        @inbounds for j in eachindex(src)
            dest[j] = state_scale * src[j] + state_intercept
        end
        return dest
    end

    verbose && println("Estimating policy functions with local-linear kernels" *
                       (standardize ? " (standardized bandwidths)..." : "..."))

    policy_invest = zeros(n_firms, data.wmax)
    policy_exit   = zeros(n_firms, data.wmax)

    # Per-thread buffers to avoid allocations in the state decode/rescale steps
    # Threads.threadid() can be > Threads.nthreads() when multiple thread pools exist.
    nthreads = Threads.maxthreadid()
    state_int_bufs = [zeros(Int, n_firms) for _ in 1:nthreads]
    state_val_bufs = [zeros(Float64, n_firms) for _ in 1:nthreads]

    # Backwards compatibility: allow anonymous data with columns [state..., invest, exit]
    if n_cols == n_firms + 2
        X_data_t = Matrix(inv_mat[:, state_cols]')
        Y_invest = @view inv_mat[:, n_cols-1]
        Y_exit   = @view inv_mat[:, n_cols]

        Threads.@threads for w_idx in 1:data.wmax
            tid = Threads.threadid()
            state_int = state_int_bufs[tid]
            state_val = state_val_bufs[tid]

            BBLStateSpace.decode!(state_int, w_idx, binom, n_firms)
            transform_state!(state_val, state_int)

            inv_hat = max(llreg(state_val, bw_invest, X_data_t, Y_invest, scales), 0.0)
            exit_hat = clamp(llreg(state_val, bw_exit, X_data_t, Y_exit, scales), 0.0, 1.0)
            @inbounds for r in 1:n_firms
                if state_int[r] > 0
                    policy_invest[r, w_idx] = inv_hat
                    policy_exit[r, w_idx] = exit_hat
                end
            end
        end

        return policy_invest, policy_exit
    end

    # Rank-specific data: columns [state..., rank, invest, exit]
    if n_cols != n_firms + 3
        throw(ArgumentError("invmat must have columns [state..., invest, exit] or [state..., rank, invest, exit]; got $n_cols columns for n_firms=$n_firms"))
    end

    rank_col   = n_firms + 1
    invest_col = n_firms + 2
    exit_col   = n_firms + 3

    X_by_rank      = Vector{Matrix{Float64}}(undef, n_firms)
    Yinv_by_rank   = Vector{AbstractVector{Float64}}(undef, n_firms)
    Yexit_by_rank  = Vector{AbstractVector{Float64}}(undef, n_firms)
    scales_by_rank = Vector{Vector{Float64}}(undef, n_firms)
    feature_order  = Vector{Vector{Int}}(undef, n_firms)
    nobs_by_rank   = zeros(Int, n_firms)

    for r in 1:n_firms
        # Match GAUSS: own state first, then rivals in descending state order.
        order = vcat(r, [j for j in 1:n_firms if j != r])
        feature_order[r] = order
        # Empty rank slots are not firms and must not enter either policy
        # regression. Under the configured affine transform, k=0 maps to the
        # state intercept.
        idxs = findall((inv_mat[:, rank_col] .== r) .&
                       (inv_mat[:, r] .> state_intercept + 1e-10))
        nobs_by_rank[r] = length(idxs)
        if isempty(idxs)
            X_by_rank[r] = zeros(n_firms, 0)
            Yinv_by_rank[r] = Float64[]
            Yexit_by_rank[r] = Float64[]
            scales_by_rank[r] = ones(n_firms)
        else
            X_by_rank[r] = Matrix(inv_mat[idxs, order]')
            Yinv_by_rank[r] = view(inv_mat, idxs, invest_col)
            Yexit_by_rank[r] = view(inv_mat, idxs, exit_col)
            if standardize
                sr = vec(std(X_by_rank[r], dims = 2; corrected = false))
                @inbounds for j in eachindex(sr)
                    if !isfinite(sr[j]) || sr[j] <= 0.0
                        sr[j] = 1.0
                    end
                end
                scales_by_rank[r] = sr
            else
                scales_by_rank[r] = ones(n_firms)
            end
        end
    end

    # Per-thread buffers to avoid allocations in the state decode/rescale steps
    eval_by_rank_bufs = [zeros(Float64, n_firms) for _ in 1:nthreads]
    Threads.@threads for w_idx in 1:data.wmax
        tid = Threads.threadid()
        state_int = state_int_bufs[tid]
        state_val = state_val_bufs[tid]
        eval_by_rank = eval_by_rank_bufs[tid]

        BBLStateSpace.decode!(state_int, w_idx, binom, n_firms)
        transform_state!(state_val, state_int)

        @inbounds for r in 1:n_firms
            if state_int[r] == 0 || nobs_by_rank[r] == 0
                policy_invest[r, w_idx] = 0.0
                policy_exit[r, w_idx] = 0.0
            else
                order = feature_order[r]
                for j in 1:n_firms
                    eval_by_rank[j] = state_val[order[j]]
                end
                policy_invest[r, w_idx] = max(llreg(
                    eval_by_rank, bw_invest, X_by_rank[r], Yinv_by_rank[r],
                    scales_by_rank[r],
                ), 0.0)
                policy_exit[r, w_idx]   = clamp(
                    llreg(eval_by_rank, bw_exit, X_by_rank[r], Yexit_by_rank[r],
                          scales_by_rank[r]),
                    0.0, 1.0,
                )
            end
        end
    end

    return policy_invest, policy_exit
end

function _pooled_policy_functions(data, bw_invest, bw_exit;
                                  state_scale, state_intercept, standardize,
                                  verbose, rank_rule::Symbol = :relative)
    n = data.rlnfirms
    obs = data.invmat
    size(obs, 2) == n + 3 || throw(ArgumentError(
        "GAUSS policy estimation requires [sorted state..., rank, invest, exit] rows",
    ))
    all(isfinite, obs) || throw(ArgumentError("policy observations must be finite"))
    orders = [vcat(r, [j for j in 1:n if j != r]) for r in 1:n]
    rows = Int[]
    ranks = Int[]
    for i in axes(obs, 1)
        r = obs[i, n + 1]
        isinteger(r) && 1 <= r <= n || throw(ArgumentError("invalid policy rank $r"))
        rank = Int(r)
        obs[i, rank] > state_intercept + 1e-10 || continue
        push!(rows, i)
        push!(ranks, rank)
    end
    isempty(rows) && throw(ArgumentError("no active policy observations"))
    X = Matrix{Float64}(undef, n, length(rows))
    for (col, (i, rank)) in enumerate(zip(rows, ranks))
        X[:, col] .= obs[i, orders[rank]]
    end
    yinv = obs[rows, n + 2]
    yexit = obs[rows, n + 3]
    scales = standardize ? vec(std(X, dims = 2; corrected = false)) : ones(n)
    scales .= map(s -> isfinite(s) && s > 0 ? s : 1.0, scales)
    # The GAUSS rank test is unit dependent, so it runs where GAUSS ran it:
    # on integer state indices k = (w - b) / s with bandwidths in k units.
    gauss_units = rank_rule === :gauss
    X_fit = gauss_units ? (X .- state_intercept) ./ state_scale : X
    bw_inv_fit = gauss_units ? bw_invest ./ state_scale : bw_invest
    bw_exit_fit = gauss_units ? bw_exit ./ state_scale : bw_exit
    unit_scale = gauss_units ? 1.0 : state_scale
    unit_intercept = gauss_units ? 0.0 : state_intercept
    investment = zeros(n, data.wmax)
    exit_index = zeros(n, data.wmax)
    binom = BBLStateSpace.gen_binom_matrix(n, data.kmax)
    verbose && println("Estimating pooled GAUSS policies on $(length(rows)) active observations...")
    Threads.@threads for w in 1:data.wmax
        state = BBLStateSpace.decode(w, binom, n)
        quality = unit_scale .* state .+ unit_intercept
        for rank in 1:n
            state[rank] > 0 || continue
            x0 = quality[orders[rank]]
            investment[rank, w] = max(llreg(x0, bw_inv_fit, X_fit, yinv, scales;
                                            rank_rule), 0.0)
            # The raw local-linear index, including values outside [0,1],
            # is required by the GAUSS additive exit-deviation family.
            exit_index[rank, w] = llreg(x0, bw_exit_fit, X_fit, yexit, scales;
                                        rank_rule)
        end
    end
    return investment, exit_index
end

end # module EstProc
