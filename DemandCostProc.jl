module DemandCostProc

using LinearAlgebra
using Statistics
using ..BBLTypes

export DemandCostEstimates, estimate_demand_and_cost

"""
    DemandCostEstimates

Results from the static demand and marginal-cost first stage. `ok == false`
means the estimates must not be passed to the dynamic stage. The failure path
uses `NaN`s rather than configured/calibrated parameter values so an empirical
run can never masquerade as successful recovery.
"""
struct DemandCostEstimates
    alpha_hat::Float64
    beta_hat::Float64
    alpha_se::Float64
    beta_se::Float64
    estmc::Vector{Float64}
    cost_gamma::Vector{Float64}
    nobs::Int
    r2::Float64
    method::Symbol
    first_stage_f::Float64
    j_stat::Float64
    j_dof::Int
    ok::Bool
    message::String
    nclusters::Int
    instrument_source::Symbol
    n_cost_obs::Int
    cost_r2::Float64
end

@inline function _quality_feature(w::Float64, wstar::Float64)
    term = (wstar - w)^4 / (5 * wstar)^3
    return wstar - term
end

@inline function _k_to_w(k::Integer, cfg)
    scale = hasproperty(cfg, :state_scale) ? Float64(cfg.state_scale) : 1.5
    intercept = hasproperty(cfg, :state_intercept) ? Float64(cfg.state_intercept) : -25.0
    return Float64(k) * scale + intercept
end

@inline _safe_pinv(A::AbstractMatrix{<:Real}; rtol::Float64 = 1e-10) =
    pinv(Matrix{Float64}(A); rtol = rtol)

function _failure(n_firms::Int, method::Symbol, message::AbstractString;
                  nobs::Int = 0, instrument_source::Symbol = :none,
                  nclusters::Int = 0)
    return DemandCostEstimates(
        NaN, NaN, NaN, NaN, fill(NaN, n_firms), Float64[],
        nobs, NaN, method, NaN, NaN, 0, false, String(message),
        nclusters, instrument_source, 0, NaN,
    )
end

function _score_meat(A::Matrix{Float64}, u::Vector{Float64},
                     clusters::Union{Nothing, AbstractVector})
    n, k = size(A)
    meat = zeros(k, k)
    if clusters === nothing
        @inbounds for i in 1:n
            ai = @view A[i, :]
            meat .+= (u[i]^2) .* (ai * transpose(ai))
        end
        return meat, n
    end

    length(clusters) == n || throw(ArgumentError("cluster vector must have one entry per observation"))
    scores = Dict{Any, Vector{Float64}}()
    @inbounds for i in 1:n
        key = clusters[i]
        score = get!(scores, key) do
            zeros(k)
        end
        score .+= u[i] .* @view(A[i, :])
    end
    for score in values(scores)
        meat .+= score * transpose(score)
    end
    return meat, length(scores)
end

@inline function _cluster_correction(n::Int, k::Int, nclusters::Int)
    if nclusters <= 1 || n <= k
        return 1.0
    end
    return (nclusters / (nclusters - 1)) * ((n - 1) / (n - k))
end

function _ols_robust(y::Vector{Float64}, X::Matrix{Float64};
                     ridge::Float64 = 1e-10,
                     clusters::Union{Nothing, AbstractVector} = nothing)
    n, k = size(X)
    XtX = transpose(X) * X + ridge * I(k)
    bread = _safe_pinv(XtX)
    theta = bread * (transpose(X) * y)
    u = y - X * theta
    meat, ng = _score_meat(X, u, clusters)
    cov = bread * meat * bread
    cov .*= _cluster_correction(n, k, ng)
    se = sqrt.(max.(diag(cov), 0.0))
    return theta, se, u, cov, ng
end

function _iv_2sls_robust(y::Vector{Float64}, X::Matrix{Float64}, Z::Matrix{Float64};
                         ridge::Float64 = 1e-10,
                         clusters::Union{Nothing, AbstractVector} = nothing)
    n, k = size(X)
    l = size(Z, 2)
    l >= k || throw(ArgumentError("IV model is underidentified: $l instruments for $k regressors"))

    ZZ = transpose(Z) * Z / n
    W = _safe_pinv(ZZ + ridge * I(l))
    G = transpose(X) * Z / n
    A = G * W * transpose(G)
    rank(A; rtol = 1e-9) == k ||
        throw(ArgumentError("IV model is rank deficient; supply stronger excluded instruments"))
    Ainv = _safe_pinv(A + ridge * I(k))
    theta = Ainv * (G * W * (transpose(Z) * y / n))
    u = y - X * theta

    # S estimates Var(sqrt(n) * gbar). For clustered data, each cluster score
    # is summed first, retaining arbitrary within-cluster dependence.
    raw_meat, ng = _score_meat(Z, u, clusters)
    S = raw_meat / n
    S .*= _cluster_correction(n, k, ng)
    B = G * W * S * W * transpose(G)
    cov = Ainv * B * Ainv / n
    se = sqrt.(max.(diag(cov), 0.0))

    gbar = transpose(Z) * u / n
    j_dof = max(l - k, 0)
    j_stat = j_dof > 0 ? n * dot(gbar, _safe_pinv(S + ridge * I(l)) * gbar) : NaN
    return theta, se, u, cov, j_stat, j_dof, ng
end

function _first_stage_f(endog::Vector{Float64}, X_exog::Matrix{Float64},
                        Z_excl::Matrix{Float64}; ridge::Float64 = 1e-10,
                        clusters::Union{Nothing, AbstractVector} = nothing)
    q = size(Z_excl, 2)
    q == 0 && return NaN
    Xu = hcat(X_exog, Z_excl)
    theta, _, _, cov, _ = _ols_robust(endog, Xu; ridge = ridge, clusters = clusters)
    b = theta[end-q+1:end]
    V = cov[end-q+1:end, end-q+1:end]
    rank(V; rtol = 1e-9) == q || return NaN
    return dot(b, _safe_pinv(V) * b) / q
end

@inline function _is_observed(data, t::Int, r::Int)
    return !hasproperty(data, :observed) || getproperty(data, :observed)[t, r]
end

function _external_demand_instruments(data, t::Int, r::Int)
    hasproperty(data, :demand_instruments) || return Float64[]
    A = getproperty(data, :demand_instruments)
    A === nothing && return Float64[]
    ndims(A) == 3 || throw(ArgumentError("demand_instruments must be T x N x L"))
    size(A, 3) == 0 && return Float64[]
    z = vec(Float64.(A[t, r, :]))
    all(isfinite, z) || throw(ArgumentError("nonfinite demand instrument at time=$t rank=$r"))
    return z
end

function _external_cost_shifters(data, t::Int, r::Int)
    hasproperty(data, :cost_shifters) || return Float64[]
    A = getproperty(data, :cost_shifters)
    A === nothing && return Float64[]
    ndims(A) == 3 || throw(ArgumentError("cost_shifters must be T x N x L"))
    size(A, 3) == 0 && return Float64[]
    x = vec(Float64.(A[t, r, :]))
    all(isfinite, x) || throw(ArgumentError("nonfinite cost shifter at time=$t rank=$r"))
    return x
end

function _resolve_clusters(data, cluster, obs_t::Vector{Int}, obs_r::Vector{Int})
    n = length(obs_t)
    cluster === :none && return nothing
    cluster === :time && return copy(obs_t)
    if cluster === :firm
        if hasproperty(data, :firm_id_at)
            ids = getproperty(data, :firm_id_at)
            return [ids[obs_t[i], obs_r[i]] for i in 1:n]
        end
        return copy(obs_r)
    end
    if cluster === :data
        hasproperty(data, :cluster_ids) ||
            throw(ArgumentError("cluster=:data requested but BBLData has no cluster_ids"))
        ids = getproperty(data, :cluster_ids)
        return [ids[obs_t[i], obs_r[i]] for i in 1:n]
    end
    if cluster isa AbstractMatrix
        size(cluster) == size(data.dstate) ||
            throw(ArgumentError("cluster matrix must match dstate dimensions"))
        return [cluster[obs_t[i], obs_r[i]] for i in 1:n]
    end
    if cluster isa AbstractVector
        length(cluster) == n ||
            throw(ArgumentError("explicit cluster vector must match retained demand observations"))
        return collect(cluster)
    end
    throw(ArgumentError("cluster must be :time, :firm, :data, :none, a T x N matrix, or an observation vector"))
end

"""
    estimate_demand_and_cost(data, cfg; method=:iv, cluster=:time,
                             require_external_instruments=false,
                             cost_structure=:symmetric)

Estimate the logit demand equation and recover marginal costs from Bertrand
first-order conditions. If `BBLData.demand_instruments` is populated, those
excluded instruments are used. Otherwise state-derived instruments are
available for simulation/backward compatibility; empirical applications should
set `require_external_instruments=true` and supply defensible exclusions.

Standard errors are heteroskedasticity robust and optionally cluster robust.
`cluster=:time` allows arbitrary within-market/period dependence; callers may
provide firm, data-supplied, matrix, or retained-observation cluster IDs.
The anonymous sorted-state BBL model requires symmetric marginal costs by
default. `cost_structure=:rank` is available only for an intentionally
rank-specific model; persistent firm-specific costs are not identified after
state sorting.
"""
function estimate_demand_and_cost(data::BBLData, cfg;
                                  method::Symbol = :iv,
                                  ridge::Float64 = 1e-10,
                                  cluster = :time,
                                  require_external_instruments::Bool = false,
                                  cost_structure::Symbol = :symmetric)
    n_firms = data.rlnfirms
    n_t = data.numtimes

    y = Float64[]
    x_beta = Float64[]
    x_alpha = Float64[]
    z_rows = Vector{Vector{Float64}}()
    cost_x_rows = Vector{Vector{Float64}}()
    obs_rank = Int[]
    obs_t = Int[]
    obs_price = Float64[]
    obs_share = Float64[]
    obs_qown = Float64[]
    obs_qrival = Float64[]

    external_L = nothing
    instrument_mode = nothing
    cost_L = nothing
    cost_mode = nothing
    used_external = false

    for t in 1:n_t
        k_row = zeros(Int, n_firms)
        @inbounds for r in 1:n_firms
            if _is_observed(data, t, r)
                state_value = data.dstate[t, r]
                isfinite(state_value) ||
                    throw(ArgumentError("observed state is nonfinite at time=$t rank=$r"))
                k_row[r] = Int(round(state_value))
            end
        end
        q_row = @view data.dquant[t, :]
        qfeat = zeros(Float64, n_firms)
        s_sum = 0.0
        active_n = 0
        @inbounds for r in 1:n_firms
            if _is_observed(data, t, r) && k_row[r] > 0
                qfeat[r] = _quality_feature(_k_to_w(k_row[r], cfg), cfg.wstar)
                isfinite(qfeat[r]) || throw(ArgumentError(
                    "state transform produced a nonfinite demand characteristic at time=$t rank=$r",
                ))
            end
            if _is_observed(data, t, r) && q_row[r] > 1e-10
                s_sum += q_row[r] / cfg.M
                active_n += 1
            end
        end
        (0.0 <= s_sum < 1.0 + 1e-8) ||
            throw(ArgumentError("inside shares sum to $s_sum at period $t; expected a value below one"))
        s0 = max(1.0 - s_sum, 1e-10)
        active_frac = active_n / n_firms

        for r in 1:n_firms
            _is_observed(data, t, r) || continue
            k = k_row[r]
            p = data.dprice[t, r]
            q = data.dquant[t, r]
            if k <= 0 || q <= 1e-10 || !isfinite(p) || p >= cfg.income - 1e-8
                continue
            end
            s = q / cfg.M
            (1e-10 < s < 1.0) || continue

            rival_q = 0.0
            rival_n = 0
            @inbounds for j in 1:n_firms
                if j != r && _is_observed(data, t, j) && k_row[j] > 0
                    rival_q += qfeat[j]
                    rival_n += 1
                end
            end
            rival_q = rival_n > 0 ? rival_q / rival_n : 0.0

            zext = _external_demand_instruments(data, t, r)
            if !isempty(zext)
                instrument_mode === nothing && (instrument_mode = :external)
                instrument_mode === :external ||
                    throw(ArgumentError("external demand instruments are missing for some retained observations"))
                used_external = true
                external_L === nothing && (external_L = length(zext))
                length(zext) == external_L ||
                    throw(ArgumentError("demand instrument count varies across observations"))
                zrow = zext
            else
                instrument_mode === nothing && (instrument_mode = :generated)
                instrument_mode === :generated ||
                    throw(ArgumentError("external demand instruments are missing for some retained observations"))
                zrow = [rival_q, active_frac, k / cfg.kmax - 0.5]
            end

            cx = _external_cost_shifters(data, t, r)
            if !isempty(cx)
                cost_mode === nothing && (cost_mode = :external)
                cost_mode === :external ||
                    throw(ArgumentError("cost shifters are missing for some retained observations"))
                cost_L === nothing && (cost_L = length(cx))
                length(cx) == cost_L ||
                    throw(ArgumentError("cost shifter count varies across observations"))
            else
                cost_mode === nothing && (cost_mode = :generated)
                cost_mode === :generated ||
                    throw(ArgumentError("cost shifters are missing for some retained observations"))
                cx = [qfeat[r], rival_q]
            end

            push!(y, log(s / s0))
            push!(x_beta, qfeat[r])
            push!(x_alpha, log(cfg.income - p))
            push!(z_rows, zrow)
            push!(cost_x_rows, cx)
            push!(obs_rank, r)
            push!(obs_t, t)
            push!(obs_price, p)
            push!(obs_share, s)
            push!(obs_qown, qfeat[r])
            push!(obs_qrival, rival_q)
        end
    end

    nobs = length(y)
    source = used_external ? :external : :state_generated
    if nobs < 10
        return _failure(n_firms, method, "too few usable demand observations ($nobs)";
                        nobs = nobs, instrument_source = source)
    end
    if require_external_instruments && !used_external
        return _failure(n_firms, method,
                        "empirical IV estimation requires excluded demand instruments";
                        nobs = nobs, instrument_source = source)
    end

    # Match the structural demand system used by `BertrandProfitProc` and the
    # official GAUSS `sharereg`: outside utility is normalized to one and no
    # separate inside-good intercept is estimated. Introducing an intercept
    # here but omitting it from the profit solver would be a different model.
    X = hcat(x_beta, x_alpha)
    Z_excl = reduce(vcat, (reshape(z, 1, :) for z in z_rows))
    Z = hcat(x_beta, Z_excl)
    clusters = _resolve_clusters(data, cluster, obs_t, obs_rank)
    nclusters = clusters === nothing ? nobs : length(unique(clusters))
    if clusters !== nothing && nclusters < 2
        return _failure(n_firms, method, "cluster-robust inference requires at least two clusters";
                        nobs = nobs, instrument_source = source, nclusters = nclusters)
    end

    theta = zeros(2)
    se = fill(NaN, 2)
    u = zeros(nobs)
    j_stat = NaN
    j_dof = 0
    try
        if method === :ols
            theta, se, u, _, _ = _ols_robust(y, X; ridge = ridge, clusters = clusters)
        elseif method === :iv
            theta, se, u, _, j_stat, j_dof, _ =
                _iv_2sls_robust(y, X, Z; ridge = ridge, clusters = clusters)
        else
            throw(ArgumentError("Unknown method=$method. Use :ols or :iv"))
        end
    catch err
        return _failure(n_firms, method, "demand estimation failed: $(sprint(showerror, err))";
                        nobs = nobs, instrument_source = source, nclusters = nclusters)
    end

    beta_hat = theta[1]
    alpha_hat = theta[2]
    if !all(isfinite, theta) || alpha_hat <= 0.0
        return _failure(n_firms, method,
                        "estimated price coefficient alpha must be positive; got $alpha_hat";
                        nobs = nobs, instrument_source = source, nclusters = nclusters)
    end

    yhat = X * theta
    sse = sum(abs2, y .- yhat)
    sst = sum(abs2, y .- mean(y))
    r2 = sst > 1e-14 ? 1.0 - sse / sst : NaN
    first_stage_f = method === :iv ?
        _first_stage_f(x_alpha, reshape(x_beta, :, 1), Z_excl;
                       ridge = ridge, clusters = clusters) : NaN

    mc_obs = Float64[]
    mc_rank = Int[]
    mc_rows = Vector{Vector{Float64}}()
    for i in 1:nobs
        p = obs_price[i]
        s = obs_share[i]
        dlnu_dp = -alpha_hat / (cfg.income - p)
        ds_dp = s * (1 - s) * dlnu_dp
        ds_dp < -1e-12 || continue
        mc_i = p + s / ds_dp
        if isfinite(mc_i) && 0.0 < mc_i < cfg.income
            push!(mc_obs, mc_i)
            push!(mc_rank, obs_rank[i])
            push!(mc_rows, cost_x_rows[i])
        end
    end
    if length(mc_obs) < max(5, n_firms)
        return DemandCostEstimates(
            alpha_hat, beta_hat, se[2], se[1], fill(NaN, n_firms), Float64[],
            nobs, r2, method, first_stage_f, j_stat, j_dof, false,
            "too few economically valid marginal-cost observations ($(length(mc_obs)))",
            nclusters, source, length(mc_obs), NaN,
        )
    end

    Cextra = reduce(vcat, (reshape(x, 1, :) for x in mc_rows))
    C = hcat(ones(length(mc_obs)), Cextra)
    gamma = _safe_pinv(transpose(C) * C + ridge * I(size(C, 2))) *
            (transpose(C) * mc_obs)
    mc_fit = C * gamma
    cost_sst = sum(abs2, mc_obs .- mean(mc_obs))
    cost_r2 = cost_sst > 1e-14 ? 1.0 - sum(abs2, mc_obs .- mc_fit) / cost_sst : NaN

    cost_structure in (:symmetric, :rank) ||
        throw(ArgumentError("cost_structure must be :symmetric or :rank"))
    estmc = fill(NaN, n_firms)
    if cost_structure === :symmetric
        # The encoded BBL state is anonymous: after sorting, persistent firm
        # identity is unavailable. The paper's model therefore requires a
        # symmetric marginal cost unless a rank-specific specification is
        # explicitly intended.
        fill!(estmc, mean(mc_fit))
    else
        for r in 1:n_firms
            idx = findall(==(r), mc_rank)
            isempty(idx) && continue
            estmc[r] = mean(mc_fit[idx])
        end
    end
    if any(x -> !isfinite(x), estmc) || any(x -> !(0.0 < x < cfg.income), estmc)
        return DemandCostEstimates(
            alpha_hat, beta_hat, se[2], se[1], estmc, collect(gamma),
            nobs, r2, method, first_stage_f, j_stat, j_dof, false,
            "marginal costs are unidentified or outside (0,income) for at least one rank",
            nclusters, source, length(mc_obs), cost_r2,
        )
    end

    return DemandCostEstimates(
        alpha_hat, beta_hat, se[2], se[1], estmc, collect(gamma),
        nobs, r2, method, first_stage_f, j_stat, j_dof, true, "ok",
        nclusters, source, length(mc_obs), cost_r2,
    )
end

end # module DemandCostProc
