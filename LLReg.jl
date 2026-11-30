module LLReg

using LinearAlgebra

export LLRegDiagnostics, llreg, wllreg

struct LLRegDiagnostics
    used_fallback::Bool
    effective_rank::Int
    n_parameters::Int
end

"""
    llreg(x_eval, bandwidth, X_data, Y_data, scales=ones(length(x_eval));
          observation_weights=nothing)

Gaussian-kernel local-linear regression evaluated at `x_eval`.

`X_data` is arranged `(n_variables, n_observations)`. `bandwidth` may be a
positive scalar or one positive value per variable. `scales` is retained for
the normalized-kernel API used by `EstProc`; the effective bandwidth in
dimension `j` is `bandwidth[j] * scales[j]`.

The weighted regression is centered at `x_eval`, so the fitted intercept is
the requested prediction. If the local design is rank deficient, the routine
falls back to the normalized local weighted mean, matching the fallback in the
official GAUSS `llreg2` procedure. Log-weight centering avoids remote-point
underflow.

Optional nonnegative `observation_weights` multiply the kernel, as in GAUSS
`wllreg`; at least one must be positive.

`rank_rule` selects how a rank-deficient local design is detected:

- `:relative` (default): scale-invariant SVD test on the centered,
  square-root-weighted design. Results do not depend on the units of `X_data`.
- `:gauss`: the official `llreg2` rule. Weights are the unnormalized product of
  standard-normal densities, `z = X'WX` is formed from the uncentered design
  `[1 X_data']`, and the fit falls back to the weighted mean unless
  `rank(z) >= n_vars + 1`, where GAUSS `rank` counts singular values above the
  absolute tolerance `_svdtol` (`gauss_svdtol`, default `1e-12`, i.e. the
  documented `10e-13`). Observations whose weight underflows to zero are
  dropped, as GAUSS drops `w <= wmin = 0`. This test is **not** scale-invariant,
  so `X_data`, `x_eval` and `bandwidth` must be in the units GAUSS used (state
  index `k` for the BBL policies). It typically falls back far from the data,
  where `:relative` continues to extrapolate linearly. A design that is singular
  to machine precision still falls back, where GAUSS `invpd` would fail.
"""
function llreg(x_eval::AbstractVector{<:Real},
               bandwidth::Union{Real, AbstractVector{<:Real}},
               X_data::AbstractMatrix{<:Real},
               Y_data::AbstractVector{<:Real},
               scales::AbstractVector{<:Real} = ones(length(x_eval));
               return_diagnostics::Bool = false,
               observation_weights::Union{Nothing,AbstractVector{<:Real}} = nothing,
               rank_rule::Symbol = :relative,
               gauss_svdtol::Real = 1e-12)
    rank_rule in (:relative, :gauss) ||
        throw(ArgumentError("rank_rule must be :relative or :gauss"))
    isfinite(gauss_svdtol) && gauss_svdtol >= 0 ||
        throw(ArgumentError("gauss_svdtol must be finite and nonnegative"))
    n_vars, n_obs = size(X_data)
    length(x_eval) == n_vars ||
        throw(DimensionMismatch("x_eval has length $(length(x_eval)); expected $n_vars"))
    length(Y_data) == n_obs ||
        throw(DimensionMismatch("Y_data has length $(length(Y_data)); expected $n_obs"))
    length(scales) == n_vars ||
        throw(DimensionMismatch("scales has length $(length(scales)); expected $n_vars"))
    n_obs > 0 || throw(ArgumentError("local regression requires at least one observation"))
    all(isfinite, x_eval) && all(isfinite, X_data) && all(isfinite, Y_data) ||
        throw(ArgumentError("local regression inputs must be finite"))
    if observation_weights !== nothing
        length(observation_weights) == n_obs ||
            throw(DimensionMismatch("observation_weights must match observations"))
        all(w -> isfinite(w) && w >= 0, observation_weights) &&
            any(>(0), observation_weights) ||
            throw(ArgumentError("observation weights must be finite, nonnegative, and not all zero"))
    end

    bw = bandwidth isa Real ? fill(Float64(bandwidth), n_vars) : Float64.(bandwidth)
    length(bw) == n_vars ||
        throw(DimensionMismatch("bandwidth has length $(length(bw)); expected $n_vars"))

    effective_bw = Vector{Float64}(undef, n_vars)
    @inbounds for j in 1:n_vars
        scale_j = Float64(scales[j])
        if !isfinite(scale_j) || scale_j <= 0.0
            scale_j = 1.0
        end
        isfinite(bw[j]) && bw[j] > 0.0 ||
            throw(ArgumentError("bandwidths must be finite and positive"))
        effective_bw[j] = bw[j] * scale_j
    end

    logw = Vector{Float64}(undef, n_obs)
    max_logw = -Inf
    @inbounds for i in 1:n_obs
        dist_sq = 0.0
        @simd for j in 1:n_vars
            d = (Float64(X_data[j, i]) - Float64(x_eval[j])) / effective_bw[j]
            dist_sq += d * d
        end
        lw = -0.5 * dist_sq
        if observation_weights !== nothing
            lw += log(Float64(observation_weights[i]))
        end
        logw[i] = lw
        max_logw = max(max_logw, lw)
    end

    # GAUSS keeps only observations whose raw product-of-pdfn weight is
    # positive. Raw weights are needed only for that filter and the rank test.
    log_norm = 0.5 * n_vars * log(2pi)
    gauss_keep = rank_rule === :gauss ?
        [exp(logw[i] - log_norm) > 0.0 for i in 1:n_obs] : nothing
    if gauss_keep !== nothing && !any(gauss_keep)
        # GAUSS would fail on an empty selection; use the scale-free fallback.
        gauss_keep = nothing
    end

    weights = Vector{Float64}(undef, n_obs)
    weight_sum = 0.0
    weighted_y = 0.0
    @inbounds for i in 1:n_obs
        wi = gauss_keep === nothing || gauss_keep[i] ? exp(logw[i] - max_logw) : 0.0
        yi = Float64(Y_data[i])
        weights[i] = wi
        weight_sum += wi
        weighted_y += wi * yi
    end
    fallback = weighted_y / weight_sum

    gauss_rank = -1
    if rank_rule === :gauss
        z = zeros(n_vars + 1, n_vars + 1)
        row = Vector{Float64}(undef, n_vars + 1)
        @inbounds for i in 1:n_obs
            raw_w = exp(logw[i] - log_norm)
            raw_w > 0.0 || continue
            row[1] = 1.0
            for j in 1:n_vars
                row[j + 1] = Float64(X_data[j, i])
            end
            for b in 1:(n_vars + 1), a in 1:(n_vars + 1)
                z[a, b] += raw_w * row[a] * row[b]
            end
        end
        gauss_rank = count(>(gauss_svdtol), svdvals(z))
        if gauss_rank < n_vars + 1
            diagnostics = LLRegDiagnostics(true, gauss_rank, n_vars + 1)
            return return_diagnostics ? (fallback, diagnostics) : fallback
        end
    end

    # Centering makes coefficient 1 the prediction at x_eval. SVD is used
    # because local designs are often nearly singular near state-space edges.
    Z_weighted = Matrix{Float64}(undef, n_obs, n_vars + 1)
    y_weighted = Vector{Float64}(undef, n_obs)
    @inbounds for i in 1:n_obs
        sqrt_w = sqrt(weights[i])
        Z_weighted[i, 1] = sqrt_w
        for j in 1:n_vars
            Z_weighted[i, j + 1] =
                sqrt_w * (Float64(X_data[j, i]) - Float64(x_eval[j]))
        end
        y_weighted[i] = sqrt_w * Float64(Y_data[i])
    end

    fit = svd(Z_weighted; full = false)
    if isempty(fit.S)
        diagnostics = LLRegDiagnostics(true, rank_rule === :gauss ? gauss_rank : 0,
                                       n_vars + 1)
        return return_diagnostics ? (fallback, diagnostics) : fallback
    end
    tol = max(size(Z_weighted)...) * eps(Float64) * maximum(fit.S)
    effective_rank = count(>(tol), fit.S)
    reported_rank = rank_rule === :gauss ? gauss_rank : effective_rank
    if effective_rank != n_vars + 1
        diagnostics = LLRegDiagnostics(true, reported_rank, n_vars + 1)
        return return_diagnostics ? (fallback, diagnostics) : fallback
    end

    coefficients = fit.V * ((transpose(fit.U) * y_weighted) ./ fit.S)
    prediction = coefficients[1]
    used_fallback = !isfinite(prediction)
    value = used_fallback ? fallback : prediction
    diagnostics = LLRegDiagnostics(used_fallback, reported_rank, n_vars + 1)
    return return_diagnostics ? (value, diagnostics) : value
end

"""
    wllreg(x_eval, bandwidth, X_data, Y_data, observation_weights; kwargs...)

Observation-weighted counterpart of GAUSS `wllreg`, using the same column-wise
data layout as `llreg`. Weights multiply the Gaussian kernel. Unlike the
original unguarded inverse, a singular design uses the weighted-mean fallback.
This helper is not used by the original BBL driver's estimation path.
"""
wllreg(x_eval, bandwidth, X_data, Y_data, observation_weights; kwargs...) =
    llreg(x_eval, bandwidth, X_data, Y_data;
          observation_weights = observation_weights, kwargs...)

end # module LLReg
