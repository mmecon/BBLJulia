module MomentIdentification

using LinearAlgebra

export moment_identification

"""
Conservative local identification screen for affine payoff moments `g = c + Lθ`.
Check both the full loading matrix and the curvature supplied by strictly
violated moments. A zero or dependent payoff column cannot be identified by a
large violation share. Exact-fit/set-identified regions are flagged for further
analysis rather than certified as unique point estimates. These numerical
checks are not a claim of population identification.
"""
function moment_identification(L::AbstractMatrix, g::AbstractVector;
                               weight::Union{Nothing,AbstractMatrix} = nothing,
                               rtol::Real = 1e-8, atol::Real = 1e-10)
    n, p = size(L)
    length(g) == n || throw(DimensionMismatch("one moment per loading row is required"))
    all(isfinite, L) && all(isfinite, g) ||
        throw(ArgumentError("moments and parameter loadings must be finite"))
    if weight !== nothing
        size(weight) == (n, n) || throw(DimensionMismatch("moment weight must be n×n"))
        all(isfinite, weight) || throw(ArgumentError("moment weight must be finite"))
    end
    numerical_rank(A) = begin
        s = svdvals(Matrix{Float64}(A))
        isempty(s) ? 0 : count(>(max(atol, rtol * maximum(s))), s)
    end
    loading_rank = numerical_rank(L)
    active = findall(<(0.0), g)
    A = Matrix{Float64}(L[active, :])
    active_loading_rank = numerical_rank(A)
    H = weight === nothing ? 2 .* (A' * A) :
        2 .* (A' * weight[active, active] * A)
    eigenvalues = eigvals(Symmetric(H ./ max(n, 1)))
    min_curvature = isempty(eigenvalues) ? 0.0 : max(first(eigenvalues), 0.0)
    max_curvature = isempty(eigenvalues) ? 0.0 : max(last(eigenvalues), 0.0)
    curvature_ratio = max_curvature > 0 ? min_curvature / max_curvature : 0.0
    weak_identification = loading_rank < p || active_loading_rank < p ||
                          min_curvature <= atol^2 || curvature_ratio <= rtol
    return (; loading_rank, active_loading_rank, min_curvature,
              curvature_ratio, weak_identification)
end

end # module
