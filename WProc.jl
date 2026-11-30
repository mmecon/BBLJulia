module WProc

using Random
using LinearAlgebra
using Statistics
import Optim
using ..BBLTypes
using ..BBLStateSpace
using ..MomentIdentification: moment_identification

export WSimParams, WmakerBuffers, MDDiagnostics, wmaker, compute_wvector,
       wmd_objective, estimate_md_params

"""
    WmakerBuffers(nper, nsim, nf)

Preallocated scratch space for `wmaker`. Reusing a single buffer across the
outer `ni` loop in `compute_wvector` removes ~1.5 MiB of per-call alloc.
"""
struct WmakerBuffers
    investdraws::Array{Float64, 3}   # (nper, nsim, nf)
    outsidedraws::Matrix{Float64}    # (nper, nsim)
    entrydraws::Matrix{Float64}      # (nper, nsim)
    betadp::Vector{Float64}          # (nper,)
    wret::Matrix{Float64}            # (nsim, 3)
    wthis::Vector{Int}
    wtrans::Vector{Int}
    wentry::Vector{Int}
    xx::Vector{Float64}
end

function WmakerBuffers(nper::Int, nsim::Int, nf::Int, betad::Float64)
    WmakerBuffers(
        Array{Float64, 3}(undef, nper, nsim, nf),
        Matrix{Float64}(undef, nper, nsim),
        Matrix{Float64}(undef, nper, nsim),
        [betad^(i - 1) for i in 1:nper],
        Matrix{Float64}(undef, nsim, 3),
        Vector{Int}(undef, nf),
        Vector{Int}(undef, nf),
        Vector{Int}(undef, nf),
        Vector{Float64}(undef, nf),
    )
end

"""
    WSimParams

Bundle of everything `wmaker` needs. Names mirror Gauss `wproc_c.prg` /
`libwproc.c` globals.
"""
struct WSimParams
    rlnfirms::Int
    kmax::Int
    entry_k::Int
    nsim::Int
    nper::Int
    betad::Float64
    invparams::Vector{Float64}   # [a, delta]
    predinvest::Matrix{Float64}  # (rlnfirms × wmax)
    predexit::Matrix{Float64}    # (rlnfirms × wmax)
    newprofit::Matrix{Float64}   # (rlnfirms × wmax)
    # Official GAUSS convention: length wmax, populated at states ending in
    # zero. Legacy compact wmax2 vectors remain accepted by `_entry_probability`.
    entryllrg::Vector{Float64}
end

struct MDDiagnostics
    converged::Bool
    n_starts::Int
    n_nonzero::Int
    n_binding::Int
    binding_share::Float64
    weak_identification::Bool
    objective_by_start::Vector{Float64}
    loading_rank::Int
    active_loading_rank::Int
    min_curvature::Float64
    curvature_ratio::Float64
    low_binding_share::Bool
end

function _validate_simulation_inputs(p::WSimParams, binom::Matrix{Int})
    p.rlnfirms >= 2 || throw(ArgumentError("rlnfirms must be at least two"))
    p.kmax >= 1 || throw(ArgumentError("kmax must be positive"))
    p.nsim > 0 && p.nper > 0 || throw(ArgumentError("nsim and nper must be positive"))
    0 < p.betad < 1 || throw(ArgumentError("betad must lie in (0,1)"))
    1 <= p.entry_k <= p.kmax || throw(ArgumentError("entry_k must lie in 1:kmax"))
    length(p.invparams) >= 2 && p.invparams[1] >= 0 && 0 <= p.invparams[2] <= 1 ||
        throw(ArgumentError("invparams must contain a>=0 and delta in [0,1]"))
    wmax = BBLStateSpace.num_states(p.rlnfirms, p.kmax)
    expected = (p.rlnfirms, wmax)
    size(p.predinvest) == expected || throw(DimensionMismatch("predinvest must have size $expected"))
    size(p.predexit) == expected || throw(DimensionMismatch("predexit must have size $expected"))
    size(p.newprofit) == expected || throw(DimensionMismatch("newprofit must have size $expected"))
    all(isfinite, p.predinvest) && all(x -> x >= 0, p.predinvest) ||
        throw(ArgumentError("predinvest must be finite and nonnegative"))
    all(isfinite, p.predexit) || throw(ArgumentError("predexit must be finite"))
    all(isfinite, p.newprofit) || throw(ArgumentError("newprofit must be finite"))
    size(binom, 1) >= p.rlnfirms + p.kmax + 1 ||
        throw(DimensionMismatch("binomial encoding table is too small"))
    return nothing
end

@inline function _entry_probability(p::WSimParams,
                                    state::AbstractVector{<:Integer},
                                    binom::Matrix{Int})
    full_size = BBLStateSpace.num_states(p.rlnfirms, p.kmax)
    compact_size = BBLStateSpace.num_states(p.rlnfirms - 1, p.kmax)
    if length(p.entryllrg) == full_size
        idx = BBLStateSpace.encode(state, binom, p.rlnfirms)
        return clamp(p.entryllrg[idx], 0.0, 1.0)
    elseif length(p.entryllrg) == compact_size
        state[end] == 0 || return 0.0
        idx = BBLStateSpace.encode(@view(state[1:p.rlnfirms - 1]),
                                   binom, p.rlnfirms - 1)
        return clamp(p.entryllrg[idx], 0.0, 1.0)
    end
    throw(DimensionMismatch("entryllrg must have length $full_size (official full-state convention) or $compact_size (legacy compact convention); got $(length(p.entryllrg))"))
end

"""
    wmaker(altinvest, altexit, startingstate, startme, p, binom; rng) -> (meanw, sdw)

Port of Gauss `wmaker_c` (wproc_c.prg:13-29) / `wsim` (libwproc.c:92-204).

Simulates `p.nsim` forward paths of length `p.nper`, under the *estimated*
policy (policy=0) and the *alternative* policy (policy=1). Returns

    wret[s, :] = sum_t (profit_real - profit_alt) per period,
                 split into three components:
                 [1] static profit, [2] investment, [3] scrap value when exited.

`meanw` (length 3) and `sdw` (3×3) are the sample mean/covariance of `wret`.
"""
function wmaker(altinvest::Float64,
                altexit::Float64,
                startingstate::Vector{Int},
                startme::Int,
                p::WSimParams,
                binom::Matrix{Int};
                rng::AbstractRNG = Random.default_rng(),
                buf::Union{Nothing, WmakerBuffers} = nothing)

    _validate_simulation_inputs(p, binom)
    isfinite(altinvest) && isfinite(altexit) ||
        throw(ArgumentError("alternative policy shifts must be finite"))
    nf = p.rlnfirms
    length(startingstate) == nf || throw(DimensionMismatch("startingstate length must equal rlnfirms"))
    issorted(startingstate; rev = true) ||
        throw(ArgumentError("startingstate must be sorted in descending order"))
    all(k -> 0 <= k <= p.kmax, startingstate) ||
        throw(ArgumentError("startingstate must lie in 0:kmax"))
    1 <= startme <= nf && startingstate[startme] > 0 ||
        throw(ArgumentError("startme must identify an active firm"))
    b = buf === nothing ? WmakerBuffers(p.nper, p.nsim, nf, p.betad) : buf

    # Common random numbers across the two policy replays (variance reduction)
    rand!(rng, b.investdraws)
    rand!(rng, b.outsidedraws)
    rand!(rng, b.entrydraws)

    investdraws  = b.investdraws
    outsidedraws = b.outsidedraws
    entrydraws   = b.entrydraws
    betadp       = b.betadp
    wret         = b.wret
    fill!(wret, 0.0)

    wthis  = b.wthis
    wtrans = b.wtrans
    wentry = b.wentry
    xx     = b.xx

    for s in 1:p.nsim
        for policy in 0:1
            sign = policy == 0 ? 1.0 : -1.0

            wthis .= startingstate
            me = startme

            for i in 1:p.nper
                me == -1 && break

                # The C implementation resets this cascade every period. Once
                # one rank exits, all lower ranks exit in that period only.
                exited_flag = false

                w = BBLStateSpace.encode(wthis, binom, nf)

                # Predicted investment, adjusted by alt policy for "me"
                @inbounds for j in 1:nf
                    xx[j] = p.predinvest[j, w]
                end
                if me > 0
                    xx[me] += policy * altinvest
                end
                @inbounds for j in 1:nf
                    if xx[j] < 0.0
                        xx[j] = 0.0
                    end
                end

                og = outsidedraws[i, s] < p.invparams[2]
                @inbounds for j in 1:nf
                    wentry[j] = wthis[j]
                end

                # Investment + global-shock transition
                @inbounds for j in 1:nf
                    if wthis[j] > 0
                        a_inv = p.invparams[1] * xx[j]
                        p_success = a_inv / (1.0 + a_inv)
                        up   = investdraws[i, s, j] < p_success ? 1 : 0
                        down = og ? 1 : 0
                        nxt  = wthis[j] + up - down
                        if nxt > p.kmax
                            nxt = p.kmax
                        end
                        # libwproc.c:151 — floor at 1 only when wthis[j]==1 (protects
                        # active firms from dropping to 0 via the global shock).
                        if nxt < 1 && wthis[j] == 1
                            nxt = 1
                        end
                        wtrans[j] = nxt
                    else
                        wtrans[j] = 0
                    end
                end

                # Exit (libwproc.c:154-159). The alt-exit shift applies only to "me".
                @inbounds for j in 1:nf
                    if wthis[j] > 0
                        exit_idx = p.predexit[j, w] +
                                   (j == me ? policy * altexit : 0.0)
                        if exit_idx > 0.5 || exited_flag
                            wtrans[j] = 0
                            wentry[j] = 0
                            exited_flag = true
                            if j == me
                                me = -1
                            end
                        end
                    end
                end

                # Accumulate profit differences
                if me > 0
                    wret[s, 1] += sign * p.newprofit[me, w] * betadp[i]
                    wret[s, 2] += sign * xx[me] * betadp[i]
                else
                    wret[s, 3] += sign * betadp[i]
                end

                # Entry into last slot (libwproc.c:181-185)
                if me != -1 && wtrans[nf] == 0
                    prob_entry = _entry_probability(p, wentry, binom)
                    if entrydraws[i, s] < prob_entry
                        wtrans[nf] = p.entry_k - (og ? 1 : 0)
                    end
                end

                # Reorder state, track "me"
                if me != -1
                    wthis .= wtrans
                    me = BBLStateSpace.sort_and_track!(wthis, me)
                end
            end  # period
        end  # policy
    end  # sim

    meanw = vec(mean(wret, dims = 1))
    centered = wret .- transpose(meanw)
    sdw = (transpose(centered) * centered) ./ p.nsim

    return meanw, sdw
end

"""
    compute_wvector(altinvest, altexit, states, me_list, p, binom; rng)
        -> (wvector, simsigma)

Run `wmaker` over `ni` starting (state, me) pairs. Returns:
- `wvector :: Matrix (ni × 3)`: row i is `meanw` from path i.
- `simsigma :: Matrix (3 × 3)`: averaged per-path `sdw`, divided by `nsim`
  (so it is an estimate of Var(meanw_i)).
"""
function compute_wvector(altinvest::Vector{Float64},
                         altexit::Vector{Float64},
                         states::Vector{Vector{Int}},
                         me_list::Vector{Int},
                         p::WSimParams,
                         binom::Matrix{Int};
                         rng::AbstractRNG = Random.default_rng())

    ni = length(altinvest)
    ni > 0 || throw(ArgumentError("at least one alternative policy is required"))
    ni == length(altexit) == length(states) == length(me_list) ||
        throw(DimensionMismatch("alternative shifts, states, and focal ranks must have equal length"))
    _validate_simulation_inputs(p, binom)

    wvector = zeros(ni, 3)
    # Draw one seed per inequality before threading. Therefore inequality i
    # receives the same random stream for every thread count and schedule.
    nth = Threads.maxthreadid()
    seeds = rand(rng, UInt64, ni)
    thread_bufs = [WmakerBuffers(p.nper, p.nsim, p.rlnfirms, p.betad) for _ in 1:nth]
    simsigma_by_i = Array{Float64, 3}(undef, ni, 3, 3)

    Threads.@threads for i in 1:ni
        tid = Threads.threadid()
        rng_i = MersenneTwister(seeds[i])
        mw, sdw = wmaker(altinvest[i], altexit[i], states[i], me_list[i], p, binom;
                         rng = rng_i, buf = thread_bufs[tid])
        @inbounds wvector[i, :] .= mw
        @inbounds simsigma_by_i[i, :, :] .= sdw
    end

    simsigma = zeros(3, 3)
    # Fixed-order reduction also removes thread-count-dependent roundoff.
    for i in 1:ni
        @inbounds simsigma .+= @view simsigma_by_i[i, :, :]
    end
    simsigma ./= (ni * p.nsim)
    return wvector, simsigma
end

"""
    wmd_objective(b, wvector) -> Float64

Port of Gauss `wmd` (wproc_c.prg:33-42).

    t = wvector * [1; b[1]; b[2]]
    return sum_i (t_i < 0) * t_i^2

Penalizes violations where real policy does *not* dominate the alternative.
"""
@inline function wmd_objective(b::AbstractVector{<:Real},
                               wvector::AbstractMatrix{<:Real})
    acc = 0.0
    @inbounds for i in 1:size(wvector, 1)
        t = wvector[i, 1] + b[1] * wvector[i, 2] + b[2] * wvector[i, 3]
        if t < 0.0
            acc += t * t
        end
    end
    return acc
end

"""
    estimate_md_params(wvector; b0, iterations, n_starts, bounds,
                       return_diagnostics=false)

Minimize `wmd_objective` over the GAUSS coefficient convention
`(b_xi, phi)`, where `b_xi < 0`. Multiple bounded Nelder-Mead starts protect
against the flat regions of the sum-of-squared-violations objective.

Drops rows of `wvector` that are all zero (Gauss main.prg:199-200).

With `return_diagnostics=true`, returns `(b, fval, diagnostics)`; otherwise the
historical `(b, fval)` return is preserved.

Inspect `diagnostics.weak_identification` before using a low-level result.
Loading rank and violated-moment curvature screen for unidentified payoff
directions; a large violation share is not sufficient. The high-level estimator
rejects flagged results, and exact-fit regions are conservatively flagged too.
`min_binding_share` controls a separate `low_binding_share` fit diagnostic;
it does not by itself reject an independently curved criterion.
"""
function estimate_md_params(wvector::AbstractMatrix{<:Real};
                            b0::AbstractVector{<:Real} = [-1.0, 6.0],
                            iterations::Int = 250,
                            ftol::Float64 = 1e-4,
                            n_starts::Int = 6,
                            lower::AbstractVector{<:Real} = [-20.0, 0.0],
                            upper::AbstractVector{<:Real} = [-1e-8, 30.0],
                            starts::Union{Nothing, AbstractVector} = nothing,
                            rng::AbstractRNG = MersenneTwister(2026),
                            min_binding_share::Float64 = 0.05,
                            return_diagnostics::Bool = false)
    size(wvector, 2) == 3 ||
        throw(DimensionMismatch("wvector must have exactly three columns"))
    length(b0) == length(lower) == length(upper) == 2 ||
        throw(DimensionMismatch("b0, lower, and upper must have length two"))
    n_starts >= 1 || throw(ArgumentError("n_starts must be positive"))
    iterations > 0 || throw(ArgumentError("iterations must be positive"))
    ftol > 0 || throw(ArgumentError("ftol must be positive"))
    0 <= min_binding_share <= 1 ||
        throw(ArgumentError("min_binding_share must lie in [0,1]"))
    all(isfinite, wvector) || throw(ArgumentError("wvector must be finite"))
    all(Float64.(lower) .< Float64.(upper)) ||
        throw(ArgumentError("each lower bound must be below its upper bound"))

    # Select nonzero rows (main.prg:199-200)
    keep = [maximum(abs.(@view wvector[i, :])) != 0.0 for i in 1:size(wvector, 1)]
    wv = Matrix{Float64}(wvector[keep, :])

    lo = Float64.(lower)
    hi = Float64.(upper)
    interior_lo = lo .+ 1e-10 .* max.(1.0, abs.(lo))
    interior_hi = hi .- 1e-10 .* max.(1.0, abs.(hi))
    sanitize(x) = clamp.(Float64.(x), interior_lo, interior_hi)

    candidate_starts = Vector{Vector{Float64}}()
    push!(candidate_starts, sanitize(b0))
    if starts !== nothing
        for candidate in starts
            length(candidate) == 2 ||
                throw(DimensionMismatch("every MD start must have length two"))
            push!(candidate_starts, sanitize(candidate))
        end
    end
    while length(candidate_starts) < n_starts
        push!(candidate_starts, interior_lo .+
              rand(rng, 2) .* (interior_hi .- interior_lo))
    end
    resize!(candidate_starts, n_starts)

    obj = b -> wmd_objective(b, wv)
    objective_by_start = fill(Inf, length(candidate_starts))
    convergence_by_start = falses(length(candidate_starts))
    best_b = sanitize(b0)
    best_obj = obj(best_b)
    best_converged = false

    for i in eachindex(candidate_starts)
        result = try
            Optim.optimize(
                obj, lo, hi, candidate_starts[i],
                Optim.Fminbox(Optim.NelderMead()),
                Optim.Options(iterations = iterations, f_reltol = ftol,
                              show_trace = false),
            )
        catch
            nothing
        end
        result === nothing && continue
        candidate_b = sanitize(Optim.minimizer(result))
        # Some derivative-free Fminbox/Nelder-Mead versions report a point a
        # few ulps outside the box. Project before evaluating or returning.
        value = obj(candidate_b)
        objective_by_start[i] = value
        convergence_by_start[i] = Optim.converged(result)
        if isfinite(value) && value < best_obj
            best_obj = value
            best_b = candidate_b
            best_converged = convergence_by_start[i]
        elseif i == 1 && isfinite(value) && value == best_obj
            best_b = candidate_b
            best_converged = convergence_by_start[i]
        end
    end

    n_binding = 0
    @inbounds for i in 1:size(wv, 1)
        t = wv[i, 1] + best_b[1] * wv[i, 2] + best_b[2] * wv[i, 3]
        n_binding += t < 0.0
    end
    n_nonzero = size(wv, 1)
    binding_share = n_nonzero == 0 ? 0.0 : n_binding / n_nonzero
    moments = wv * [1.0; best_b]
    identification = moment_identification(wv[:, 2:3], moments)
    diagnostics = MDDiagnostics(
        best_converged, length(candidate_starts), n_nonzero,
        n_binding, binding_share,
        identification.weak_identification,
        objective_by_start,
        identification.loading_rank, identification.active_loading_rank,
        identification.min_curvature, identification.curvature_ratio,
        binding_share < min_binding_share,
    )

    return return_diagnostics ? (best_b, best_obj, diagnostics) : (best_b, best_obj)
end

end # module WProc
