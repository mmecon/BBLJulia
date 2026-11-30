module ExactW

using LinearAlgebra, SparseArrays
using ..BBLStateSpace
using ..WProc: WSimParams, _validate_simulation_inputs, _entry_probability

export exact_policy_value, exact_wvector

# Sparse factorization can occasionally leave an unexpectedly large residual.
# Bellman iteration is a contraction for this substochastic transition matrix;
# use it to repair the value, preserving the original residual acceptance test.
function _refine_policy_value!(V,P,R,beta)
    residual=maximum(abs.(V-R-beta*(P*V)))
    residual<=1e-9*max(1,maximum(abs,V)) && return V
    scratch=similar(V)
    for _ in 1:10000
        mul!(scratch,P,V)
        @. V=R+beta*scratch
        residual=maximum(abs.(V-R-beta*(P*V)))
        residual<=1e-12*max(1,maximum(abs,V)) && return V
    end
    error("exact policy solve failed its Bellman residual check: $residual")
end

"""Finite-state policy evaluation with the timing of `libwproc.c`.

Returns discounted [profit, investment, scrap-indicator] coefficients at every
state/focal-rank pair. Rows are `(state_code-1)*N + rank`. `horizon=nothing`
solves the infinite-horizon system; a positive integer uses zero terminal value.
The exact backend removes simulation noise, not first-stage estimation error.
"""
function exact_policy_value(p::WSimParams, altinvest::Real=0.0, altexit::Real=0.0;
                            horizon::Union{Nothing,Int}=nothing)
    nf, nw = p.rlnfirms, size(p.predinvest,2)
    binom = gen_binom_matrix(nf,p.kmax)
    _validate_simulation_inputs(p,binom)
    horizon === nothing || horizon > 0 || throw(ArgumentError("horizon must be positive"))
    isfinite(altinvest) && isfinite(altexit) || throw(ArgumentError("shifts must be finite"))
    length(p.entryllrg) in (nw,num_states(nf-1,p.kmax)) ||
        throw(DimensionMismatch("entry probabilities have the wrong length"))
    all(isfinite,p.entryllrg) || throw(ArgumentError("entry probabilities must be finite"))
    nf <= 8 || throw(ArgumentError("exact enumeration supports at most eight firm slots"))
    rr, cc, vv = Int[], Int[], Float64[]
    R = zeros(nf*nw,3)
    a,delta = p.invparams[1:2]
    for w in 1:nw
        state = decode(w,binom,nf)
        for focal in 1:nf
            state[focal] == 0 && continue
            row = (w-1)*nf+focal
            firstexit = findfirst(j -> state[j]>0 &&
                p.predexit[j,w]+(j==focal ? altexit : 0)>0.5,1:nf)
            lastalive = firstexit === nothing ? nf : firstexit-1
            if focal > lastalive
                R[row,3] = 1
                continue
            end
            x = max.(p.predinvest[:,w],0)
            x[focal] = max(p.predinvest[focal,w]+altinvest,0)
            R[row,1],R[row,2] = p.newprofit[focal,w],x[focal]
            alive = [j for j in 1:lastalive if state[j]>0]
            wentry = copy(state)
            wentry[lastalive+1:end] .= 0
            ep = wentry[end]==0 ? _entry_probability(p,wentry,binom) : 0.0
            success = a .* x ./ (1 .+ a .* x)
            for shock in 0:1, mask in 0:(2^length(alive)-1), entered in 0:1
                prob = (shock==1 ? delta : 1-delta)*(entered==1 ? ep : 1-ep)
                prob==0 && continue
                next = zeros(Int,nf)
                for (m,j) in enumerate(alive)
                    up = (mask >> (m-1)) & 1
                    prob *= up==1 ? success[j] : 1-success[j]
                    next[j] = clamp(state[j]+up-shock,1,p.kmax)
                end
                prob==0 && continue
                # Preserve the original C entrant boundary convention.
                entered==1 && (next[end]=p.entry_k-shock)
                nextfocal = sort_and_track!(next,focal)
                nextw = encode(next,binom,nf)
                push!(rr,row); push!(cc,(nextw-1)*nf+nextfocal); push!(vv,prob)
            end
        end
    end
    P = sparse(rr,cc,vv,nf*nw,nf*nw)
    V = if horizon === nothing
        (I-p.betad*P)\R
    else
        value,scratch = zeros(size(R)),similar(R)
        for _ in 1:horizon
            mul!(scratch,P,value)
            @. value = R + p.betad*scratch
        end
        value
    end
    all(isfinite,V) || error("nonfinite exact policy value")
    if horizon === nothing
        _refine_policy_value!(V,P,R,p.betad)
    end
    return V
end

"""Exact counterpart of `compute_wvector`, reusing solves for repeated shifts."""
function exact_wvector(altinvest,altexit,states,focal,p::WSimParams;
                       horizon::Union{Nothing,Int}=nothing)
    n = length(states)
    0 < n == length(focal) == length(altinvest) == length(altexit) ||
        throw(DimensionMismatch("nonempty inequality design arrays must have equal lengths"))
    binom = gen_binom_matrix(p.rlnfirms,p.kmax)
    rows = Int[]
    for (state,me) in zip(states,focal)
        1 <= me <= p.rlnfirms && state[me]>0 ||
            throw(ArgumentError("focal rank must be active"))
        push!(rows,(encode(state,binom,p.rlnfirms)-1)*p.rlnfirms+me)
    end
    baseline = exact_policy_value(p;horizon)
    W = zeros(n,3)
    groups = Dict{Tuple{Float64,Float64},Vector{Int}}()
    for i in 1:n
        key = (Float64(altinvest[i]),Float64(altexit[i]))
        push!(get!(groups,key,Int[]),i)
    end
    for ((ai,ae),indices) in groups
        ai==0 && ae==0 && continue
        alternative = exact_policy_value(p,ai,ae;horizon)
        for i in indices
            W[i,:] .= baseline[rows[i],:] .- alternative[rows[i],:]
        end
    end
    return W
end
end
