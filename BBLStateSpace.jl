module BBLStateSpace

export num_states, gen_binom_matrix, encode, decode, decode!, decode2, decode2!,
       rescale, sort_and_track!

"""
    num_states(n_firms, kmax) -> Int

Number of *sorted* industry states (weakly decreasing vectors) of length `n_firms`
with entries in `0:kmax`.

This is the combinations-with-repetition count:

    binomial(kmax + n_firms, n_firms)
"""
@inline function num_states(n_firms::Integer, kmax::Integer)
    n_firms < 0 && throw(ArgumentError("n_firms must be nonnegative, got $n_firms"))
    kmax < 0 && throw(ArgumentError("kmax must be nonnegative, got $kmax"))
    return Int(binomial(Int(kmax) + Int(n_firms), Int(n_firms)))
end

# ==============================================================================
# 1. Initialization
# ==============================================================================
function gen_binom_matrix(rlnfirms::Int, kmax::Int)
    rlnfirms >= 1 || throw(ArgumentError("rlnfirms must be positive"))
    kmax >= 0 || throw(ArgumentError("kmax must be nonnegative"))
    dim = rlnfirms + kmax + 1
    binom = zeros(Int, dim, dim + 1)
    
    for i in 1:dim
        binom[i, i+1] = 1
    end
    
    for i in 2:dim
        for j in 2:i
            binom[i, j] = binom[i-1, j] + binom[i-1, j-1]
        end
    end
    return binom
end

# ==============================================================================
# 2. State Mapping
# ==============================================================================

# Encodes a SORTED state vector into a linear index
function encode(ntuple::AbstractVector{<:Integer}, binom::Matrix{Int}, rlnfirms::Int)
    length(ntuple) == rlnfirms || throw(DimensionMismatch(
        "state length $(length(ntuple)) does not equal rlnfirms=$rlnfirms",
    ))
    kmax = size(binom, 1) - rlnfirms - 1
    kmax >= 0 || throw(DimensionMismatch("binomial table is too small"))
    code = 1
    previous = typemax(Int)
    for i in 1:rlnfirms
        digit = ntuple[i]
        0 <= digit <= kmax || throw(ArgumentError(
            "state component $digit lies outside 0:$kmax",
        ))
        digit <= previous || throw(ArgumentError(
            "state must be weakly descending; got $ntuple",
        ))
        previous = digit
        row_idx = digit + rlnfirms + 1 - i
        col_idx = digit + 1
        
        if row_idx > size(binom, 1) || col_idx > size(binom, 2)
            error("Encode bounds error: state=$ntuple")
        end
        code += binom[row_idx, col_idx]
    end
    return code
end

# Decodes linear index into FULL state vector (length = rlnfirms)
function decode(code_val::Int, binom::Matrix{Int}, rlnfirms::Int)
    kmax = size(binom, 1) - rlnfirms - 1
    max_code = num_states(rlnfirms, kmax)
    1 <= code_val <= max_code || throw(ArgumentError(
        "state code $code_val lies outside 1:$max_code",
    ))
    code = code_val - 1
    ntuple = zeros(Int, rlnfirms)
    
    for i in 1:rlnfirms
        digit = 0
        while true
            row_chk = digit + rlnfirms - i + 2
            col_chk = digit + 2
            if row_chk > size(binom, 1) || col_chk > size(binom, 2)
                break
            end
            
            if binom[row_chk, col_chk] <= code
                digit += 1
            else
                break
            end
        end
        ntuple[i] = digit
        
        row_sub = digit + rlnfirms - i + 1
        col_sub = digit + 1
        code -= binom[row_sub, col_sub]
    end
    return ntuple
end

"""
    decode!(out, code_val, binom, rlnfirms) -> out

In-place version of `decode` to avoid per-call allocations.
"""
function decode!(out::Vector{Int}, code_val::Int, binom::Matrix{Int}, rlnfirms::Int)
    length(out) == rlnfirms || throw(DimensionMismatch(
        "decode! output must have length rlnfirms",
    ))
    kmax = size(binom, 1) - rlnfirms - 1
    1 <= code_val <= num_states(rlnfirms, kmax) || throw(ArgumentError(
        "state code $code_val is outside the full state space",
    ))
    code = code_val - 1

    @inbounds for i in 1:rlnfirms
        digit = 0
        while true
            row_chk = digit + rlnfirms - i + 2
            col_chk = digit + 2
            if row_chk > size(binom, 1) || col_chk > size(binom, 2)
                break
            end

            if binom[row_chk, col_chk] <= code
                digit += 1
            else
                break
            end
        end
        out[i] = digit

        row_sub = digit + rlnfirms - i + 1
        col_sub = digit + 1
        code -= binom[row_sub, col_sub]
    end

    return out
end

# Decodes into SUB-state (length = nfirms - 1)
function decode2(code_val::Int, binom::Matrix{Int}, nfirms::Int)
    nfirms >= 2 || throw(ArgumentError("nfirms must be at least two for decode2"))
    kmax = size(binom, 1) - nfirms - 1
    1 <= code_val <= num_states(nfirms - 1, kmax) || throw(ArgumentError(
        "compact state code $code_val is outside the state space",
    ))
    code = code_val - 1
    ntuple = zeros(Int, nfirms - 1)
    
    for i in 1:(nfirms - 1)
        digit = 0
        while true
            row_chk = digit + nfirms - i + 1
            col_chk = digit + 2
            if row_chk > size(binom, 1) || col_chk > size(binom, 2)
                break
            end
            
            if binom[row_chk, col_chk] <= code
                digit += 1
            else
                break
            end
        end
        ntuple[i] = digit
        row_sub = digit + nfirms - i
        col_sub = digit + 1
        code -= binom[row_sub, col_sub]
    end
    return ntuple
end

"""
    decode2!(out, code_val, binom, nfirms) -> out

In-place version of `decode2` to avoid per-call allocations.
"""
function decode2!(out::Vector{Int}, code_val::Int, binom::Matrix{Int}, nfirms::Int)
    length(out) == nfirms - 1 || throw(DimensionMismatch(
        "decode2! output must have length nfirms - 1",
    ))
    kmax = size(binom, 1) - nfirms - 1
    1 <= code_val <= num_states(nfirms - 1, kmax) || throw(ArgumentError(
        "compact state code $code_val is outside the state space",
    ))
    code = code_val - 1

    @inbounds for i in 1:(nfirms - 1)
        digit = 0
        while true
            row_chk = digit + nfirms - i + 1
            col_chk = digit + 2
            if row_chk > size(binom, 1) || col_chk > size(binom, 2)
                break
            end

            if binom[row_chk, col_chk] <= code
                digit += 1
            else
                break
            end
        end
        out[i] = digit

        row_sub = digit + nfirms - i
        col_sub = digit + 1
        code -= binom[row_sub, col_sub]
    end

    return out
end

# ==============================================================================
# 3. Utilities
# ==============================================================================

# Map discrete k ∈ {0,...,kmax} to "quality" w
function rescale(ntuple)
    return ntuple .* 1.5 .- 25.0
end

"""
    rescale!(out, k_state) -> out

In-place version of `rescale` to avoid per-call allocations.
"""
function rescale!(out::Vector{Float64}, ntuple::Vector{Int})
    @assert length(out) == length(ntuple) "rescale! output must match input length"
    @inbounds for i in eachindex(ntuple)
        out[i] = ntuple[i] * 1.5 - 25.0
    end
    return out
end

"""
    sort_and_track!(state, me_idx)

Sorts `state` descending using insertion sort.
Tracks the movement of the firm originally at `me_idx`.
"""
function sort_and_track!(state::Vector{Int}, me_idx::Int)
    n = length(state)
    @inbounds for i in 2:n
        val = state[i]
        is_me = (i == me_idx)
        
        j = i - 1
        while j >= 1 && state[j] < val
            state[j+1] = state[j]
            if me_idx == j
                me_idx = j + 1
            end
            j -= 1
        end
        state[j+1] = val
        if is_me
            me_idx = j + 1
        end
    end
    return me_idx
end

end # module BBLStateSpace
