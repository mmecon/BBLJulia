module LoadEquil

using SHA, TOML

export load_equilibrium, EquilibriumData, find_equilibrium_dir,
       equilibrium_files, validate_equilibrium_calibration

# Calibration of the supplied three-firm archive, verified against params.prg.
# Recognize its contents, not a mutable path or filename.
const REFERENCE_CALIBRATION = (
    rlnfirms = 3, kmax = 20, mc = 3.0, M = 5.0, wstar = 5.0,
    income = 6.0, alpha = 1.5, beta = 0.1, phi = 6.0,
    x_entryl = 7.0, x_entryh = 11.0, entry_k = 7, betad = 0.925,
    delta = 0.7, a = 1.25, state_scale = 1.5, state_intercept = -25.0,
)
const REFERENCE_SHA256 = (
    "bc8b01440939d7945f90849461020ec8369ab641f4ae2599859404b94882dea5",
    "6462c0d400bb6a01e9fa5a53c68dbf85fc0e72ce77fd2f24deac1a0228f78e73",
    "4725c0bc53ffbe792f739b6ea3ed97a8ffdb5060f25a82bd5ad7b6bce9aa9fca",
)

function _load_calibration(dir, files)
    hashes = map(name -> bytes2hex(open(sha256, joinpath(dir, name))), files)
    hashes == REFERENCE_SHA256 && return REFERENCE_CALIBRATION
    manifest = joinpath(dir, "equilibrium_calibration.toml")
    isfile(manifest) || return nothing # Inspection remains possible without provenance.
    metadata = TOML.parsefile(manifest)
    recorded = get(metadata, "sha256", Dict())
    all(get(recorded, name, "") == hash for (name, hash) in zip(files, hashes)) ||
        throw(ArgumentError("equilibrium calibration manifest hashes do not match the loaded files"))
    values = get(metadata, "calibration", Dict())
    missing = [key for key in keys(REFERENCE_CALIBRATION) if !haskey(values, string(key))]
    isempty(missing) || throw(ArgumentError("equilibrium calibration manifest is missing: $(join(missing, ", "))"))
    get(values, "investment_cost", nothing) == 1.0 &&
        get(values, "entry_cost_distribution", nothing) == "uniform" ||
        throw(ArgumentError("reference validation requires investment_cost=1 and entry_cost_distribution=\"uniform\""))
    return NamedTuple{keys(REFERENCE_CALIBRATION)}(
        Tuple(values[string(key)] for key in keys(REFERENCE_CALIBRATION)))
end

equilibrium_files(nfirms::Integer; prefix::AbstractString = "b") = (
    "$(prefix)markov.$(nfirms)ot",
    "$(prefix)consur.$(nfirms)f",
    "$(prefix)qp.$(nfirms)f",
)

"""
    find_equilibrium_dir([explicit]; nfirms=3, prefix="b", required=false)

Locate the optional Gauss reference outputs portably. An explicit path is
authoritative: missing files never cause a fallback to a different archive.
Otherwise search `ENV["BBL_EQUIL_DIR"]`, the repository sibling `../BBLcode`,
and `pwd()/BBLcode`. A directory is returned only when all three files exist.
"""
function find_equilibrium_dir(explicit::Union{Nothing,AbstractString} = nothing;
                              nfirms::Int = 3,
                              prefix::AbstractString = "b",
                              required::Bool = false)
    candidates = String[]
    if explicit !== nothing
        candidate = expanduser(String(explicit))
        files = equilibrium_files(nfirms; prefix)
        all(name -> isfile(joinpath(candidate, name)), files) && return abspath(candidate)
        required && throw(ArgumentError("explicit equilibrium directory lacks required files: $candidate"))
        return nothing
    end
    haskey(ENV, "BBL_EQUIL_DIR") && push!(candidates, expanduser(ENV["BBL_EQUIL_DIR"]))
    push!(candidates, normpath(joinpath(@__DIR__, "..", "BBLcode")))
    push!(candidates, normpath(joinpath(pwd(), "BBLcode")))
    files = equilibrium_files(nfirms; prefix)
    for candidate in unique(candidates)
        isdir(candidate) || continue
        all(name -> isfile(joinpath(candidate, name)), files) || continue
        return abspath(candidate)
    end
    required && throw(ArgumentError(
        "Gauss equilibrium files $(join(files, ", ")) were not found. " *
        "Set BBL_EQUIL_DIR or pass an explicit directory.",
    ))
    return nothing
end

"""
    EquilibriumData

Pakes–McGuire MPE solution loaded from the Gauss-era `BBLcode` binaries.

Matrix layout matches Julia's convention `(rlnfirms × wmax)` (one column per
industry state), which is what the rest of the pipeline expects. The Gauss
files store `(wmax × rlnfirms)` in row-major ASCII; we transpose on load.
"""
struct EquilibriumData
    # From b-markov.<n>ot
    v::Matrix{Float64}        # Value function (rlnfirms × wmax)
    x::Matrix{Float64}        # Investment (rlnfirms × wmax)
    p::Matrix{Float64}        # Transition prob (rlnfirms × wmax)
    isentry::Vector{Float64}  # Entry prob per state (wmax,)

    # From b-consur.<n>f
    profit::Matrix{Float64}   # Firm profits (rlnfirms × wmax)
    csurplus::Vector{Float64} # Consumer surplus (wmax,)
    share::Matrix{Float64}    # Market shares (rlnfirms × wmax)
    pmcmargm::Vector{Float64} # Price/MC margin (wmax,)
    concentm::Vector{Float64} # Concentration ratio (wmax,)

    # From b-qp.<n>f
    squant::Matrix{Float64}   # Quantity (rlnfirms × wmax)
    sprice::Matrix{Float64}   # Price (rlnfirms × wmax)

    calibration::Union{Nothing,NamedTuple}
end

# Existing in-memory construction remains available; simulation requires an
# explicit calibration declaration for such fixtures/custom solver output.
EquilibriumData(v, x, p, isentry, profit, csurplus, share, pmcmargm,
                concentm, squant, sprice; calibration = nothing) =
    EquilibriumData(v, x, p, isentry, profit, csurplus, share, pmcmargm,
                    concentm, squant, sprice, calibration)

"""Reject structural parameters that differ from the loaded equilibrium.

Sampling, bandwidth, optimization, and simulation settings may change. Unknown
files require `equilibrium_calibration.toml` with `[calibration]` and `[sha256]`
tables. This records provenance; it does not certify the custom solver itself.
"""
function validate_equilibrium_calibration(eq::EquilibriumData, cfg)
    eq.calibration === nothing && throw(ArgumentError(
        "equilibrium calibration is unknown; supply equilibrium_calibration.toml tied to the file SHA-256 hashes"))
    mismatches = String[]
    for key in keys(REFERENCE_CALIBRATION)
        hasproperty(eq.calibration, key) || throw(ArgumentError("equilibrium calibration is missing $key"))
        expected, actual = getproperty(eq.calibration, key), getproperty(cfg, key)
        expected isa Real && isfinite(expected) ||
            throw(ArgumentError("equilibrium calibration $key must be a finite number"))
        isapprox(actual, expected; atol = 1e-12, rtol = 1e-12) ||
            push!(mismatches, "$key: requested $actual, equilibrium $expected")
    end
    isempty(mismatches) || throw(ArgumentError(
        "configuration does not match the loaded equilibrium ($(join(mismatches, "; "))). Load an equilibrium solved for these primitives."))
    return eq.calibration
end

# Parse whitespace-separated doubles from an ASCII file (Gauss `load x[]`).
function _parse_ascii_doubles(path::AbstractString)
    isfile(path) || throw(ArgumentError("equilibrium file does not exist: $path"))
    txt = read(path, String)
    toks = split(txt)
    out = Vector{Float64}(undef, length(toks))
    @inbounds for i in eachindex(toks)
        out[i] = try
            parse(Float64, toks[i])
        catch
            throw(ArgumentError("invalid floating-point token $(repr(toks[i])) in $path"))
        end
    end
    all(isfinite, out) || throw(ArgumentError("nonfinite value in equilibrium file $path"))
    return out
end

# Gauss `reshape(flat, wmax, nfirms)` is row-major (row 1 = flat[1..nfirms]).
# Produce a Julia matrix indexed (firm, state) = (rlnfirms × wmax).
function _row_major_reshape_transpose(flat::AbstractVector{Float64},
                                      wmax::Int, nfirms::Int)
    out = Matrix{Float64}(undef, nfirms, wmax)
    @inbounds for r in 1:wmax
        base = (r - 1) * nfirms
        for c in 1:nfirms
            out[c, r] = flat[base + c]
        end
    end
    return out
end

"""
    load_equilibrium(dir, rlnfirms, wmax; prefix="b") -> EquilibriumData

Mirrors the Gauss `loadequil` procedure in `BBLcode/main.prg:311-348`.
"""
function load_equilibrium(dir::AbstractString, rlnfirms::Int, wmax::Int;
                          prefix::AbstractString = "b")
    nf = rlnfirms

    # b-markov.<n>ot: v, x, p each wmax*rlnfirms, then isentry wmax.
    markov_path = joinpath(dir, "$(prefix)markov.$(nf)ot")
    flat = _parse_ascii_doubles(markov_path)
    n_mat = wmax * nf
    expected = 3 * n_mat + wmax
    length(flat) == expected ||
        error("Expected $expected doubles in $markov_path, got $(length(flat))")
    v = _row_major_reshape_transpose(@view(flat[1:n_mat]), wmax, nf)
    x = _row_major_reshape_transpose(@view(flat[n_mat+1 : 2n_mat]), wmax, nf)
    p = _row_major_reshape_transpose(@view(flat[2n_mat+1 : 3n_mat]), wmax, nf)
    isentry = Vector{Float64}(flat[3n_mat+1 : end])

    # b-consur.<n>f: profit (wmax,nf), csurplus (wmax), share (wmax,nf),
    # pmcmargm (wmax), concentm (wmax).
    consur_path = joinpath(dir, "$(prefix)consur.$(nf)f")
    flat = _parse_ascii_doubles(consur_path)
    expected = 2 * n_mat + 3 * wmax
    length(flat) == expected ||
        error("Expected $expected doubles in $consur_path, got $(length(flat))")
    off = 0
    profit = _row_major_reshape_transpose(@view(flat[off+1 : off+n_mat]), wmax, nf); off += n_mat
    csurplus = Vector{Float64}(flat[off+1 : off+wmax]); off += wmax
    share = _row_major_reshape_transpose(@view(flat[off+1 : off+n_mat]), wmax, nf); off += n_mat
    pmcmargm = Vector{Float64}(flat[off+1 : off+wmax]); off += wmax
    concentm = Vector{Float64}(flat[off+1 : off+wmax])

    # b-qp.<n>f: squant (wmax,nf), sprice (wmax,nf).
    qp_path = joinpath(dir, "$(prefix)qp.$(nf)f")
    flat = _parse_ascii_doubles(qp_path)
    expected = 2 * n_mat
    length(flat) == expected ||
        error("Expected $expected doubles in $qp_path, got $(length(flat))")
    squant = _row_major_reshape_transpose(@view(flat[1:n_mat]), wmax, nf)
    sprice = _row_major_reshape_transpose(@view(flat[n_mat+1:end]), wmax, nf)

    calibration = _load_calibration(dir, equilibrium_files(nf; prefix))
    return EquilibriumData(v, x, p, isentry, profit, csurplus,
                           share, pmcmargm, concentm, squant, sprice; calibration)
end

function load_equilibrium(rlnfirms::Int, wmax::Int;
                          dir::Union{Nothing,AbstractString} = nothing,
                          prefix::AbstractString = "b")
    resolved = find_equilibrium_dir(dir; nfirms = rlnfirms, prefix, required = true)
    return load_equilibrium(resolved, rlnfirms, wmax; prefix)
end

end # module
