"""Inspect optional equilibrium output files from the original GAUSS archive."""

using BBLJulia
using Printf
using Statistics

function _field_stats(io::IO, name::AbstractString, values; unit::AbstractString = "")
    flat = vec(Float64.(values))
    finite = filter(isfinite, flat)
    isempty(finite) && return @printf(io, "  %-10s shape=%-12s no finite values\n",
                                      name, string(size(values)))
    suffix = isempty(unit) ? "" : "  [$unit]"
    @printf(io,
        "  %-10s shape=%-12s min=%10.4f max=%10.4f mean=%10.4f median=%10.4f n=%d%s\n",
        name, string(size(values)), minimum(finite), maximum(finite),
        mean(finite), median(finite), length(finite), suffix)
end

"""
    inspect_gauss_files(; equilibrium_dir=nothing, cfg=get_params(), io=stdout)

Resolve the three GAUSS output files from an explicit directory or
`ENV["BBL_EQUIL_DIR"]`, validate their lengths, and print field summaries.
"""
function inspect_gauss_files(;
        equilibrium_dir::Union{Nothing,AbstractString} = nothing,
        cfg = get_params(),
        io::IO = stdout)
    directory = find_equilibrium_dir(
        equilibrium_dir; nfirms = cfg.rlnfirms, required = true,
    )
    eq = load_equilibrium(directory, cfg.rlnfirms, cfg.wmax)
    println(io, "GAUSS equilibrium directory: $directory")

    println(io, "\nbmarkov.$(cfg.rlnfirms)ot")
    _field_stats(io, "v", eq.v; unit = "present value, firm × state")
    _field_stats(io, "x", eq.x; unit = "investment, firm × state")
    _field_stats(io, "p", eq.p; unit = "investment-success probability")
    _field_stats(io, "isentry", eq.isentry; unit = "entry probability")
    @printf(io, "  v == phi exit cells: %d / %d\n",
            count(==(cfg.phi), eq.v), length(eq.v))

    println(io, "\nbconsur.$(cfg.rlnfirms)f")
    _field_stats(io, "profit", eq.profit; unit = "static profit")
    _field_stats(io, "csurplus", eq.csurplus; unit = "consumer surplus")
    _field_stats(io, "share", eq.share; unit = "market share")
    _field_stats(io, "pmcmargm", eq.pmcmargm; unit = "mean price-cost margin")
    _field_stats(io, "concentm", eq.concentm; unit = "concentration")

    println(io, "\nbqp.$(cfg.rlnfirms)f")
    _field_stats(io, "sprice", eq.sprice; unit = "price")
    _field_stats(io, "squant", eq.squant; unit = "quantity")
    return (; directory, equilibrium = eq, cfg)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || throw(ArgumentError(
        "usage: julia --project=. inspect_gauss_files.jl [equilibrium_directory]",
    ))
    directory = isempty(ARGS) ? nothing : only(ARGS)
    inspect_gauss_files(; equilibrium_dir = directory)
end
