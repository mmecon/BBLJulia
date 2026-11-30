"""Discrete-time MPE solver with optional GAUSS-output comparison."""

using BBLJulia
using Printf
using Statistics

function _compare_field(name::AbstractString, candidate, reference)
    a = vec(Float64.(candidate))
    b = vec(Float64.(reference))
    mask = isfinite.(a) .& isfinite.(b)
    any(mask) || return println(@sprintf("  %-14s no finite overlap", name))
    difference = a[mask] .- b[mask]
    correlation = length(difference) > 1 && std(a[mask]) > 0 && std(b[mask]) > 0 ?
        cor(a[mask], b[mask]) : NaN
    @printf("  %-14s max|diff|=%10.5f mean|diff|=%10.5f corr=% .6f n=%d\n",
            name, maximum(abs.(difference)), mean(abs.(difference)),
            correlation, length(difference))
end

"""
    run_pakes_mcguire(; cfg=get_params(), compare_reference=true,
                       equilibrium_dir=nothing, output_dir=...)

Solve the discrete-time MPE, reject non-convergence, optionally compare with
the original GAUSS equilibrium outputs, and save a serialized result.
"""
function run_pakes_mcguire(;
        cfg = get_params(),
        tol::Float64 = 1e-4,
        maxiter::Integer = 500,
        damp::Float64 = 0.3,
        compare_reference::Bool = true,
        equilibrium_dir::Union{Nothing,AbstractString} = nothing,
        output_dir::AbstractString = joinpath(@__DIR__, "results", "dt_mpe"),
        verbose::Bool = true)
    println("Discrete-time MPE: firms=$(cfg.rlnfirms), kmax=$(cfg.kmax), states=$(cfg.wmax)")
    elapsed = @elapsed result = BBLJulia.PakesMcGuire.solve_mpe(
        cfg; tol, maxiter = Int(maxiter), damp, verbose,
    )
    println("converged=$(result.converged), iterations=$(result.iter), " *
            "residual=$(result.max_diff), elapsed=$(round(elapsed, digits=2))s")

    comparison_directory = nothing
    if compare_reference
        comparison_directory = find_equilibrium_dir(
            equilibrium_dir; nfirms = cfg.rlnfirms,
        )
        if comparison_directory === nothing
            @warn "GAUSS reference outputs not found; comparison skipped. Set BBL_EQUIL_DIR or pass equilibrium_dir."
        else
            reference = load_equilibrium(
                comparison_directory, cfg.rlnfirms, cfg.wmax,
            )
            BBLJulia.LoadEquil.validate_equilibrium_calibration(reference, cfg)
            println("Reference comparison: $comparison_directory")
            _compare_field("value", result.v, reference.v)
            _compare_field("investment", result.x, reference.x)
            _compare_field("success prob", result.p_success, reference.p)
            _compare_field("entry prob", result.isentry, reference.isentry)
            _compare_field("profit", result.profit, reference.profit)
            _compare_field("share", result.share, reference.share)
            _compare_field("price", result.sprice, reference.sprice)
            _compare_field("quantity", result.squant, reference.squant)
            reference_exit = reference.v .== cfg.phi
            agreement = count(result.isexit .== reference_exit)
            @printf("  exit agreement %d / %d\n", agreement, length(reference_exit))
        end
    end

    mkpath(output_dir)
    output_path = save_checkpoint(
        joinpath(output_dir, "dt_mpe.jls"),
        (; schema_version = 1, cfg, result, tol, maxiter, damp,
         comparison_directory, julia_version = string(VERSION)),
    )
    println("Saved: $output_path")
    result.converged || error("DT MPE did not converge; result retained at $output_path")
    return (; cfg, result, comparison_directory, output_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_pakes_mcguire()
end
