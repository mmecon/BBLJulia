"""Solve and compare the public discrete- and continuous-time model APIs."""

using BBLJulia

"""
    run_ct_mpe(; cfg_overrides=(;), output_dir=...)

Solve both equilibrium models with strict convergence checks, print their
summary/comparison, and save a serialized checkpoint. The CT model is an
extension; the rate mapping is not an empirical equivalence result.
"""
function run_ct_mpe(;
        cfg_overrides::NamedTuple = (;),
        tol::Float64 = 1e-4,
        maxiter::Integer = 500,
        damp::Float64 = 0.3,
        output_dir::AbstractString = joinpath(@__DIR__, "results", "ct_mpe"),
        verbose::Bool = true)
    model = BBLModel(; cfg_overrides...)
    elapsed = @elapsed solve!(
        model; method = :both, tol, maxiter = Int(maxiter), damp, verbose,
    )
    describe(model)
    compare(model)
    println("Elapsed: $(round(elapsed, digits=2))s")

    mkpath(output_dir)
    output_path = save_checkpoint(
        joinpath(output_dir, "dt_ct_mpe.jls"),
        (; schema_version = 1, cfg = model.cfg, ctcfg = model.ctcfg,
         dt = model.dt, ct = model.ct, tol, maxiter, damp,
         julia_version = string(VERSION)),
    )
    println("Saved: $output_path")
    return (; model, output_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_ct_mpe()
end
