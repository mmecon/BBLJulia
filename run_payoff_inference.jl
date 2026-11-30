# Empirical entry point for partially identified BBL payoff parameters.
using BBLJulia, Random

"""
    run_payoff_inference(data, cfg, design; output_dir, seed=20261021, kwargs...)

Run candidate-wise block-subsampling inference for (xi, phi), retaining the
entire confidence region even when point estimates are weakly identified.
The fixed `InequalityDesign` must be prespecified or come from a separate pilot.
Use external instruments for empirical demand estimation (the default).
"""
function run_payoff_inference(data::BBLData,cfg,design::InequalityDesign;
                              output_dir::AbstractString,seed::Integer=20261021,
                              xi_points::Int=101,phi_points::Int=121,kwargs...)
    ispath(output_dir) && throw(ArgumentError("output directory already exists"))
    result=payoff_confidence_region(data,cfg,design;rng=MersenneTwister(seed),kwargs...)
    result.metadata["seed"]=string(seed)
    path=save_confidence_region(output_dir,result;xi_points,phi_points)
    if result.ok
        pr=project_region(result.region;xi_points,phi_points)
        println("$(round(Int,100*(1-result.region.alpha)))% payoff confidence region")
        println("xi projection: ",pr.xi,"; phi projection: ",pr.phi)
        any(pr.touches_bounds) && println(
            "The region reaches a parameter-box boundary; expand that bound or report it as unresolved.")
        println("Projection intervals are outer hulls; use confidence_test for joint membership.")
    else
        println("No confidence region reported: ",result.message)
        for (block,reason) in sort(collect(result.failures))
            println("  block $block: $reason")
        end
    end
    println("Saved inference and diagnostics: ",path)
    return result
end

if abspath(PROGRAM_FILE)==@__FILE__
    println("Load this file and call run_payoff_inference(data, cfg, design; output_dir=...).")
    println("See docs/limitations.md for inference assumptions and the scope of validation.")
end
