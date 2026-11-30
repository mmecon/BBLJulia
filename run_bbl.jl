"""Synthetic, end-to-end BBL point-estimation driver."""

using BBLJulia
using Printf
using Random

function _print_stages(est)
    println("Stage diagnostics")
    for name in sort!(collect(keys(est.diagnostics)); by = string)
        diagnostic = est.diagnostics[name]
        detail = isempty(diagnostic.message) ? "" : " — $(diagnostic.message)"
        println("  $(rpad(string(name), 20)) $(diagnostic.status)$detail")
    end
end

"""
    run_synthetic(; mode=:smoke, seed=20260712, output_dir=..., cfg_overrides=(;))

Simulate one industry, estimate every BBL stage, and save both a TOML summary
and a serialized checkpoint. `mode=:smoke` is a pipeline check, not a recovery
study. `mode=:paper` uses the configured paper-scale simulation counts.
"""
function run_synthetic(; mode::Symbol = :smoke,
                       seed::Integer = 20260712,
                       output_dir::AbstractString = joinpath(@__DIR__, "results", "synthetic"),
                       cfg_overrides::NamedTuple = (;),
                       dgp = nothing,
                       verbose::Bool = true)
    mode in (:smoke, :paper) || throw(ArgumentError("mode must be :smoke or :paper"))
    defaults = mode === :smoke ?
        (numtimes = 120, nentrysim = 300) :
        (numtimes = 300,)
    cfg = get_params(; merge(defaults, cfg_overrides)...)
    ni_md = mode === :smoke ? 60 : cfg.ni
    nsim_md = mode === :smoke ? 200 : cfg.nsim
    ineq_max_states = mode === :smoke ? 16 : 24
    ineq_nsim = mode === :smoke ? 20 : 30
    ineq_nper = mode === :smoke ? 20 : 24

    master = MersenneTwister(seed)
    simulation_seed = rand(master, UInt64)
    estimation_seed = rand(master, UInt64)
    println("BBL synthetic run: mode=$mode, periods=$(cfg.numtimes), seed=$seed")

    dgp_config = dgp === nothing ? BBLJulia.DGPSim.DGPParams(
        scrap_value = cfg.phi,
        init_state = fill(min(10, cfg.kmax), cfg.rlnfirms),
    ) : dgp
    sim = BBLJulia.DGPSim.simulate_dgp(
        cfg; rng = MersenneTwister(simulation_seed), dgp = dgp_config,
    )
    est = estimate_from_sim(
        sim, cfg;
        rng = MersenneTwister(estimation_seed),
        verbose,
        ni_md,
        nsim_md,
        nsim_entry = cfg.nentrysim,
        ineq_max_states,
        ineq_nsim,
        ineq_nper,
    )

    mkpath(output_dir)
    estimate_path = save_estimate(
        joinpath(output_dir, "point_estimate.toml"), est;
        metadata = Dict(
            "source" => "synthetic",
            "mode" => String(mode),
            "master_seed" => string(seed),
            "simulation_seed" => string(simulation_seed),
            "estimation_seed" => string(estimation_seed),
            "julia_version" => string(VERSION),
        ),
    )
    checkpoint_path = save_checkpoint(
        joinpath(output_dir, "complete_run.jls"),
        (; schema_version = 1, cfg, mode, seed, simulation_seed,
         estimation_seed, dgp = dgp_config, sim, est),
    )

    _print_stages(est)
    println("Parameters")
    for (name, value) in zip(BBLJulia.Estimation.PACK_NAMES, pack_params(est))
        @printf("  %-12s %12.6f\n", name, value)
    end
    println("Saved:\n  $estimate_path\n  $checkpoint_path")
    est.ok || error("estimation failed: $(est.message); inspect $estimate_path")
    return (; cfg, sim, est, estimate_path, checkpoint_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_synthetic()
end
