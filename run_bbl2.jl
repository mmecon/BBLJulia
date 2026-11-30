"""Empirical BBL point-estimation driver for an in-memory long table."""

using BBLJulia
using Printf
using Random

"""
    run_empirical(sample, cfg; data_options=(;), seed=20260712, output_dir=...)

Estimate one empirical market path. `sample` may be an already constructed
`BBLData` or a row table accepted by the `BBLData` adapter. The caller supplies
`cfg` explicitly so market size, income, discounting, state calibration, and
bandwidth choices cannot silently fall back to simulation defaults.

Example:

    include("run_bbl2.jl")
    data = BBLData(rows; demand_instruments=[:z], cost_shifters=[:w],
                   slot_mode=:dynamic, max_firms=3, kmax=20)
    cfg = get_params(rlnfirms=data.rlnfirms, kmax=data.kmax,
                     numtimes=data.numtimes, M=..., income=...,
                     state_scale=..., state_intercept=...)
    run_empirical(data, cfg)
"""
function run_empirical(sample, cfg;
                       data_options::NamedTuple = (;),
                       seed::Integer = 20260712,
                       output_dir::AbstractString = joinpath(@__DIR__, "results", "empirical"),
                       verbose::Bool = true,
                       replication_mode::Symbol = :extended,
                       require_external_instruments::Bool = true,
                       demand_method::Symbol = :iv,
                       demand_cluster = :time,
                       cost_structure::Symbol = :symmetric,
                       min_first_stage_f::Union{Nothing,Real} = 10.0,
                       fail_on_weak_first_stage::Bool = true,
                       ni_md::Integer = cfg.ni,
                       nsim_md::Integer = cfg.nsim,
                       nsim_entry::Integer = cfg.nentrysim,
                       ineq_max_states::Integer = 24,
                       ineq_nsim::Integer = 30,
                       ineq_nper::Integer = 24,
                       metadata::AbstractDict = Dict())
    data = sample isa BBLData ? sample : BBLData(sample; data_options...)
    validate_config(cfg)
    validate_panel(data)
    data.rlnfirms == cfg.rlnfirms || throw(ArgumentError(
        "cfg.rlnfirms=$(cfg.rlnfirms) but data has $(data.rlnfirms) model slots",
    ))
    data.kmax == cfg.kmax || throw(ArgumentError(
        "cfg.kmax=$(cfg.kmax) but data.kmax=$(data.kmax)",
    ))
    data.numtimes == cfg.numtimes || throw(ArgumentError(
        "cfg.numtimes=$(cfg.numtimes) but data has $(data.numtimes) periods",
    ))

    println("BBL empirical run: market=$(repr(data.market_id)), seed=$seed")
    println("Panel diagnostics: ", panel_diagnostics(data))
    est = estimate_from_data(
        data, cfg;
        rng = MersenneTwister(seed),
        verbose,
        replication_mode,
        ni_md = Int(ni_md),
        nsim_md = Int(nsim_md),
        nsim_entry = Int(nsim_entry),
        ineq_max_states = Int(ineq_max_states),
        ineq_nsim = Int(ineq_nsim),
        ineq_nper = Int(ineq_nper),
        require_external_instruments,
        demand_method,
        demand_cluster,
        cost_structure,
        min_first_stage_f,
        fail_on_weak_first_stage,
    )

    mkpath(output_dir)
    run_metadata = Dict{String,Any}(
        "source" => "empirical",
        "seed" => string(seed),
        "market_id" => string(data.market_id),
        "julia_version" => string(VERSION),
        "state_scale" => cfg.state_scale,
        "state_intercept" => cfg.state_intercept,
        "replication_mode" => string(replication_mode),
        "demand_method" => String(demand_method),
        "demand_cluster" => string(demand_cluster),
        "cost_structure" => String(cost_structure),
        "min_first_stage_f" => min_first_stage_f === nothing ? "disabled" : min_first_stage_f,
        "fail_on_weak_first_stage" => fail_on_weak_first_stage,
    )
    for (key, value) in metadata
        run_metadata[string(key)] = value
    end
    estimate_path = save_estimate(
        joinpath(output_dir, "point_estimate.toml"), est;
        metadata = run_metadata,
    )
    checkpoint_path = save_checkpoint(
        joinpath(output_dir, "complete_run.jls"),
        (; schema_version = 1, cfg, seed, panel = panel_diagnostics(data), est),
    )

    println("Stage diagnostics")
    for name in sort!(collect(keys(est.diagnostics)); by = string)
        diagnostic = est.diagnostics[name]
        detail = isempty(diagnostic.message) ? "" : " — $(diagnostic.message)"
        println("  $(rpad(string(name), 20)) $(diagnostic.status)$detail")
        isempty(diagnostic.metrics) || println("    ", diagnostic.metrics)
    end
    println("Parameters")
    for (name, value) in zip(BBLJulia.Estimation.PACK_NAMES, pack_params(est))
        @printf("  %-12s %12.6f\n", name, value)
    end
    println("Saved:\n  $estimate_path\n  $checkpoint_path")
    est.ok || error("estimation failed: $(est.message); inspect $estimate_path")
    return (; data, cfg, est, estimate_path, checkpoint_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(stderr, "run_bbl2.jl requires an in-memory empirical table or BBLData object.")
    println(stderr, "Use `include(\"run_bbl2.jl\")` and call `run_empirical(sample, cfg)`. ")
end
