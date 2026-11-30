"""Continuous-time equilibrium and persistent-ID event simulation driver."""

using BBLJulia
using Printf

"""
    run_ct_sim(; seed=20260712, T_end=500.0, output_dir=...)

Solve a converged CT MPE, simulate its event process with a recorded seed,
summarize events and exposure, and save a checkpoint.
"""
function run_ct_sim(;
        cfg_overrides::NamedTuple = (;),
        seed::Integer = 20260712,
        T_end::Float64 = 500.0,
        start_state = nothing,
        tol::Float64 = 1e-4,
        maxiter::Integer = 500,
        damp::Float64 = 0.3,
        output_dir::AbstractString = joinpath(@__DIR__, "results", "ct_sim"),
        verbose::Bool = false)
    model = BBLModel(; cfg_overrides...)
    solve!(model; method = :ct, tol, maxiter = Int(maxiter), damp, verbose)
    initial = start_state === nothing ?
        fill(min(10, model.cfg.kmax), model.cfg.rlnfirms) : Int.(start_state)
    log = simulate(model; T = T_end, start_state = initial, seed = Int(seed))

    counts = Dict{Symbol,Int}()
    for event in log.event
        counts[event] = get(counts, event, 0) + 1
    end
    println("CT simulation: T=$T_end, seed=$seed, rows=$(length(log.event))")
    for (event, count_event) in sort!(collect(counts); by = first)
        @printf("  %-10s %8d\n", string(event), count_event)
    end

    flow_by_id = Dict{Int,Float64}()
    for row in eachindex(log.times), rank in axes(log.flow_profit_firms, 2)
        firm_id = log.firm_ids_before[row, rank]
        firm_id > 0 || continue
        flow_by_id[firm_id] = get(flow_by_id, firm_id, 0.0) +
                              log.flow_profit_firms[row, rank]
    end
    println("Accumulated flow profit by persistent firm ID: ", flow_by_id)

    mkpath(output_dir)
    output_path = save_checkpoint(
        joinpath(output_dir, "ct_event_log.jls"),
        (; schema_version = 1, cfg = model.cfg, ctcfg = model.ctcfg,
         solution = model.ct, seed, T_end, start_state = initial, log,
         event_counts = counts, flow_by_id, julia_version = string(VERSION)),
    )
    println("Saved: $output_path")
    return (; model, log, event_counts = counts, flow_by_id, output_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_ct_sim()
end
