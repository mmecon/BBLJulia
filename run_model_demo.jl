"""Compact demonstration of the public `BBLModel` API."""

using BBLJulia

function run_model_demo(;
        method::Symbol = :dt,
        cfg_overrides::NamedTuple = (;),
        seed::Integer = 20260712,
        simulate_horizon::Float64 = 100.0,
        output_dir::AbstractString = joinpath(@__DIR__, "results", "model_demo"),
        verbose::Bool = false)
    method in (:dt, :ct, :both) || throw(ArgumentError("method must be :dt, :ct, or :both"))
    model = BBLModel(; cfg_overrides...)
    solve!(model; method, verbose)
    describe(model)
    method === :both && compare(model)

    log = if method in (:ct, :both)
        initial = fill(min(10, model.cfg.kmax), model.cfg.rlnfirms)
        simulated = simulate(
            model; T = simulate_horizon, start_state = initial, seed = Int(seed),
        )
        println("CT event-log rows=$(length(simulated.times)), seed=$seed")
        simulated
    else
        nothing
    end

    mkpath(output_dir)
    output_path = save_checkpoint(
        joinpath(output_dir, "model_demo.jls"),
        (; schema_version = 1, method, seed, cfg = model.cfg,
         ctcfg = model.ctcfg, dt = model.dt, ct = model.ct, log,
         julia_version = string(VERSION)),
    )
    println("Saved: $output_path")
    return (; model, log, output_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_model_demo()
end
