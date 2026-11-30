# Controlled payoff-stage substitutions following the expanded recovery check.
using Serialization, TOML, Dates
include(joinpath(@__DIR__, "run_bbl_equil.jl"))

function run_payoff_diagnostics(input_dir; seeds = [2026, 2027, 2028])
    out = mktempdir(joinpath(@__DIR__, "results"); prefix = "payoff_diagnostics_", cleanup = false)
    println("Payoff diagnostic outputs: $out")
    records = Dict{String,Any}[]
    for seed in seeds
        base = deserialize(joinpath(input_dir, "baseline_$seed.jls"))
        cfg, eq = base.cfg, base.eq
        validate_equilibrium_calibration(eq, cfg)
        binom = gen_binom_matrix(cfg.rlnfirms, cfg.kmax)
        for (name, truth, nsim, nper) in (
            ("baseline", false, cfg.nsim, cfg.nper),
            ("true_inputs", true, cfg.nsim, cfg.nper),
            ("fitted_inputs_five_times_paths", false, 5 * cfg.nsim, cfg.nper),
            ("true_inputs_five_times_paths", true, 5 * cfg.nsim, cfg.nper),
            ("true_inputs_long_horizon", true, 5 * cfg.nsim, 2 * cfg.nper))
            println("seed=$seed scenario=$name")
            flush(stdout)
            wp = WSimParams(cfg.rlnfirms, cfg.kmax, cfg.entry_k, nsim, nper, cfg.betad,
                truth ? [cfg.a, cfg.delta] : [base.est_a, base.est_delta],
                truth ? eq.x : base.pol_invest,
                truth ? Float64.(isapprox.(eq.v, cfg.phi; atol = 1e-10, rtol = 1e-10)) : base.pol_exit,
                truth ? eq.profit : base.profit_matrix,
                truth ? eq.isentry : base.entry_policy_full)
            rng = MersenneTwister(base.md_seed)
            alt_inv, alt_exit = cfg.sd1 .* randn(rng, cfg.ni), cfg.sd2 .* randn(rng, cfg.ni)
            cells = findall(base.data.observed)
            states, focal = Vector{Vector{Int}}(), Int[]
            for i in 1:cfg.ni
                t, j = Tuple(rand(rng, cells))
                push!(states, Int.(base.data.dstate[t, :]))
                push!(focal, j)
            end
            wv, _ = compute_wvector(alt_inv, alt_exit, states, focal, wp, binom; rng)
            b, obj, d = estimate_md_params(wv; b0 = [-1.0, cfg.phi],
                rng = MersenneTwister(base.optimizer_seed), return_diagnostics = true)
            name == "baseline" && !isapprox(b, [-base.xi_est, base.phi_est]; atol = 1e-10, rtol = 1e-10) &&
                error("baseline did not reproduce; stop before interpreting substitutions")
            push!(records, Dict("seed" => seed, "scenario" => name,
                "nsim" => nsim, "nper" => nper, "xi" => -b[1], "phi" => b[2],
                "objective" => obj, "objective_at_truth" => wmd_objective([-1.0, cfg.phi], wv),
                "diagnostics" => BBLJulia.Estimation._toml_value(
                    Dict(string(k) => getproperty(d, k) for k in propertynames(d))),
                "wvector_rows" => [collect(row) for row in eachrow(wv)]))
            open(joinpath(out, "summary.toml"), "w") do io
                TOML.print(io, Dict("created_at" => string(now()),
                    "input_directory" => abspath(input_dir), "runs" => records))
            end
            println("xi=$(-b[1]), phi=$(b[2]), weak=$(d.weak_identification)")
        end
    end
    return (; output_dir = out, records)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("pass the directory produced by run_entry_diagnostics.jl")
    run_payoff_diagnostics(only(ARGS))
end
