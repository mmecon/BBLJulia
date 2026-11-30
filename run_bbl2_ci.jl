"""Checkpointed subsampling and bootstrap/Monte Carlo inference driver."""

using BBLJulia
using Dates
using Printf
using Random

function _print_estimate(est)
    for (name, value) in zip(BBLJulia.Estimation.PACK_NAMES, pack_params(est))
        @printf("    %-12s %12.6f\n", name, value)
    end
    println("    status: ", est.ok ? "ok" : est.message)
end

function _print_inference(res)
    summary = summarize(res)
    println("    method=$(res.method), success=$(res.nbs_success)/$(res.nbs_requested)")
    for j in eachindex(summary.names)
        @printf("    %-12s mean=%10.5f sd=%10.5f CI=[%10.5f,%10.5f] n=%d\n",
                summary.names[j], summary.mean[j], summary.sd[j],
                summary.ci_lo[j], summary.ci_hi[j], summary.effective_n[j])
    end
    isempty(res.rejection_reasons) || println("    rejections: ", res.rejection_reasons)
end

"""
    run_inference(sample, cfg; method=:auto, seed=20260712, ...)

Run a point estimate, contiguous-block subsampling, and either a moving-block
empirical bootstrap or a Monte Carlo sampling experiment. Pass `sample=nothing`
only for `method=:monte_carlo`; otherwise pass one fixed `BBLData` path.
"""
function run_inference(sample, cfg;
                       method::Symbol = :auto,
                       seed::Integer = 20260712,
                       nrep::Integer = cfg.nbs,
                       nsubsamples::Integer = cfg.nsubsamples,
                       block_length::Integer = cfg.bootstrap_block_length,
                       subsample_length::Integer = cfg.subsamplen,
                       ni_md::Integer = cfg.ni,
                       nsim_md::Integer = cfg.nsim,
                       replication_mode::Symbol = :extended,
                       demand_method::Symbol = :iv,
                       demand_cluster = :time,
                       cost_structure::Symbol = :symmetric,
                       min_first_stage_f::Union{Nothing,Real} = 10.0,
                       fail_on_weak_first_stage::Bool = sample isa BBLData,
                       output_dir::AbstractString = joinpath(@__DIR__, "results", "inference"),
                       verbose::Bool = true)
    selected = method === :auto ? (sample === nothing ? :monte_carlo : :empirical) : method
    selected in (:monte_carlo, :empirical) || throw(ArgumentError(
        "method must be :auto, :monte_carlo, or :empirical",
    ))
    selected === :empirical && sample === nothing && throw(ArgumentError(
        "empirical inference requires a fixed BBLData sample",
    ))
    sample !== nothing && !(sample isa BBLData || sample isa BBLJulia.DGPSim.SimulationData) &&
        throw(ArgumentError("sample must be BBLData, SimulationData, or nothing"))

    master = MersenneTwister(seed)
    simulation_seed = rand(master, UInt64)
    point_seed = rand(master, UInt64)
    subsample_seed = rand(master, UInt64)
    replication_seed = rand(master, UInt64)
    dgp_config = BBLJulia.DGPSim.DGPParams(
        scrap_value = cfg.phi,
        init_state = fill(min(10, cfg.kmax), cfg.rlnfirms),
    )
    observed_sample = sample === nothing ?
        BBLJulia.DGPSim.simulate_dgp(
            cfg; rng = MersenneTwister(simulation_seed), dgp = dgp_config,
        ) : sample
    data = observed_sample isa BBLData ? observed_sample : observed_sample.data
    data.rlnfirms == cfg.rlnfirms && data.kmax == cfg.kmax &&
        data.numtimes == cfg.numtimes || throw(ArgumentError(
            "sample dimensions must match cfg.rlnfirms, cfg.kmax, and cfg.numtimes",
        ))

    println("BBL inference: method=$selected, replications=$nrep, seed=$seed")
    point = observed_sample isa BBLData ?
        estimate_from_data(
            observed_sample, cfg;
            rng = MersenneTwister(point_seed), verbose,
            ni_md = Int(ni_md), nsim_md = Int(nsim_md),
            require_external_instruments = true,
            replication_mode, demand_method, demand_cluster, cost_structure,
            min_first_stage_f, fail_on_weak_first_stage,
        ) :
        estimate_from_sim(
            observed_sample, cfg;
            rng = MersenneTwister(point_seed), verbose,
            ni_md = Int(ni_md), nsim_md = Int(nsim_md),
            replication_mode, demand_method, demand_cluster, cost_structure,
            min_first_stage_f, fail_on_weak_first_stage,
        )
    println("Point estimate")
    _print_estimate(point)

    mkpath(output_dir)
    point_path = save_estimate(
        joinpath(output_dir, "point_estimate.toml"), point;
        metadata = Dict(
            "method" => String(selected), "seed" => string(seed),
            "simulation_seed" => string(simulation_seed),
            "point_seed" => string(point_seed), "julia_version" => string(VERSION),
            "demand_method" => String(demand_method),
            "demand_cluster" => string(demand_cluster),
            "cost_structure" => String(cost_structure),
            "replication_mode" => string(replication_mode),
            "min_first_stage_f" => min_first_stage_f === nothing ?
                                   "disabled" : min_first_stage_f,
            "fail_on_weak_first_stage" => fail_on_weak_first_stage,
        ),
    )
    point.ok || error("point estimation failed; inspect $point_path")

    point_vector = pack_params(point)
    cutoffs = fill(Inf, length(point_vector))
    cutoffs[1:min(2, length(cfg.maxbdiff))] .= cfg.maxbdiff[1:min(2, length(cfg.maxbdiff))]
    sub = subsample_se(
        observed_sample, cfg;
        nsubsamples = Int(nsubsamples),
        subsamplen = Int(subsample_length),
        rng = MersenneTwister(subsample_seed),
        point_est = point_vector,
        maxbdiff = cutoffs,
        verbose,
        ni_md = Int(ni_md),
        nsim_md = Int(nsim_md),
        replication_mode,
        demand_method,
        demand_cluster,
        cost_structure,
        min_first_stage_f,
        fail_on_weak_first_stage,
    )
    println("Subsampling: accepted=$(sub.n_accepted)/$(sub.n_attempted), " *
            "rejection_rate=$(round(sub.rejection_rate, digits=3))")

    checkpoint_path = joinpath(output_dir, "replication_checkpoint.jls")
    res = if selected === :monte_carlo
        monte_carlo_ci(
            cfg;
            nbs = Int(nrep),
            simulate_fn = (c, r) -> BBLJulia.DGPSim.simulate_dgp(
                c; rng = r, dgp = BBLJulia.DGPSim.DGPParams(
                    scrap_value = c.phi,
                    init_state = fill(min(10, c.kmax), c.rlnfirms),
                ),
            ),
            rng = MersenneTwister(replication_seed),
            verbose,
            checkpoint_path,
            ni_md = Int(ni_md),
            nsim_md = Int(nsim_md),
            replication_mode,
            demand_method,
            demand_cluster,
            cost_structure,
            min_first_stage_f,
            fail_on_weak_first_stage,
        )
    else
        empirical_bootstrap(
            observed_sample, cfg;
            nboot = Int(nrep),
            block_length = Int(block_length),
            rng = MersenneTwister(replication_seed),
            verbose,
            checkpoint_path,
            ni_md = Int(ni_md),
            nsim_md = Int(nsim_md),
            replication_mode,
            demand_method,
            demand_cluster,
            cost_structure,
            min_first_stage_f,
            fail_on_weak_first_stage,
        )
    end
    println("Inference summary")
    _print_inference(res)
    summary_path = BBLJulia.BootstrapCI.save_bootstrap(
        joinpath(output_dir, "inference_summary.toml"), res,
    )
    complete_path = save_checkpoint(
        joinpath(output_dir, "complete_run.jls"),
        (; schema_version = 1, created_at = now(), cfg, selected, seed,
         simulation_seed, point_seed, subsample_seed, replication_seed,
         demand_method, demand_cluster, cost_structure, min_first_stage_f,
         fail_on_weak_first_stage, point, sub, res),
    )
    println("Saved:\n  $point_path\n  $summary_path\n  $checkpoint_path\n  $complete_path")
    return (; cfg, point, subsample = sub, inference = res,
            point_path, summary_path, checkpoint_path, complete_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = get_params(numtimes = 120, nentrysim = 300, nbs = 6,
                     nsubsamples = 5, subsamplen = 60,
                     bootstrap_block_length = 12)
    run_inference(nothing, cfg;
        method = :monte_carlo, nrep = 6, nsubsamples = 5,
        ni_md = 60, nsim_md = 200)
end
