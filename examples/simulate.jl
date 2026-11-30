# Small reproducible panel simulation; not an estimation/recovery exercise.
using BBLJulia, Random

cfg = get_params(
    rlnfirms=2, kmax=5, entry_k=3, numtimes=20,
    subsamplen=10, bootstrap_block_length=5,
    nsim=2, nentrysim=2, nper=2, nbs=1, nsubsamples=1,
)
sim = BBLJulia.DGPSim.simulate_dgp(cfg;
    rng=MersenneTwister(20261129),
    dgp=BBLJulia.DGPSim.DGPParams(
        init_state=[3, 0], demand_sigma=0.1, supply_cost_scale=0.2,
    ),
)
validate_panel(sim.data)
println("Validated synthetic panel")
println(panel_diagnostics(sim.data))
