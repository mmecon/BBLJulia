using Test
using Random
using BBLJulia

const BT = BBLJulia.BBLTypes
const BC = BBLJulia.BBLConfig
const BS = BBLJulia.BBLStateSpace
const BP = BBLJulia.BertrandProfitProc
const DG = BBLJulia.DGPSim
const PM = BBLJulia.PakesMcGuire
const CT = BBLJulia.ContinuousTime
const RG = BBLJulia.RegulatoryGames
const ES = BBLJulia.Estimation

@testset "active-product Bertrand market" begin
    cfg = BC.get_params(
        rlnfirms = 3, kmax = 10, entry_k = 5,
        numtimes = 8, subsamplen = 4, bootstrap_block_length = 4,
        nsim = 2, nentrysim = 2, nper = 2, nbs = 1, nsubsamples = 1,
    )
    p3 = BT.ModelParams(3, cfg.wmax, cfg.M, fill(cfg.mc, 3), cfg.income,
                        cfg.alpha, cfg.beta, cfg.wstar,
                        cfg.state_scale, cfg.state_intercept)
    w = BC.rescale([10, 0, 0], cfg)
    prices, shares, profits = BP.solve_market(
        w, p3; active_mask = Bool[true, false, false],
    )
    p1 = BT.ModelParams(1, BS.num_states(1, cfg.kmax), cfg.M, [cfg.mc],
                        cfg.income, cfg.alpha, cfg.beta, cfg.wstar,
                        cfg.state_scale, cfg.state_intercept)
    mono = BP.solve_market([w[1]], p1)
    @test prices[2:3] == [0.0, 0.0]
    @test shares[2:3] == [0.0, 0.0]
    @test profits[2:3] == [0.0, 0.0]
    @test prices[1] ≈ mono[1][1] atol = 1e-9
    @test shares[1] ≈ mono[2][1] atol = 1e-9
    @test profits[1] ≈ mono[3][1] atol = 1e-9
    @test_throws ArgumentError BP.solve_market(
        w, p3; demand_shock = [0.0, NaN, 0.0],
    )
    bad_wmax = BT.ModelParams(3, cfg.wmax - 1, cfg.M, fill(cfg.mc, 3),
                              cfg.income, cfg.alpha, cfg.beta, cfg.wstar,
                              cfg.state_scale, cfg.state_intercept)
    @test_throws ArgumentError BP.statprofs(bad_wmax, cfg.kmax)
end

@testset "DGP coherence and persistent transition IDs" begin
    cfg = BC.get_params(
        rlnfirms = 2, kmax = 5, entry_k = 3,
        numtimes = 8, subsamplen = 4, bootstrap_block_length = 4,
        nsim = 2, nentrysim = 2, nper = 2, nbs = 1, nsubsamples = 1,
    )
    sim = DG.simulate_dgp(
        cfg; rng = MersenneTwister(11),
        dgp = DG.DGPParams(init_state = [3, 0], demand_sigma = 0.1,
                           supply_cost_scale = 0.2),
    )
    # Exactly one policy observation per active incumbent; empty capacity slots
    # are not coded as exits.
    @test length(sim.raw_obs_estproc) == count(sim.data.observed)
    @test all(length(row) == 4 for row in sim.raw_obs_gmopt)
    @test all(row[1] in (-1.0, 0.0, 1.0) for row in sim.raw_obs_gmopt)
    @test length(sim.period_idx_gmopt) == length(sim.raw_obs_gmopt)
    @test all(<(cfg.numtimes), sim.period_idx_gmopt)
    @test size(sim.data.demand_instruments) == (cfg.numtimes, cfg.rlnfirms, 1)
    @test sim.data.demand_instrument_names == [:supply_cost_shifter]
    @test all(sim.data.dexit[.!sim.data.observed] .== 0.0)
    @test all(sim.data.firm_id_at[I] == Int(sim.data.dfirmns[I])
              for I in findall(sim.data.observed))
    @test sim.entry_per_period[end] === nothing

    prepared = ES.prepare_empirical_data(sim.data, cfg)
    @test prepared.entry_per_period == sim.entry_per_period
    latent_transitions = sort([
        (sim.period_idx_gmopt[i], Int(row[4]), row[1], row[2], row[3])
        for (i, row) in enumerate(sim.raw_obs_gmopt)
    ])
    rebuilt_transitions = sort([
        (prepared.period_idx_gmopt[i], Int(row[4]), row[1], row[2], row[3])
        for (i, row) in enumerate(prepared.raw_obs_gmopt)
    ])
    @test rebuilt_transitions == latent_transitions
end

@testset "exit-created entry opportunity uses official timing" begin
    cfg = BC.get_params(
        rlnfirms = 2, kmax = 3, entry_k = 2,
        x_entryl = 0.0, x_entryh = 1e-12,
        numtimes = 4, subsamplen = 2, bootstrap_block_length = 2,
        nsim = 2, nentrysim = 2, nper = 2, nbs = 1, nsubsamples = 1,
    )
    sim = DG.simulate_dgp(
        cfg; rng = MersenneTwister(19),
        dgp = DG.DGPParams(
            init_state = [2, 2], scrap_value = 1e12,
            cost_sigma = 0.0, demand_sigma = 0.0,
            supply_cost_scale = 0.0,
        ),
    )
    @test sim.data.dexit[1, :] == [1.0, 1.0]
    @test sim.entry_per_period[1] !== nothing
    @test sim.entry_per_period[1][2]
    @test count(@view sim.data.observed[2, :]) == 1
    @test maximum(Int.(sim.data.dfirmns[2, :])) > cfg.rlnfirms
end

@testset "discounted DT entry cutoff and convergence guards" begin
    nf, kmax = 2, 1
    wmax = BS.num_states(nf, kmax)
    binom = BS.gen_binom_matrix(nf, kmax)
    cfg = (
        rlnfirms = nf, kmax = kmax, wmax = wmax,
        a = 1.0, delta = 0.0, betad = 0.5,
        entry_k = 1, x_entryl = 0.0, x_entryh = 10.0,
    )
    V = zeros(nf, wmax)
    w_full = BS.encode([1, 1], binom, nf)
    V[:, w_full] .= 10.0
    X = zeros(nf, wmax)
    isexit = falses(nf, wmax)
    isentry = zeros(wmax)
    PM._entry_sweep!(isentry, V, X, isexit, cfg, binom)
    w_vacancy = BS.encode([1, 0], binom, nf)
    @test isentry[w_vacancy] ≈ 0.5 atol = 1e-12

    # A rival exit from a full state creates an entry opportunity before the
    # transition shocks. Conditional on entry, the focal continuation is read
    # from the refilled state rather than the vacancy state.
    isexit[2, w_full] = true
    isentry .= 0.0
    isentry[w_vacancy] = 1.0
    V[1, w_vacancy] = 2.0
    V[1, w_full] = 10.0
    ev_up, ev_nop = PM._conditional_ev(
        1, [1, 1], w_full, V, X, isexit, isentry, cfg, binom,
    )
    @test ev_up ≈ 10.0 atol = 1e-12
    @test ev_nop ≈ 10.0 atol = 1e-12

    full_cfg = BC.get_params(
        rlnfirms = 2, kmax = 2, entry_k = 1,
        numtimes = 8, subsamplen = 4, bootstrap_block_length = 4,
        nsim = 2, nentrysim = 2, nper = 2, nbs = 1, nsubsamples = 1,
    )
    @test_throws ArgumentError PM.solve_mpe(full_cfg; damp = 1.0, verbose = false)
    @test_throws ArgumentError PM.solve_mpe(
        full_cfg; V_init = zeros(1, 1), maxiter = 1, verbose = false,
    )
end

@testset "CT censored exposure and identity map" begin
    ctcfg = CT.CTConfig(
        rlnfirms = 1, kmax = 1, wmax = 2,
        M = 1.0, mc = 0.1, income = 2.0, alpha = 1.0, beta = 0.1,
        wstar = 1.0, phi = 0.0, entry_k = 1,
        x_entryl = 1.0, x_entryh = 2.0,
        rho = 0.1, lambda_d = 1.0, lambda_E = 0.0, a = 1.0,
    )
    result = CT.CTMPEResult(
        zeros(1, 2), zeros(1, 2), zeros(1, 2), falses(1, 2),
        zeros(2), zeros(2), fill(2.0, 1, 2), zeros(1, 2),
        zeros(1, 2), zeros(1, 2), 1, true, 0.0,
    )
    log = CT.simulate_ct(result, ctcfg; T_end = 10.0, start_state = [1],
                         rng = MersenneTwister(2))
    @test log.event == [:censor]
    @test sum(log.duration) ≈ 10.0
    @test sum(log.flow_profit_firms) ≈ 20.0
    @test log.firm_ids_before == reshape([1], 1, 1)
    @test_throws ArgumentError CT.solve_ct_mpe(ctcfg; damp = 1.0, verbose = false)
    bad_result = CT.CTMPEResult(
        result.v, result.x, result.h, result.isexit, result.isentry,
        fill(NaN, 2), result.profit, result.share, result.sprice, result.squant,
        result.iter, result.converged, result.max_diff,
    )
    @test_throws ArgumentError CT.simulate_ct(
        bad_result, ctcfg; T_end = 1, start_state = [1],
    )
end

@testset "regulatory credit clearing" begin
    p = RG.RegParams(100.0, 95.0, 200.0, 120.0, 10.0)
    result = RG.clear_credit_market([1, 3], [2.0, 1.0], p; detailed = true)
    @test result.net_positions == [20.0, -10.0]
    @test result.traded_credits ≈ 10.0
    @test sum(result.trade_transfers) ≈ 0.0 atol = 1e-10
    @test result.unmet_deficits == [10.0, 0.0]
    @test result.shortfall_penalties == [2000.0, 0.0]
    tech = RG.TechRaceParams(1.0, 1.0, 1, 5)
    @test_throws ArgumentError RG.evolve_tech_race(2, 2, -1.0, 1.0, tech)
    @test_throws ArgumentError RG.evolve_tech_race(0, 2, 1.0, 1.0, tech)
    @test_throws ArgumentError RG.clear_credit_market(
        [1], [1.0], RG.RegParams(100.0, 95.0, 200.0, 120.0, -1.0),
    )
end
