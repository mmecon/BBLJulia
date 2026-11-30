using Test
using Dates
using Random
using BBLJulia

const IT = BBLJulia.BBLTypes
const IC = BBLJulia.BBLConfig
const IS = BBLJulia.BBLStateSpace
const IE = BBLJulia.Estimation
const ISS = BBLJulia.SubsampleSE
const IB = BBLJulia.BootstrapCI
const IDG = BBLJulia.DGPSim
const IBP = BBLJulia.BertrandProfitProc

function _small_cfg(; nfirms = 2, periods = 3, kmax = 5)
    return IC.get_params(
        rlnfirms = nfirms, kmax = kmax, entry_k = min(3, kmax),
        numtimes = periods, subsamplen = max(1, periods - 1),
        bootstrap_block_length = max(1, periods - 1),
        nsim = 2, nentrysim = 2, nper = 2, ni = 2,
        nbs = 2, nsubsamples = min(2, periods - 1),
        quants = [1.0, 2.0],
    )
end

function _turnover_panel()
    rows = [
        (firm_id = "A", time = Date(2020, 3, 31), state = 3,
         invest = 0.3, exit = 0, price = 4.0, quantity = 0.2,
         cluster = "A", z = 1.0, c = 0.1),
        (firm_id = "B", time = Date(2020, 3, 31), state = 2,
         invest = 0.0, exit = 1, price = 4.1, quantity = 0.2,
         cluster = "B", z = 2.0, c = 0.2),
        (firm_id = "A", time = Date(2020, 6, 30), state = 4,
         invest = 0.2, exit = 0, price = 4.0, quantity = 0.2,
         cluster = "A", z = 3.0, c = 0.3),
        (firm_id = "C", time = Date(2020, 6, 30), state = 3,
         invest = 0.2, exit = 0, price = 4.1, quantity = 0.2,
         cluster = "C", z = 4.0, c = 0.4),
        (firm_id = "A", time = Date(2020, 9, 30), state = 4,
         invest = 0.2, exit = 0, price = 4.0, quantity = 0.2,
         cluster = "A", z = 5.0, c = 0.5),
        (firm_id = "C", time = Date(2020, 9, 30), state = 4,
         invest = 0.2, exit = 0, price = 4.1, quantity = 0.2,
         cluster = "C", z = 6.0, c = 0.6),
    ]
    return IT.BBLData(
        rows; cluster = :cluster, demand_instruments = [:z],
        cost_shifters = [:c], slot_mode = :dynamic, max_firms = 2,
        kmax = 5,
    )
end

function _fake_estimate(sample, cfg; rng, kwargs...)
    data = sample isa IT.BBLData ? sample : sample.data
    signal = sum(data.dstate[data.observed]) + rand(rng)
    return IE.EstimateResult(
        signal, signal + 1, fill(1.0, cfg.rlnfirms), 100.0,
        1.0, 0.2, 1.1, 5.0, 0.0,
        1.2, 5.2, 0.0, fill(0.5, length(cfg.quants)),
        Float64.(cfg.quants), true, "ok",
    )
end

@testset "empirical panel identity and time-step integration" begin
    data = _turnover_panel()
    cfg = _small_cfg()
    @test data.transition_valid == trues(2)
    @test data.firm_id_at[1, 2] == "B"
    @test data.firm_id_at[2, 2] == "C"

    prepared = IE.prepare_empirical_data(data, cfg)
    @test length(prepared.raw_obs_estproc) == 6
    @test length(prepared.raw_obs_gmopt) == 3
    @test prepared.period_idx_gmopt == [1, 2, 2]
    @test prepared.entry_per_period[1] !== nothing
    @test prepared.entry_per_period[1][2]
    @test prepared.entry_per_period[2] === nothing
    expected_entry_state = IS.encode(
        [3], IS.gen_binom_matrix(2, cfg.kmax), 1,
    )
    @test prepared.entry_per_period[1][1] == expected_entry_state

    # End-of-month dates have unequal day counts but are a regular monthly panel.
    monthly = [
        (firm_id = 1, time = Date(2020, 1, 31), state = 2,
         invest = 0.1, exit = 0, price = 1.0, quantity = 0.1),
        (firm_id = 1, time = Date(2020, 2, 29), state = 2,
         invest = 0.1, exit = 0, price = 1.0, quantity = 0.1),
        (firm_id = 1, time = Date(2020, 3, 31), state = 2,
         invest = 0.1, exit = 0, price = 1.0, quantity = 0.1),
    ]
    @test all(IT.BBLData(monthly; kmax = 3).transition_valid)

    irregular = [
        (firm_id = 1, time = 1, state = 2, invest = 0.1, exit = 0,
         price = 1.0, quantity = 0.1),
        (firm_id = 1, time = 2, state = 2, invest = 0.1, exit = 0,
         price = 1.0, quantity = 0.1),
        (firm_id = 1, time = 4, state = 2, invest = 0.1, exit = 0,
         price = 1.0, quantity = 0.1),
    ]
    @test_throws ArgumentError IT.BBLData(irregular; kmax = 3)
    with_gaps = IT.BBLData(irregular; kmax = 3, expected_time_step = 1)
    @test with_gaps.transition_valid == Bool[true, false]
    @test_throws ArgumentError IT.BBLData(
        monthly; slot_mode = :dynamic, max_firms = 1, firm_order = [1], kmax = 3,
    )

    bad_inactive = [
        (firm_id = 1, time = 1, state = 0, invest = 0.0, exit = 1,
         price = 0.0, quantity = 0.0),
        (firm_id = 1, time = 2, state = 0, invest = 0.0, exit = 0,
         price = 0.0, quantity = 0.0),
    ]
    @test_throws ArgumentError IT.BBLData(bad_inactive; kmax = 3)

    two_entrants = [
        (firm_id = "A", time = 1, state = 3, invest = 0.1, exit = 0,
         price = 1.0, quantity = 0.1),
        (firm_id = "A", time = 2, state = 3, invest = 0.1, exit = 0,
         price = 1.0, quantity = 0.1),
        (firm_id = "B", time = 2, state = 2, invest = 0.1, exit = 0,
         price = 1.0, quantity = 0.1),
        (firm_id = "C", time = 2, state = 1, invest = 0.1, exit = 0,
         price = 1.0, quantity = 0.1),
    ]
    many = IT.BBLData(
        two_entrants; slot_mode = :dynamic, max_firms = 3, kmax = 5,
    )
    @test_throws ArgumentError IE.prepare_empirical_data(
        many, _small_cfg(nfirms = 3, periods = 2),
    )
end

@testset "resampling preserves observables and breaks artificial links" begin
    data = _turnover_panel()
    cfg = _small_cfg()
    idx = [1, 2, 3, 1, 2]
    draw = ISS.resample_periods(data, idx)
    @test draw.transition_valid == Bool[true, true, false, true]
    @test draw.firm_id_at == data.firm_id_at[idx, :]
    @test draw.demand_instruments == data.demand_instruments[idx, :, :]
    @test draw.cost_shifters == data.cost_shifters[idx, :, :]
    @test [x.source_time for x in draw.time_ids] == data.time_ids[idx]
    @test IE.prepare_empirical_data(draw, merge(cfg, (
        numtimes = length(idx), subsamplen = 2, bootstrap_block_length = 2,
    ))).period_idx_gmopt == [1, 2, 2, 4]

    prepared = IE.prepare_empirical_data(data, cfg)
    shocks = reshape(collect(1.0:6.0), 3, 2)
    supply = -shocks
    params = IT.ModelParams(2, cfg.wmax, cfg.M, fill(cfg.mc, 2), cfg.income,
                            cfg.alpha, cfg.beta, cfg.wstar,
                            cfg.state_scale, cfg.state_intercept)
    sim = IDG.SimulationData(
        data, prepared.raw_obs_estproc, prepared.raw_obs_gmopt,
        prepared.period_idx_estproc, prepared.period_idx_gmopt,
        prepared.entry_per_period, zeros(2, cfg.wmax), params,
        IDG.DGPParams(init_state = [3, 2]), shocks, supply,
    )
    simdraw = ISS.resample_periods(sim, idx)
    @test simdraw.demand_shock == shocks[idx, :]
    @test simdraw.supply_instrument == supply[idx, :]
    @test simdraw.data.transition_valid == draw.transition_valid
end

@testset "genuine and reproducible empirical resampling inference" begin
    data = _turnover_panel()
    cfg = _small_cfg()

    b1 = IB.empirical_bootstrap(
        data, cfg; nboot = 5, block_length = 2,
        rng = MersenneTwister(77), estimate_fn = _fake_estimate,
        verbose = false,
    )
    b2 = IB.empirical_bootstrap(
        data, cfg; nboot = 5, block_length = 2,
        rng = MersenneTwister(77), estimate_fn = _fake_estimate,
        verbose = false,
    )
    @test b1.method == :empirical_moving_block
    @test b1.samples == b2.samples
    @test b1.seeds == b2.seeds
    @test b1.successful_seeds == b2.successful_seeds
    @test b1.nbs_success == 5
    @test length(b1.successful_seeds) == size(b1.samples, 1)
    @test_throws ArgumentError IB.bootstrap_ci(cfg; nbs = 2)
    @test_throws ArgumentError IB.empirical_bootstrap(
        data, cfg; nboot = 2, block_length = data.numtimes,
        estimate_fn = _fake_estimate, verbose = false,
    )

    seen1 = Vector{Vector{Any}}()
    seen2 = Vector{Vector{Any}}()
    recorder(store) = (sample, cfg; rng, kwargs...) -> begin
        push!(store, [x.source_time for x in sample.time_ids])
        _fake_estimate(sample, cfg; rng)
    end
    s1 = ISS.subsample_se(
        data, cfg; nsubsamples = 2, subsamplen = 2,
        rng = MersenneTwister(91), estimate_fn = recorder(seen1),
        verbose = false,
    )
    s2 = ISS.subsample_se(
        data, cfg; nsubsamples = 2, subsamplen = 2,
        rng = MersenneTwister(91), estimate_fn = recorder(seen2),
        verbose = false,
    )
    @test s1.samples == s2.samples
    @test seen1 == seen2
    @test length(unique(Tuple.(seen1))) == 2
    @test s1.n_accepted == 2
end

@testset "weak first stage is explicit and empirical data stay immutable" begin
    cfg = IC.get_params(
        rlnfirms = 2, kmax = 6, entry_k = 3,
        numtimes = 40, subsamplen = 20, bootstrap_block_length = 5,
        nsim = 2, nentrysim = 2, nper = 2, ni = 2,
        nbs = 1, nsubsamples = 1,
    )
    data = IT.BBLData(2, cfg.numtimes, cfg.wmax, cfg.kmax)
    data.transition_valid .= false
    data.demand_instruments = zeros(cfg.numtimes, 2, 1)
    data.demand_instrument_names = [:rival_state]
    params = IT.ModelParams(2, cfg.wmax, cfg.M, fill(cfg.mc, 2), cfg.income,
                            cfg.alpha, cfg.beta, cfg.wstar,
                            cfg.state_scale, cfg.state_intercept)
    rng = MersenneTwister(812)
    for t in 1:cfg.numtimes
        state = sort(rand(rng, 3:cfg.kmax, 2); rev = true)
        data.dstate[t, :] .= state
        quality = IC.state_to_quality(state, cfg)
        price, share, _ = IBP.solve_market(quality, params)
        data.dprice[t, :] .= price
        data.dquant[t, :] .= cfg.M .* share
        data.dinvest[t, :] .= 0.2
        data.demand_instruments[t, 1, 1] = state[2]
        data.demand_instruments[t, 2, 1] = state[1]
    end
    sentinel = reshape([42.0], 1, 1)
    data.invmat = copy(sentinel)
    result = IE.estimate_from_data(
        data, cfg; rng = MersenneTwister(3), verbose = false,
        min_first_stage_f = floatmax(Float64),
        fail_on_weak_first_stage = true,
    )
    @test !result.ok
    @test result.diagnostics[:demand_cost].status == :failed
    @test occursin("weak demand first stage", result.message)
    @test data.invmat == sentinel
end
