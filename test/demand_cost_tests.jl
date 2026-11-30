using Test
using Random
using Statistics

@testset "demand and cost first stage" begin
    cfg = get_params(
        numtimes = 80,
        kmax = 10,
        nbs = 2,
        nsubsamples = 2,
        subsamplen = 30,
        nsim = 8,
        nentrysim = 8,
        nper = 4,
        ni = 4,
    )
    N, T = cfg.rlnfirms, cfg.numtimes
    data = BBLData(N, T, cfg.wmax, cfg.kmax)
    params = ModelParams(
        N, cfg.wmax, cfg.M, fill(cfg.mc, N), cfg.income,
        cfg.alpha, cfg.beta, cfg.wstar, cfg.state_scale, cfg.state_intercept,
    )
    data.demand_instruments = zeros(T, N, 1)

    rng = MersenneTwister(912)
    for t in 1:T
        state = sort(rand(rng, 3:cfg.kmax, N); rev = true)
        data.dstate[t, :] .= state
        quality = state_to_quality(state, cfg)
        price, share, _ = BBLJulia.BertrandProfitProc.solve_market(quality, params)
        data.dprice[t, :] .= price
        data.dquant[t, :] .= cfg.M .* share
        for j in 1:N
            data.demand_instruments[t, j, 1] =
                sum(state[m] for m in 1:N if m != j) / (N - 1)
        end
    end

    ols = BBLJulia.DemandCostProc.estimate_demand_and_cost(
        data, cfg; method = :ols, cluster = :time,
    )
    @test ols.ok
    @test ols.nobs == N * T
    @test ols.alpha_hat ≈ cfg.alpha atol = 1e-7
    @test ols.beta_hat ≈ cfg.beta atol = 1e-7
    @test mean(ols.estmc) ≈ cfg.mc atol = 1e-6
    @test ols.instrument_source == :external

    iv = BBLJulia.DemandCostProc.estimate_demand_and_cost(
        data, cfg; method = :iv, cluster = :time,
        require_external_instruments = true,
    )
    @test iv.ok
    @test isfinite(iv.first_stage_f)
    @test iv.alpha_hat ≈ cfg.alpha atol = 1e-6
    @test iv.beta_hat ≈ cfg.beta atol = 1e-6
    @test mean(iv.estmc) ≈ cfg.mc atol = 1e-5

    no_instruments = BBLData(N, T, cfg.wmax, cfg.kmax)
    no_instruments.dstate .= data.dstate
    no_instruments.dprice .= data.dprice
    no_instruments.dquant .= data.dquant
    rejected = BBLJulia.DemandCostProc.estimate_demand_and_cost(
        no_instruments, cfg; method = :iv,
        require_external_instruments = true,
    )
    @test !rejected.ok
    @test isnan(rejected.alpha_hat)
    @test occursin("requires excluded demand instruments", rejected.message)

    empty_data = BBLData(N, T, cfg.wmax, cfg.kmax)
    failed = BBLJulia.DemandCostProc.estimate_demand_and_cost(
        empty_data, cfg; method = :ols,
    )
    @test !failed.ok
    @test all(isnan, (failed.alpha_hat, failed.beta_hat))
    @test all(isnan, failed.estmc)
end
