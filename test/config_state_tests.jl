using Test

@testset "configuration and empirical state transform" begin
    cfg4 = get_params(rlnfirms = 4, kmax = 8, entry_k = 4,
                      numtimes = 30, nbs = 2, nsubsamples = 2)
    @test cfg4.wmax == BBLJulia.BBLStateSpace.num_states(4, 8)
    @test cfg4.wmax2 == BBLJulia.BBLStateSpace.num_states(3, 8)
    @test length(cfg4.invbw) == 4
    @test length(cfg4.exitbw) == 4
    @test length(cfg4.entrybw) == 3
    @test cfg4.subsamplen == 29

    scalar_bw = get_params(invbw = 0.9, exitbw = 1.1, entrybw = 1.3)
    @test scalar_bw.invbw == 0.9
    @test_throws ArgumentError get_params(wmax = 10)
    @test_throws ArgumentError get_params(unknown_field = 1)
    @test_throws ArgumentError get_params(entry_k = 0)

    k = collect(0.0:6.0)
    quality = 2.25 .* k .- 7.0
    calibration = calibrate_state_transform(k, quality)
    @test calibration.scale ≈ 2.25 atol = 1e-12
    @test calibration.intercept ≈ -7.0 atol = 1e-12
    @test calibration.r2 ≈ 1.0 atol = 1e-12
    @test calibration.nobs == 7

    cfg_cal = get_params(state_scale = calibration.scale,
                         state_intercept = calibration.intercept)
    @test state_to_quality(4, cfg_cal) ≈ 2.0
    @test quality_to_state(2.0, cfg_cal) ≈ 4.0
    @test discretize_quality(2.2, cfg_cal) == 4
    @test discretize_quality(-100.0, cfg_cal) == 0
    @test_throws ArgumentError discretize_quality(
        -100.0, cfg_cal; clamp_to_grid = false,
    )
    @test_throws ArgumentError calibrate_state_transform(k, -quality)
end

@testset "state encoding round trips" begin
    nf, kmax = 3, 7
    binom = BBLJulia.BBLStateSpace.gen_binom_matrix(nf, kmax)
    for code in 1:BBLJulia.BBLStateSpace.num_states(nf, kmax)
        state = BBLJulia.BBLStateSpace.decode(code, binom, nf)
        @test issorted(state; rev = true)
        @test BBLJulia.BBLStateSpace.encode(state, binom, nf) == code
    end
    @test_throws ArgumentError BBLJulia.BBLStateSpace.encode([1, 2, 0], binom, nf)
    @test_throws ArgumentError BBLJulia.BBLStateSpace.encode([8, 1, 0], binom, nf)
    @test_throws DimensionMismatch BBLJulia.BBLStateSpace.encode([1, 0], binom, nf)
    @test_throws ArgumentError BBLJulia.BBLStateSpace.decode(0, binom, nf)
    @test_throws ArgumentError BBLJulia.BBLStateSpace.decode(
        BBLJulia.BBLStateSpace.num_states(nf, kmax) + 1, binom, nf,
    )
end
