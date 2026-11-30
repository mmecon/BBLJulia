using Test
using Random

module EstimationEntryHarness
include(joinpath(@__DIR__, "..", "BBLStateSpace.jl"))
include(joinpath(@__DIR__, "..", "BBLTypes.jl"))
include(joinpath(@__DIR__, "..", "LLReg.jl"))
include(joinpath(@__DIR__, "..", "EstProc.jl"))
include(joinpath(@__DIR__, "..", "EstEntryProc.jl"))
end

using .EstimationEntryHarness.BBLStateSpace
using .EstimationEntryHarness.BBLTypes
using .EstimationEntryHarness.LLReg
using .EstimationEntryHarness.EstProc
using .EstimationEntryHarness.EstEntryProc

@testset "estimation fidelity: local-linear regression" begin
    x = collect(range(0.0, 10.0; length = 101))
    X = reshape(x, 1, :)
    y = 2.0 .+ 1.5 .* x

    # A local constant smoother is biased at this boundary; local linear is exact.
    @test llreg([0.0], 0.5, X, y, [1.0]) ≈ 2.0 atol = 1e-10
    @test llreg([9.0], [0.5], X, y, [1.0]) ≈ 15.5 atol = 1e-10

    X_singular = fill(1.0, 2, 8)
    y_singular = collect(1.0:8.0)
    fitted, diagnostics = llreg(
        [1.0, 1.0], [0.4, 0.6], X_singular, y_singular, [1.0, 1.0];
        return_diagnostics = true,
    )
    @test diagnostics.used_fallback
    @test fitted ≈ sum(y_singular) / length(y_singular)
end

@testset "estimation fidelity: entry CCP geometry and full indexing" begin
    nf, kmax = 3, 5
    cfg = (
        rlnfirms = nf,
        kmax = kmax,
        wmax = num_states(nf, kmax),
        wmax2 = num_states(nf - 1, kmax),
        state_scale = 1.0,
        state_intercept = 0.0,
    )
    binom = gen_binom_matrix(nf, kmax)
    idx00 = encode([0, 0], binom, nf - 1)
    idx20 = encode([2, 0], binom, nf - 1)
    records = Any[
        (idx00, false), (idx00, false),
        (idx20, true), (idx20, true),
    ]

    entryllrg, diagnostics = estimate_entry_policy(
        records, cfg, [2.0, 2.0];
        return_diagnostics = true, verbose = false,
    )
    full_mid = encode([1, 0, 0], binom, nf)
    @test length(entryllrg) == cfg.wmax
    @test entryllrg[full_mid] ≈ 0.5 atol = 1e-12
    @test entryllrg[encode([1, 1, 1], binom, nf)] == 0.0
    @test diagnostics.n_opportunities == 4
    @test diagnostics.n_distinct_states == 2
    @test diagnostics.bandwidth == [2.0, 2.0]
    @test diagnostics.n_local_linear_fallbacks > 0
end

@testset "estimation fidelity: policy bounds and inactive ranks" begin
    nf, kmax = 2, 2
    data = BBLData(nf, 4, num_states(nf, kmax), kmax)
    scale, intercept = 2.0, -5.0
    transform(state) = scale .* state .+ intercept
    data.invmat = [
        vcat(transform([2, 1]), 1.0, 1.0, 0.0)';
        vcat(transform([1, 1]), 1.0, 2.0, 0.0)';
        vcat(transform([2, 1]), 2.0, 0.5, 1.0)';
        # This is an empty rank-2 slot and must be excluded as a firm record.
        vcat(transform([2, 0]), 2.0, 9.0, 1.0)';
    ]
    investment, exit = estimate_policy_functions(
        data, [0.8, 0.8], [0.8, 0.8];
        state_scale = scale, state_intercept = intercept, verbose = false,
    )
    @test all(investment .>= 0.0)
    @test all(0.0 .<= exit .<= 1.0)
    binom = gen_binom_matrix(nf, kmax)
    empty_rank_state = encode([2, 0], binom, nf)
    @test investment[2, empty_rank_state] == 0.0
    @test exit[2, empty_rank_state] == 0.0
end

@testset "estimation fidelity: entrant insertion, timing, and CDF direction" begin
    nf, kmax = 3, 5
    wmax = num_states(nf, kmax)
    wmax2 = num_states(nf - 1, kmax)
    binom = gen_binom_matrix(nf, kmax)

    profit = zeros(nf, wmax)
    for w in 1:wmax
        state = decode(w, binom, nf)
        for j in 1:nf
            profit[j, w] = state[j] > 0 ? 10.0 : 0.0
        end
    end

    incumbent_state = [3, 2]
    incumbent_idx = encode(incumbent_state, binom, nf - 1)
    full_entry_state = [3, 2, 0]
    full_entry_idx = encode(full_entry_state, binom, nf)
    frequencies = zeros(wmax2)
    frequencies[incumbent_idx] = 1.0
    entryllrg = zeros(wmax)
    entryllrg[full_entry_idx] = 0.8

    p = EntryParams(
        nf, wmax2, 1, 3, kmax, 2, 0.9,
        frequencies, entryllrg,
        zeros(nf, wmax), zeros(nf, wmax), profit, [1.0, 0.0],
    )
    total_draws = p.nentrysim * p.nper
    value = EstimationEntryHarness.EstEntryProc.edventry(
        full_entry_state, nf, [1.0, 6.0], p, binom,
        zeros(total_draws, nf), ones(total_draws), ones(total_draws),
        zeros(Int, nf), zeros(Int, nf),
    )
    # No period-1 payoff; period 2 and 3 profits are beta and beta^2 weighted.
    @test value ≈ 10.0 * (0.9 + 0.9^2) atol = 1e-12

    cdf1 = estentryqs(
        [4.0, 8.0], 2.0, [1.0, 6.0], p;
        rng = MersenneTwister(11), verbose = false,
    )
    cdf2 = estentryqs(
        [4.0, 8.0], 2.0, [1.0, 6.0], p;
        rng = MersenneTwister(11), verbose = false,
    )
    @test cdf1 == cdf2
    cdf3, diagnostics = estentryqs([4.0, 8.0], 2.0, [1.0, 6.0], p;
        rng = MersenneTwister(11), verbose = false, return_diagnostics = true)
    @test cdf3 == cdf1
    @test diagnostics.observed_states == [incumbent_idx]
    @test diagnostics.probabilities == [0.8]
    @test diagnostics.kernel_effective_states == [1.0, 1.0]
    @test all(diagnostics.outside_value_support)
    @test all(diagnostics.local_linear_fallback)
    @test cdf1 ≈ fill(0.8, 2) atol = 1e-12
    @test all(0.0 .<= cdf1 .<= 1.0)
    rearranged = EstimationEntryHarness.EstEntryProc._isotonic_increasing(
        [0.8, 0.2, 0.7],
    )
    @test rearranged ≈ [0.5, 0.5, 0.7] atol = 1e-12
    @test issorted(rearranged)
end

@testset "entry CDF diagnostics expose extrapolation before bounding" begin
    cdf, d = EstimationEntryHarness.EstEntryProc._fit_entry_cdf(
        [-1.0, 2.0, 6.0], 2.0, [1.0, 2.0, 3.0], [0.2, 0.4, 0.6])
    @test cdf ≈ [0.0, 0.4, 1.0] atol = 1e-12
    @test d.raw_cdf ≈ [-0.2, 0.4, 1.2] atol = 1e-12
    @test d.outside_value_support == [true, false, true]
    @test d.value_support == [1.0, 3.0]
    @test all(1.0 .<= d.kernel_effective_states .<= 3.0)
    @test !any(d.local_linear_fallback)
    @test d.monotone_max_adjustment == 0.0
    empty, empty_diag = EstimationEntryHarness.EstEntryProc._fit_entry_cdf(
        [1.0, 2.0], 2.0, Float64[], Float64[])
    @test all(isnan, empty)
    @test all(empty_diag.outside_value_support)
    @test empty_diag.kernel_effective_states == [0.0, 0.0]
end
