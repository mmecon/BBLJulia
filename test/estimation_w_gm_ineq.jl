using Test
using Random

module EstimationDynamicHarness
include(joinpath(@__DIR__, "..", "BBLStateSpace.jl"))
include(joinpath(@__DIR__, "..", "BBLTypes.jl"))
include(joinpath(@__DIR__, "..", "GmOpt.jl"))
include(joinpath(@__DIR__, "..", "MomentIdentification.jl"))
include(joinpath(@__DIR__, "..", "WProc.jl"))
include(joinpath(@__DIR__, "..", "IneqProc.jl"))
end

using .EstimationDynamicHarness.BBLStateSpace
using .EstimationDynamicHarness.BBLTypes
using .EstimationDynamicHarness.GmOpt
using .EstimationDynamicHarness.WProc
using .EstimationDynamicHarness.IneqProc

struct ConstantRNG <: AbstractRNG
    value::Float64
end
Random.rand!(rng::ConstantRNG, A::AbstractArray{Float64}) = fill!(A, rng.value)

@testset "estimation fidelity: full entry indexing and per-period exit reset" begin
    nf, kmax = 3, 3
    wmax = num_states(nf, kmax)
    binom = gen_binom_matrix(nf, kmax)
    start_state = [3, 2, 1]
    start_idx = encode(start_state, binom, nf)

    predexit = zeros(nf, wmax)
    predexit[2, start_idx] = 1.0
    p = WSimParams(
        nf, kmax, 2, 1, 3, 0.9, [0.0, 0.0],
        zeros(nf, wmax), predexit, zeros(nf, wmax), zeros(wmax),
    )
    mean_w, _ = wmaker(
        1.0, 0.0, start_state, 1, p, binom; rng = ConstantRNG(0.9),
    )
    # A rank-2 exit cascades to rank 3 in period 1, but must not force the
    # focal rank-1 firm out in later periods.
    @test mean_w[2] ≈ -(1.0 + 0.9 + 0.9^2) atol = 1e-12

    entry_state = [2, 1, 0]
    entry_idx = encode(entry_state, binom, nf)
    full_entry = zeros(wmax)
    full_entry[entry_idx] = 0.73
    p_full = WSimParams(
        nf, kmax, 2, 1, 1, 0.9, [0.0, 0.0],
        zeros(nf, wmax), zeros(nf, wmax), zeros(nf, wmax), full_entry,
    )
    @test EstimationDynamicHarness.WProc._entry_probability(
        p_full, entry_state, binom,
    ) == 0.73
end

@testset "estimation fidelity: deterministic W streams and MD constraints" begin
    nf, kmax = 3, 3
    wmax = num_states(nf, kmax)
    binom = gen_binom_matrix(nf, kmax)
    p = WSimParams(
        nf, kmax, 2, 8, 3, 0.9, [1.0, 0.2],
        fill(0.2, nf, wmax), zeros(nf, wmax),
        ones(nf, wmax), zeros(wmax),
    )
    alternatives = [0.1, -0.2, 0.3, -0.4]
    exits = [0.0, 0.1, -0.1, 0.2]
    states = [[3, 2, 1] for _ in alternatives]
    me = ones(Int, length(alternatives))
    w1, s1 = compute_wvector(
        alternatives, exits, states, me, p, binom; rng = MersenneTwister(9),
    )
    w2, s2 = compute_wvector(
        alternatives, exits, states, me, p, binom; rng = MersenneTwister(9),
    )
    @test w1 == w2
    @test s1 == s2

    weak_w = [1.0 0.0 0.0; 2.0 0.0 0.0]
    b, objective, diagnostics = estimate_md_params(
        weak_w; b0 = [2.0, -3.0], n_starts = 2, iterations = 30,
        return_diagnostics = true,
    )
    @test b[1] < 0.0
    @test b[2] >= 0.0
    @test objective == 0.0
    @test diagnostics.n_starts == 2
    @test diagnostics.weak_identification
    @test length(estimate_md_params(weak_w; n_starts = 1, iterations = 10)) == 2
end

@testset "estimation fidelity: grouped common-shock transition likelihood" begin
    nf, kmax = 2, 10
    data = BBLData(nf, 5, num_states(nf, kmax), kmax)
    data.invmat = [
        0.0 0.2 5.0;
        0.0 2.0 6.0;
        1.0 1.0 5.0;
        0.0 0.4 6.0;
        -1.0 0.8 5.0;
        0.0 1.4 6.0;
    ]
    period_ids = [1, 1, 2, 2, 3, 3]
    raw = [log(1.0), log(0.3 / 0.7)]
    groups = EstimationDynamicHarness.GmOpt._period_groups(period_ids)
    joint, ngroups, nrows = EstimationDynamicHarness.GmOpt._joint_neg_log_likelihood(
        raw, data.invmat, groups, kmax,
    )
    composite, _ = EstimationDynamicHarness.GmOpt._composite_neg_log_likelihood(
        raw, data.invmat, kmax,
    )
    @test joint != composite
    @test ngroups == 3
    @test nrows == 6

    a, delta, diagnostics = estimate_investment_params_optim(
        data; period_ids = period_ids, iterations = 100,
        return_diagnostics = true,
    )
    @test diagnostics.likelihood == :joint
    @test isfinite(diagnostics.objective)
    @test a > 0.0
    @test 0.0 < delta < 1.0
end

@testset "estimation fidelity: nonnegative instruments and exit-state support" begin
    nf, kmax = 3, 5
    cfg = (
        rlnfirms = nf, kmax = kmax,
        state_scale = 2.0, state_intercept = -7.0,
    )
    instruments = zeros(4)
    EstimationDynamicHarness.IneqProc._state_instruments!(
        instruments, [1, 0, 0], 1, cfg,
    )
    @test all(instruments .>= 0.0)

    # The sole observation is an active firm's exit. It must remain available
    # as a moment state for scrap-value identification.
    transformed = cfg.state_scale .* [2, 1, 0] .+ cfg.state_intercept
    invmat = reshape(vcat(Float64.(transformed), 1.0, 0.0, 1.0), 1, :)
    binom = gen_binom_matrix(nf, kmax)
    widxs, ranks, weights = EstimationDynamicHarness.IneqProc._collect_moment_states(
        invmat, cfg, binom, 5,
    )
    @test !isempty(widxs)
    @test ranks == [1]
    @test weights == [1.0]

    full_entry = zeros(num_states(nf, kmax))
    state = [2, 1, 0]
    full_entry[encode(state, binom, nf)] = 0.61
    @test EstimationDynamicHarness.IneqProc._entry_probability(
        full_entry, state, binom, nf, kmax,
    ) == 0.61
end

@testset "estimation fidelity: inequality diagnostics API" begin
    nf, kmax = 2, 2
    cfg = (
        rlnfirms = nf, kmax = kmax, entry_k = 1, betad = 0.9,
        a = 1.0, delta = 0.2, phi = 1.0,
        state_scale = 1.0, state_intercept = 0.0,
    )
    wmax = num_states(nf, kmax)
    data = BBLData(nf, 2, wmax, kmax)
    data.invmat = reshape([2.0, 1.0, 1.0, 0.2, 1.0], 1, :)
    alt = AltPolicy("small shift", 1.0, 0.1, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0)
    out = estimate_dynamic_params_ineq(
        data, fill(0.2, nf, wmax), zeros(nf, wmax),
        ones(nf, wmax), zeros(wmax), cfg;
        alt_policies = [alt], max_states = 1, nsim = 2, nper = 2,
        iter_step1 = 20, iter_step2 = 20,
        require_convergence = false, return_diagnostics = true,
        verbose = false, rng = MersenneTwister(4),
    )
    @test length(out) == 4
    @test out[4] isa InequalityDiagnostics
    @test out[4].n_states == 1
    @test isfinite(out[4].step2_objective)
    # With no exit deviations or exits, these moments cannot identify scrap.
    @test out[4].weak_identification
    @test out[4].loading_rank < 2
end

@testset "estimation fidelity: inequality ordered exit cascade" begin
    nf, kmax = 3, 3
    cfg = (
        rlnfirms = nf, kmax = kmax, entry_k = 2,
        betad = 0.9, state_scale = 1.0, state_intercept = 0.0,
    )
    binom = gen_binom_matrix(nf, kmax)
    wmax = num_states(nf, kmax)
    state = [3, 2, 1]
    state_idx = encode(state, binom, nf)
    exit = zeros(nf, wmax)
    exit[2, state_idx] = 1.0
    value = EstimationDynamicHarness.IneqProc._simulate_value(
        state, 3, 1.0, 5.0, 0.0, 0.0, cfg, binom,
        zeros(nf, wmax), exit, fill(100.0, nf, wmax), zeros(wmax),
        ones(1, 1, nf), ones(1, 1), ones(1, 1), nothing,
    )
    # Rank 2's exit forces lower rank 3 (the focal firm) to exit immediately.
    @test value == 5.0
end
