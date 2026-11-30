module GaussReplicationSuite

using Test, Random, LinearAlgebra, SHA, TOML
using BBLJulia
include(joinpath(@__DIR__, "..", "run_bbl_equil.jl"))

const BS = BBLJulia.BBLStateSpace
const EP = BBLJulia.EstProc
const WP = BBLJulia.WProc
const MI = BBLJulia.BBL.MomentIdentification

@testset "GAUSS pooled policy symmetry and rank support" begin
    data = BBLData(2, 2, BS.num_states(2, 2), 2)
    data.invmat = [1.0 1.0 1.0 1.0 0.0; 1.0 1.0 2.0 9.0 1.0]
    binom = BS.gen_binom_matrix(2, 2)
    tied = BS.encode([1, 1], binom, 2)
    fit(mode) = EP.estimate_policy_functions(data, 1.4, 1.4;
        replication_mode = mode, state_scale = 1.0, state_intercept = 0.0,
        verbose = false)
    inv, ex = fit(:gauss)
    @test inv[:, tied] ≈ [5.0, 5.0]
    @test ex[:, tied] ≈ [0.5, 0.5]
    inv_ext, ex_ext = fit(:extended)
    @test inv_ext[:, tied] ≈ [1.0, 9.0]
    @test ex_ext[:, tied] ≈ [0.0, 1.0]
    # A previously unobserved rank can use the symmetric pooled sample.
    data.invmat = data.invmat[1:1, :]
    @test fit(:gauss)[1][:, tied] ≈ [1.0, 1.0]
    empty = BS.encode([1, 0], binom, 2)
    @test fit(:gauss)[1][2, empty] == 0.0
    @test_throws ArgumentError fit(:typo)
    data.invmat = zeros(0, 5)
    @test_throws ArgumentError fit(:gauss)

    # Own/rival coordinates must move with the focal rank, not stay in
    # sorted-industry order. An affine rule is recovered exactly at either rank.
    data2 = BBLData(2, 3, BS.num_states(2, 3), 3)
    data2.invmat = [2.0 1.0 2.0 8.0 0.0;
                   3.0 1.0 1.0 9.0 0.0;
                   2.0 2.0 2.0 10.0 0.0]
    pooled, _ = EP.estimate_policy_functions(data2, 1.4, 1.4;
        replication_mode = :gauss, state_scale = 1.0, state_intercept = 0.0,
        verbose = false)
    @test pooled[:, BS.encode([3, 2], BS.gen_binom_matrix(2, 3), 2)] ≈ [12.0, 13.0]
end

@testset "GAUSS raw exit indices preserve counterfactual W vectors" begin
    data = BBLData(2, 3, BS.num_states(2, 3), 3)
    data.invmat = [2.0 1.0 1.0 0.0 0.0;
                  3.0 1.0 1.0 0.0 1.0;
                  2.0 2.0 1.0 0.0 0.0]
    binom = BS.gen_binom_matrix(2, 3)
    w = BS.encode([1, 1], binom, 2)
    outputs = Dict(mode => EP.estimate_policy_functions(data, 1.4, 1.4;
        replication_mode = mode, state_scale = 1.0, state_intercept = 0.0,
        verbose = false) for mode in (:gauss, :extended))
    @test outputs[:gauss][2][1, w] ≈ -1.0
    @test outputs[:extended][2][1, w] == 0.0
    function simulate_w(mode)
        inv, ex = outputs[mode]
        p = WP.WSimParams(2, 3, 2, 1, 1, 0.9, [1.0, 0.0], inv, ex,
                         fill(2.0, 2, data.wmax), zeros(data.wmax))
        return first(WP.wmaker(0.0, 0.75, [1, 1], 1, p, binom;
                              rng = MersenneTwister(1)))
    end
    @test simulate_w(:gauss) == [0.0, 0.0, 0.0]
    @test simulate_w(:extended) == [2.0, 0.0, -1.0]
end

@testset "payoff identification requires independent active loadings" begin
    # Both inequalities are violated, but phi is entirely absent.
    w = [-1.0 -1.0 0.0; 0.0 1.0 0.0]
    b, _, d = WP.estimate_md_params(w; n_starts = 2, return_diagnostics = true)
    @test d.converged
    @test d.binding_share == 1.0
    @test d.weak_identification
    @test d.loading_rank == d.active_loading_rank == 1
    @test d.min_curvature == 0.0
    @test WP.wmd_objective([b[1], 0.0], w) == WP.wmd_objective([b[1], 30.0], w)
    # Dependent nonzero columns also leave an unidentified linear combination.
    @test MI.moment_identification([1.0 2.0; -1.0 -2.0], [-1.0, -1.0]).weak_identification
    # Full global rank does not suffice if only one coefficient enters the
    # currently penalized moments; the other has a locally flat profile.
    flat = MI.moment_identification(Matrix{Float64}(I, 2, 2), [-1.0, 10.0])
    @test flat.loading_rank == 2
    @test flat.active_loading_rank == 1
    @test flat.weak_identification
    identified = MI.moment_identification(Matrix{Float64}(I, 2, 2), [-1.0, -1.0])
    @test !identified.weak_identification
    @test identified.min_curvature ≈ 1.0
    # Weighted curvature must reflect an almost-flat direction as well.
    weighted = MI.moment_identification(Matrix{Float64}(I, 2, 2), [-1.0, -1.0];
                                       weight = Diagonal([1.0, 1e-12]))
    @test weighted.weak_identification
    @test MI.moment_identification(zeros(0, 2), Float64[]).weak_identification
    # Many uninformative, satisfied inequalities must not turn a strictly
    # curved criterion into an identification failure merely by dilution.
    curved = [-1.0 -1.0 0.0; 0.0 1.0 0.0; 5.0 0.0 -1.0; -7.0 0.0 1.0]
    diluted = vcat(curved, hcat(ones(196), zeros(196, 2)))
    _, _, dilute_diag = WP.estimate_md_params(diluted;
        n_starts = 2, return_diagnostics = true)
    @test dilute_diag.converged
    @test dilute_diag.low_binding_share
    @test !dilute_diag.weak_identification
    @test dilute_diag.loading_rank == dilute_diag.active_loading_rank == 2
end

function fixture_equilibrium(cfg; terminal_exit = false)
    nf, nw = cfg.rlnfirms, cfg.wmax
    binom = BS.gen_binom_matrix(nf, cfg.kmax)
    full = BS.encode([1, 1], binom, nf)
    vacancy = BS.encode([1, 0], binom, nf)
    v = fill(cfg.phi + 1, nf, nw)
    v[2, full] = cfg.phi
    terminal_exit && (v[1, vacancy] = cfg.phi)
    price, quant = fill(4.0, nf, nw), ones(nf, nw)
    price[1, vacancy] = 5.1
    quant[1, vacancy] = 2.0
    return EquilibriumData(v, zeros(nf, nw), zeros(nf, nw), zeros(nw),
        fill(7.0, nf, nw), zeros(nw), zeros(nf, nw), zeros(nw), zeros(nw),
        quant, price; calibration = cfg)
end

@testset "post-exit market outcomes include the terminal observation" begin
    cfg = get_params(rlnfirms = 2, kmax = 1, entry_k = 1, numtimes = 2, delta = 0.0)
    binom = BS.gen_binom_matrix(2, 1)
    eq = fixture_equilibrium(cfg)
    data = simulate_equilibrium(eq, cfg, binom; rng = MersenneTwister(2))
    @test data.dstate[1, :] == [1, 1]
    @test data.dexit[1, :] == [0, 1]
    @test data.dprice[1, :] == [5.1, 0.0]
    @test data.dquant[1, :] == [2.0, 0.0]
    @test data.dprice[2, :] == [5.1, 0.0]
    @test data.dquant[2, :] == [2.0, 0.0]
    final_exit = simulate_equilibrium(fixture_equilibrium(cfg; terminal_exit = true),
                                     cfg, binom; rng = MersenneTwister(2))
    @test final_exit.dexit[2, 1] == 1.0
    @test final_exit.dquant[2, :] == [0.0, 0.0]
    @test final_exit.dprice[2, :] == [0.0, 0.0]
end

@testset "oracle profits and explicit static-demand conventions" begin
    cfg = get_params(rlnfirms = 2, kmax = 1, entry_k = 1, numtimes = 2)
    eq = fixture_equilibrium(cfg)
    p = ModelParams(2, cfg.wmax, cfg.M, fill(cfg.mc, 2), cfg.income,
                    cfg.alpha, cfg.beta, cfg.wstar, cfg.state_scale, cfg.state_intercept)
    for mode in (:gauss, :extended)
        oracle = validation_profit_matrix(eq, p, cfg;
            validation_mode = :oracle, replication_mode = mode)
        @test oracle == eq.profit
        @test oracle !== eq.profit
    end
    binom = BS.gen_binom_matrix(2, 1)
    vacancy = BS.encode([1, 0], binom, 2)
    gauss = statprofs(p, 1; replication_mode = :gauss)
    extended = statprofs(p, 1; replication_mode = :extended)
    # Independent one-market solve retaining the low-quality empty product.
    _, _, reference = solve_market(cfg.state_scale .* [1, 0] .+ cfg.state_intercept, p)
    @test gauss[:, vacancy] ≈ reference
    @test gauss[2, vacancy] > 0.0
    @test extended[2, vacancy] == 0.0
    @test extended[1, vacancy] > gauss[1, vacancy]
    @test validation_profit_matrix(eq, p, cfg;
        validation_mode = :end_to_end, replication_mode = :gauss) == gauss
    @test_throws ArgumentError statprofs(p, 1; replication_mode = :typo)
end

@testset "equilibrium calibration is bound to the reference files" begin
    cfg = get_params(rlnfirms = 2, kmax = 1, entry_k = 1, numtimes = 2)
    eq = fixture_equilibrium(cfg)
    @test validate_equilibrium_calibration(eq, cfg) == cfg
    @test validate_equilibrium_calibration(eq, merge(cfg, (numtimes = 500,
        nsim = 30, nentrysim = 40, entrybw = [0.8], nper = 60))) == cfg
    for key in keys(BBLJulia.LoadEquil.REFERENCE_CALIBRATION)
        changed = merge(cfg, NamedTuple{(key,)}((getproperty(cfg, key) + 0.25,)))
        @test_throws ArgumentError validate_equilibrium_calibration(eq, changed)
    end
    @test_throws ArgumentError simulate_equilibrium(eq, merge(cfg, (phi = 6.25,)),
        BS.gen_binom_matrix(2, 1); rng = MersenneTwister(1))

    # Small synthetic files exercise unrecognized provenance, a correct custom
    # manifest, and a stale manifest without requiring the optional GAUSS data.
    dir = mktempdir(; prefix = "bbl_calibration_test_", cleanup = false)
    files = BBLJulia.LoadEquil.equilibrium_files(2)
    arrays = (vcat(vec(eq.v), vec(eq.x), vec(eq.p), eq.isentry),
        vcat(vec(eq.profit), eq.csurplus, vec(eq.share), eq.pmcmargm, eq.concentm),
        vcat(vec(eq.squant), vec(eq.sprice)))
    for (name, values) in zip(files, arrays)
        write(joinpath(dir, name), join(values, "\n"))
    end
    unknown = load_equilibrium(dir, 2, cfg.wmax)
    @test unknown.calibration === nothing
    @test_throws ArgumentError validate_equilibrium_calibration(unknown, cfg)
    values = Dict(string(k) => getproperty(cfg, k)
        for k in keys(BBLJulia.LoadEquil.REFERENCE_CALIBRATION))
    values["investment_cost"] = 1.0
    # Heterogeneous value types are intentional in the TOML metadata.
    calibration = Dict{String,Any}(values)
    calibration["entry_cost_distribution"] = "uniform"
    hashes = Dict(name => bytes2hex(open(sha256, joinpath(dir, name))) for name in files)
    manifest = joinpath(dir, "equilibrium_calibration.toml")
    open(manifest, "w") do io
        TOML.print(io, Dict("calibration" => calibration, "sha256" => hashes))
    end
    loaded = load_equilibrium(dir, 2, cfg.wmax)
    @test validate_equilibrium_calibration(loaded, cfg).phi == cfg.phi
    @test loaded.profit == eq.profit
    hashes[first(files)] = repeat("0", 64)
    open(manifest, "w") do io
        TOML.print(io, Dict("calibration" => calibration, "sha256" => hashes))
    end
    @test_throws ArgumentError load_equilibrium(dir, 2, cfg.wmax)
    missing = joinpath(dir, "missing")
    @test find_equilibrium_dir(missing) === nothing
    @test_throws ArgumentError find_equilibrium_dir(missing; required = true)
end

end # module
