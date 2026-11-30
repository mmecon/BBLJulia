module GaussExactNumericsTests
# Opt-in GAUSS-exact numerics: `llreg(...; rank_rule=:gauss)`, the pooled and
# entry policy estimators evaluated in GAUSS state-index units, and the raw
# (unclamped, unrearranged) entry-cost CDF. Each is checked against an
# independent port of the official `llreg2` procedure.
using Test, BBLJulia, LinearAlgebra, Random, Statistics
const BS = BBLJulia.BBLStateSpace
const LL = BBLJulia.LLReg
const EP = BBLJulia.EstProc
const EE = BBLJulia.EstEntryProc
include(joinpath(@__DIR__, "..", "run_bbl_equil.jl"))

normpdf(x) = exp(-0.5 * x^2) / sqrt(2pi)

# Official GAUSS llreg2: product-of-pdfn weights, z=(x.*w)'x on [1 X],
# weighted-mean fallback when rank(z) < cols(z), where GAUSS rank counts
# singular values above the absolute _svdtol (10e-13); otherwise invpd.
# `X` is (observations, variables), as in GAUSS.
function gauss_llreg2(x0, bw, X, y; svdtol = 1e-12)
    n, k = size(X)
    w = [prod(normpdf((x0[j] - X[i, j]) / bw[j]) for j in 1:k) for i in 1:n]
    keep = w .> 0
    Z = hcat(ones(count(keep)), X[keep, :])
    wk, yk = w[keep], y[keep]
    z = (Z .* wk)' * Z
    if count(>(svdtol), svdvals(z)) < k + 1
        return sum(wk .* yk) / sum(wk), true
    end
    return dot([1.0; x0], inv(Symmetric(z)) * ((Z .* wk)' * yk)), false
end

@testset "GAUSS-exact llreg2 rank rule" begin
    # Far from the data the uncentered z has no singular value above 1e-12,
    # so GAUSS returns the weighted mean; the scale-invariant rule extrapolates.
    X = reshape(Float64[0, 1, 2, 3, 4], 1, :)
    y = 2 .* vec(X) .+ 1
    rel, rel_diag = LL.llreg([30.0], 1.4, X, y; return_diagnostics = true)
    gau, gau_diag = LL.llreg([30.0], 1.4, X, y; return_diagnostics = true,
                             rank_rule = :gauss)
    ref, ref_fallback = gauss_llreg2([30.0], [1.4], permutedims(X), y)
    @test rel ≈ 61.0 atol = 1e-10
    @test !rel_diag.used_fallback
    @test ref_fallback && gau_diag.used_fallback
    @test gau ≈ ref rtol = 1e-12
    @test 8.9 < gau <= 9.0                  # dominated by the point at x = 4
    @test gau_diag.effective_rank < gau_diag.n_parameters
    # Near the data both rules agree with the exact linear fit.
    @test LL.llreg([2.2], 1.4, X, y; rank_rule = :gauss) ≈ 5.4 atol = 1e-10

    # Random two-dimensional designs on integer states: identical fallback
    # decisions and predictions to the reference port.
    rng = MersenneTwister(20070)
    n_fallback = 0
    n_eval = 0
    for trial in 1:40
        nobs = rand(rng, 6:40)
        Xk = Float64.(rand(rng, 1:6, nobs, 2))
        yk = 0.5 .* Xk[:, 1] .- 0.2 .* Xk[:, 2] .+ 0.1 .* randn(rng, nobs)
        bw = [1.4, 1.4]
        for x0 in ([3.0, 2.0], [8.0, 1.0], [15.0, 12.0], [25.0, 1.0])
            ref, ref_fb = gauss_llreg2(x0, bw, Xk, yk)
            val, d = LL.llreg(x0, bw, permutedims(Xk), yk;
                              return_diagnostics = true, rank_rule = :gauss)
            @test d.used_fallback == ref_fb
            @test val ≈ ref rtol = 1e-7 atol = 1e-9
            n_fallback += ref_fb
            n_eval += 1
        end
    end
    @test 0 < n_fallback < n_eval           # both branches are exercised

    # Underflowed observations are dropped exactly as GAUSS drops w <= 0.
    Xu = reshape(Float64[0, 1, 2, 500], 1, :)
    yu = [1.0, 2.0, 3.0, 1000.0]
    @test LL.llreg([1.0], 1.0, Xu, yu; rank_rule = :gauss) ≈
          gauss_llreg2([1.0], [1.0], permutedims(Xu), yu)[1] atol = 1e-10

    @test_throws ArgumentError LL.llreg([1.0], 1.0, X, y; rank_rule = :bogus)
    @test_throws ArgumentError LL.llreg([1.0], 1.0, X, y; rank_rule = :gauss,
                                        gauss_svdtol = -1.0)
end

# Synthetic pooled policy panel in quality units w = s*k + b with sorted states.
function pooled_policy_fixture(; nf = 2, kmax = 12, nobs = 160,
                               scale = 1.5, intercept = -25.0, seed = 11)
    rng = MersenneTwister(seed)
    data = BBLData(nf, nobs, BS.num_states(nf, kmax), kmax)
    rows = zeros(nobs, nf + 3)
    for i in 1:nobs
        k = sort(rand(rng, 0:5, nf); rev = true)
        k[1] = max(k[1], 1)
        rank = rand(rng, findall(>(0), k))
        rows[i, 1:nf] .= scale .* k .+ intercept
        rows[i, nf + 1] = rank
        rows[i, nf + 2] = max(0.0, 1.0 + 0.3 * k[rank] - 0.1 * sum(k) + 0.2 * randn(rng))
        rows[i, nf + 3] = clamp(0.6 - 0.1 * k[rank] + 0.1 * randn(rng), -0.2, 1.2)
    end
    data.invmat = rows
    return data
end

@testset "GAUSS-exact pooled policies run in state-index units" begin
    nf, kmax, scale, intercept = 2, 12, 1.5, -25.0
    data = pooled_policy_fixture(; nf, kmax, scale, intercept)
    bw_k = 1.4                               # GAUSS invbw/exitbw in k units
    fit(rule) = EP.estimate_policy_functions(data, bw_k * scale, bw_k * scale;
        replication_mode = :gauss, state_scale = scale,
        state_intercept = intercept, verbose = false, rank_rule = rule)
    inv_g, exit_g = fit(:gauss)
    inv_r, exit_r = fit(:relative)

    # Reference: the GAUSS regression on k-unit statemats, own state first.
    obs = data.invmat
    active = [i for i in axes(obs, 1) if obs[i, Int(obs[i, nf + 1])] > intercept + 1e-10]
    order(r) = vcat(r, [j for j in 1:nf if j != r])
    Xk = vcat([((obs[i, order(Int(obs[i, nf + 1]))] .- intercept) ./ scale)' for i in active]...)
    yinv, yexit = obs[active, nf + 2], obs[active, nf + 3]
    binom = BS.gen_binom_matrix(nf, kmax)
    n_fallback = 0
    n_eval = 0
    for w in 1:data.wmax
        state = BS.decode(w, binom, nf)
        for r in 1:nf
            state[r] > 0 || continue
            x0 = Float64.(state[order(r)])
            ref_inv, fb_inv = gauss_llreg2(x0, [bw_k, bw_k], Xk, yinv)
            ref_exit, fb_exit = gauss_llreg2(x0, [bw_k, bw_k], Xk, yexit)
            @test inv_g[r, w] ≈ max(ref_inv, 0.0) rtol = 1e-7 atol = 1e-8
            @test exit_g[r, w] ≈ ref_exit rtol = 1e-7 atol = 1e-8
            n_fallback += fb_inv + fb_exit
            n_eval += 2
        end
    end
    @test 0 < n_fallback < n_eval
    # The two rules genuinely differ far from the data.
    @test maximum(abs.(exit_g .- exit_r)) > 0.1

    # The rule is tied to the GAUSS pooled design in raw units.
    @test_throws ArgumentError EP.estimate_policy_functions(data, 2.1, 2.1;
        replication_mode = :extended, state_scale = scale,
        state_intercept = intercept, verbose = false, rank_rule = :gauss)
    @test_throws ArgumentError EP.estimate_policy_functions(data, 2.1, 2.1;
        replication_mode = :gauss, standardize = true, state_scale = scale,
        state_intercept = intercept, verbose = false, rank_rule = :gauss)
    @test_throws ArgumentError EP.estimate_policy_functions(data, 2.1, 2.1;
        replication_mode = :gauss, state_scale = scale,
        state_intercept = intercept, verbose = false, rank_rule = :bogus)

    # Default behavior is untouched: omitting the keyword equals :relative.
    inv_d, exit_d = EP.estimate_policy_functions(data, bw_k * scale, bw_k * scale;
        replication_mode = :gauss, state_scale = scale,
        state_intercept = intercept, verbose = false)
    @test inv_d == inv_r && exit_d == exit_r
end

@testset "GAUSS-exact entry CCP runs in state-index units" begin
    # Data on k <= 4; evaluation up to k = 20 reaches the GAUSS fallback region.
    nf, kmax, scale, intercept = 3, 20, 1.5, -25.0
    cfg = (rlnfirms = nf, kmax = kmax, wmax = BS.num_states(nf, kmax),
           wmax2 = BS.num_states(nf - 1, kmax),
           state_scale = scale, state_intercept = intercept)
    binom = BS.gen_binom_matrix(nf, kmax)
    rng = MersenneTwister(5)
    records = Any[]
    for _ in 1:300
        k = sort(rand(rng, 0:4, nf - 1); rev = true)
        idx = BS.encode(k, binom, nf - 1)
        push!(records, (idx, rand(rng) < 0.6 - 0.1 * k[1]))
        rand(rng) < 0.1 && push!(records, nothing)
    end
    bw_k = 1.4
    fit(rule) = EP.estimate_entry_policy(records, cfg, [bw_k, bw_k] .* scale;
        return_diagnostics = true, verbose = false, rank_rule = rule)
    ent_g, diag_g = fit(:gauss)
    ent_r, diag_r = fit(:relative)

    kept = [r for r in records if r !== nothing]
    Xk = vcat([Float64.(BS.decode2(r[1], binom, nf))' for r in kept]...)
    y = [r[2] ? 1.0 : 0.0 for r in kept]
    n_fallback = 0
    for w in 1:cfg.wmax
        state = BS.decode(w, binom, nf)
        if state[end] != 0
            @test ent_g[w] == 0.0
            continue
        end
        ref, fb = gauss_llreg2(Float64.(state[1:nf-1]), [bw_k, bw_k], Xk, y)
        @test ent_g[w] ≈ clamp(ref, 0.0, 1.0) rtol = 1e-7 atol = 1e-8
        n_fallback += fb
    end
    @test diag_g.n_local_linear_fallbacks == n_fallback > 0
    @test diag_g.n_local_linear_fallbacks > diag_r.n_local_linear_fallbacks
    @test diag_g.bandwidth == diag_r.bandwidth == [bw_k, bw_k] .* scale
    @test EP.estimate_entry_policy(records, cfg, [bw_k, bw_k] .* scale;
        verbose = false) == ent_r
    @test_throws ArgumentError EP.estimate_entry_policy(records, cfg, [2.1, 2.1];
        verbose = false, rank_rule = :bogus)
end

@testset "GAUSS-exact raw entry-cost CDF" begin
    quants = [-1.0, 2.0, 6.0, 30.0]
    edv = [1.0, 2.0, 3.0]
    prob = [0.2, 0.4, 0.6]
    default, d0 = EE._fit_entry_cdf(quants, 2.0, edv, prob)
    raw, d1 = EE._fit_entry_cdf(quants, 2.0, edv, prob; monotone = false,
                                bound = false)
    graw, d2 = EE._fit_entry_cdf(quants, 2.0, edv, prob; monotone = false,
                                 bound = false, rank_rule = :gauss)
    # Linear extrapolation beyond [0,1] is reported, not clamped.
    @test raw[1:3] ≈ [-0.2, 0.4, 1.2] atol = 1e-12
    @test raw[4] ≈ 6.0 atol = 1e-8
    @test raw == d1.raw_cdf == d1.bounded_cdf
    @test default ≈ [0.0, 0.4, 1.0, 1.0] atol = 1e-12
    # At q = 30 GAUSS falls back to the local mean (near the top probability).
    ref = [gauss_llreg2([q], [2.0], reshape(edv, :, 1), prob)[1] for q in quants]
    @test graw ≈ ref rtol = 1e-10
    @test graw[1:3] ≈ raw[1:3] atol = 1e-10
    @test d2.local_linear_fallback == [false, false, false, true]
    @test 0.59 < graw[4] < 0.6
    @test d2.monotone_max_adjustment == 0.0
    # When every weight underflows GAUSS has no answer (0/0 on an empty
    # selection); the port returns the finite, scale-free local mean instead.
    @test isnan(gauss_llreg2([100.0], [2.0], reshape(edv, :, 1), prob)[1])
    @test LL.llreg([100.0], 2.0, reshape(edv, 1, :), prob;
                   rank_rule = :gauss) ≈ 0.6 atol = 1e-10

    # End to end through estentryqs: the returned CDF is the raw fit.
    nf, kmax = 3, 5
    wmax, wmax2 = BS.num_states(nf, kmax), BS.num_states(nf - 1, kmax)
    binom = BS.gen_binom_matrix(nf, kmax)
    profit = zeros(nf, wmax)
    for w in 1:wmax
        s = BS.decode(w, binom, nf)
        for j in 1:nf
            profit[j, w] = s[j] > 0 ? 1.0 + s[j] : 0.0
        end
    end
    support = zeros(wmax2)
    entryllrg = zeros(wmax)
    for (k, pr) in (([1, 0], 0.9), ([3, 1], 0.5), ([5, 4], 0.1))
        support[BS.encode(k, binom, nf - 1)] = 1.0
        entryllrg[BS.encode(vcat(k, 0), binom, nf)] = pr
    end
    p = EntryParams(nf, wmax2, 30, 6, kmax, 2, 0.9, support, entryllrg,
                    zeros(nf, wmax), zeros(nf, wmax), profit, [1.0, 0.0])
    grid = collect(range(-20.0, 40.0; length = 9))
    run(; kw...) = estentryqs(grid, 1.0, [1.0, 2.0], p;
        rng = MersenneTwister(3), verbose = false, return_diagnostics = true, kw...)
    cdf_exact, dx = run(monotone = false, bound = false, rank_rule = :gauss)
    cdf_default, dd = run()
    @test length(dx.observed_states) == 3
    @test dx.entry_values == dd.entry_values  # simulation is unaffected
    @test sort(dx.probabilities) ≈ [0.1, 0.5, 0.9]
    @test cdf_exact == dx.raw_cdf
    ref = [gauss_llreg2([q], [1.0], reshape(dx.entry_values, :, 1),
                        dx.probabilities)[1] for q in grid]
    @test cdf_exact ≈ ref rtol = 1e-8 atol = 1e-10
    @test any(dx.local_linear_fallback)
    @test dd.bounded_cdf == clamp.(dd.raw_cdf, 0.0, 1.0)
    @test all(0.0 .<= cdf_default .<= 1.0) && issorted(cdf_default)
    @test cdf_default == run()[1]
    @test_throws ArgumentError run(rank_rule = :bogus)
end

@testset "gauss_exact driver switch validation" begin
    cfg = BBLJulia.BBLConfig.get_params(
        rlnfirms = 2, kmax = 6, entry_k = 3, numtimes = 12, subsamplen = 6,
        bootstrap_block_length = 3, nsim = 2, nentrysim = 2, nper = 2, ni = 2,
        nbs = 1, nsubsamples = 1,
    )
    data = BBLData(2, cfg.numtimes, cfg.wmax, cfg.kmax)
    data.demand_instruments = zeros(cfg.numtimes, 2, 1)
    data.demand_instrument_names = [:rival_state]
    @test_throws ArgumentError BBLJulia.Estimation.estimate_from_data(data, cfg;
        replication_mode = :extended, gauss_exact = true, verbose = false)
    @test_throws ArgumentError main(; replication_mode = :extended,
                                    gauss_exact = true)
end

end # module GaussExactNumericsTests
