module ContinuousTimeValidationTests
# Regression checks of `ContinuousTime.solve_ct_mpe` and `simulate_ct` against
# the independent reference in validation/ct_reference.jl (exact policy
# evaluation, numerical best responses, period-Δ game, generator). The full
# study at the default calibration is validation/ct_solver_validation.jl;
# see CT_SOLVER_VALIDATION.md.
using Test, Random, BBLJulia
include(joinpath(@__DIR__, "..", "validation", "ct_reference.jl"))
const R = CTReference
const CT = BBLJulia.ContinuousTime
const BS = BBLJulia.BBLStateSpace

const BASE = BBLJulia.BBLConfig.get_params()

active_cells(g) = [(i, w) for w in 1:g.wmax for i in 1:g.nf if g.states[w][i] > 0]

@testset "CT closed form: one firm, two quality levels" begin
    cfg = CT.CTConfig(rlnfirms = 1, kmax = 2, wmax = 3, M = BASE.M, mc = BASE.mc,
        income = BASE.income, alpha = BASE.alpha, beta = BASE.beta,
        wstar = BASE.wstar, state_scale = 10.0, state_intercept = -30.0,
        phi = 0.0, entry_k = 1, x_entryl = 1e6, x_entryh = 2e6,
        rho = 0.08, lambda_d = 1.2, lambda_E = 0.0, a = 1.25)
    res = CT.solve_ct_mpe(cfg; tol = 1e-13, maxiter = 200_000, verbose = false)
    @test res.converged
    g = R.Game(cfg, res.profit)
    w1, w2 = R.encode(g, [1]), R.encode(g, [2])
    π1, π2 = res.profit[1, w1], res.profit[1, w2]
    @test π2 > π1 > 0                       # investment has a real payoff
    # V2 = (π2 + λ_d V1)/(ρ + λ_d); V1 = max_x (π1 − x + h(x)V2)/(ρ + h(x)).
    cont(x, V2) = (π1 - x + R.hazard(g, x) * V2) / (cfg.rho + R.hazard(g, x))
    V1 = π1 / cfg.rho
    V2 = 0.0
    for _ in 1:200_000
        V2 = (π2 + cfg.lambda_d * V1) / (cfg.rho + cfg.lambda_d)
        V1new = cont(R.golden_max(x -> cont(x, V2), 0.0, 10 * V2), V2)
        done = abs(V1new - V1) < 1e-14 * (1 + abs(V1))
        V1 = V1new
        done && break
    end
    V2 = (π2 + cfg.lambda_d * V1) / (cfg.rho + cfg.lambda_d)
    xstar = R.golden_max(x -> cont(x, V2), 0.0, 10 * V2)
    @test res.v[1, w1] ≈ V1 atol = 1e-9
    @test res.v[1, w2] ≈ V2 atol = 1e-9
    @test res.x[1, w1] ≈ xstar atol = 1e-6
    @test xstar > 0.1
    @test res.x[1, w2] == 0.0               # no investment at kmax
end

# Small duopoly with exit, positive investment and interior entry probabilities.
function duopoly()
    kmax = 10
    cfg = CT.CTConfig(rlnfirms = 2, kmax = kmax, wmax = BS.num_states(2, kmax),
        M = BASE.M, mc = BASE.mc, income = BASE.income, alpha = BASE.alpha,
        beta = BASE.beta, wstar = BASE.wstar, state_scale = 4.0,
        state_intercept = -30.0, phi = 6.0, entry_k = 4, x_entryl = 4.0,
        x_entryh = 12.0, rho = -log(BASE.betad), lambda_d = -log(1 - BASE.delta),
        lambda_E = 1.0, a = BASE.a)
    res = CT.solve_ct_mpe(cfg; tol = 1e-10, maxiter = 200_000, verbose = false)
    return cfg, res, R.Game(cfg, res.profit)
end
const CFG, RES, GAME = duopoly()

@testset "CT duopoly: exact evaluation and best responses" begin
    cfg, res, g = CFG, RES, GAME
    @test res.converged
    cells = active_cells(g)
    # The fixture is not degenerate.
    @test count(res.isexit[i, w] for (i, w) in cells) >= 10
    @test count(res.x[i, w] > 1e-8 for (i, w) in cells) >= 50
    @test count(p -> 0 < p < 1, res.isentry) >= 5

    Vx = R.evaluate(g, res.x, res.isexit, res.eta)
    @test maximum(abs(Vx[i, w] - res.v[i, w]) for (i, w) in cells) <= 1e-7
    T, Xb, Eb, etab = R.improve(g, Vx, res.x, res.isexit, res.eta)
    @test maximum(abs(T[i, w] - Vx[i, w]) for (i, w) in cells) <= 1e-8
    @test maximum(abs(Xb[i, w] - res.x[i, w]) for (i, w) in cells) <= 1e-6
    @test Eb == res.isexit
    @test maximum(abs.(etab .- res.eta)) <= 1e-9
    # Damped updates drive these to zero geometrically rather than exactly.
    @test maximum(res.x[i, w] for (i, w) in cells if g.states[w][i] == g.kmax) <= 1e-12
    @test maximum(res.x[i, w] for (i, w) in cells if res.isexit[i, w]) <= 1e-12
    @test res.h ≈ R.hazard.(Ref(g), res.x)
    @test res.eta ≈ cfg.lambda_E .* res.isentry
end

@testset "CT duopoly: period-Δ equilibria converge at rate O(Δ)" begin
    res, g = RES, GAME
    Vct = R.evaluate(g, res.x, res.isexit, res.eta)
    gaps = Float64[]
    for Δ in (0.02, 0.01)
        sol = R.solve_period_game(g, res.x, res.isexit, res.eta; Δ)
        @test sol.converged
        @test sol.isexit == res.isexit
        cells = [(i, w) for (i, w) in active_cells(g) if !res.isexit[i, w]]
        push!(gaps, maximum(abs(sol.V[i, w] - Vct[i, w]) for (i, w) in cells))
    end
    @test gaps[2] < gaps[1]
    @test 1.8 <= gaps[1] / gaps[2] <= 2.2
end

@testset "CT duopoly: simulator transitions, accounting and event rates" begin
    cfg, res, g = CFG, RES, GAME
    bad_transition = bad_flow = bad_exit = bad_pending = 0
    counts = Dict{Symbol,Float64}()
    expected = Dict{Symbol,Float64}()
    for seed in (101, 202)
        log = CT.simulate_ct(res, cfg; T_end = 5_000.0, start_state = [5, 3],
                             rng = MersenneTwister(seed))
        for k in eachindex(log.times)
            wb, wa, ev, act = log.w_before[k], log.w_after[k], log.event[k], log.actor[k]
            s = g.states[wb]
            if ev === :exit
                E = R.exiters(g, wb, res.isexit)
                bad_exit += !(act in E) || wa != R.after_exit(g, wb, E, 0)[1]
                continue
            end
            isempty(R.exiters(g, wb, res.isexit)) || (bad_pending += 1)
            τ = log.duration[k]
            for j in 1:g.nf
                bad_flow += log.flow_profit_firms[k, j] !=
                            (s[j] > 0 ? res.profit[j, wb] * τ : 0.0)
            end
            # Exposure at wb times every possible event rate.
            for e in R.jumps(g, wb, 0)
                r = e[1] === :up ? res.h[e[2], wb] :
                    e[1] === :down ? cfg.lambda_d : res.eta[wb]
                key = e[1] === :up ? Symbol("up", e[2]) : e[1]
                expected[key] = get(expected, key, 0.0) + r * τ
            end
            if ev === :censor
                bad_transition += wa != wb
                continue
            end
            target = if ev === :own_up
                ns = copy(s); ns[act] += 1; R.settle(g, ns, 0)[1]
            elseif ev === :down
                R.settle(g, [x > 0 ? max(x - 1, 1) : 0 for x in s], 0)[1]
            else
                ns = copy(s); ns[end] = cfg.entry_k; R.settle(g, ns, 0)[1]
            end
            bad_transition += wa != target
            key = ev === :own_up ? Symbol("up", act) : ev
            counts[key] = get(counts, key, 0.0) + 1
        end
    end
    @test bad_transition == 0
    @test bad_flow == 0
    @test bad_exit == 0
    @test bad_pending == 0
    @test sum(values(counts)) > 5_000
    for (kind, E) in expected
        E >= 50 || continue
        z = (get(counts, kind, 0.0) - E) / sqrt(E)
        @test abs(z) < 4
    end
end

end # module ContinuousTimeValidationTests
