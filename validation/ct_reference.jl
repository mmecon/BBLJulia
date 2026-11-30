# Independent reference implementation of the continuous-time (Doraszelski–Judd
# style) game solved by `ContinuousTime.solve_ct_mpe`. It shares only the state
# encoding with the package (validated separately against the original C code).
# Transitions, rank tracking, exact policy evaluation, best responses and the
# period-Δ discretization are written from the model description, not from the
# solver's code.
#
# Model (rates per unit time): firm k moves up one state at rate
# h(x_k) = a x_k / (1 + a x_k); one industry-wide event at rate λ_d moves every
# active firm down one state (floored at 1); when the last slot is empty an
# entrant arrives at rate λ_E and enters at `entry_k` with probability
# F(V_entrant), F uniform on [x_entryl, x_entryh]; exit at scrap value φ is
# instantaneous. States are sorted in descending order; ties keep their order.

module CTReference

using LinearAlgebra, SparseArrays, Random
using BBLJulia
const BS = BBLJulia.BBLStateSpace

struct Game
    nf::Int
    kmax::Int
    wmax::Int
    binom::Matrix{Int}
    states::Vector{Vector{Int}}
    profit::Matrix{Float64}
    rho::Float64
    lambda_d::Float64
    lambda_E::Float64
    a::Float64
    phi::Float64
    entry_k::Int
    xl::Float64
    xh::Float64
end

function Game(ctcfg, profit::AbstractMatrix)
    binom = BS.gen_binom_matrix(ctcfg.rlnfirms, ctcfg.kmax)
    states = [BS.decode(w, binom, ctcfg.rlnfirms) for w in 1:ctcfg.wmax]
    return Game(ctcfg.rlnfirms, ctcfg.kmax, ctcfg.wmax, binom, states,
                Matrix{Float64}(profit), ctcfg.rho, ctcfg.lambda_d,
                ctcfg.lambda_E, ctcfg.a, ctcfg.phi, ctcfg.entry_k,
                ctcfg.x_entryl, ctcfg.x_entryh)
end

hazard(g::Game, x) = g.a * x / (1 + g.a * x)
encode(g::Game, s) = BS.encode(s, g.binom, g.nf)

"Stable descending re-sort of `ns`; returns (state index, new rank of `me`; 0 if `me == 0`)."
function settle(g::Game, ns::Vector{Int}, me::Int)
    perm = sortperm(ns; rev = true, alg = Base.Sort.MergeSort)
    return encode(g, ns[perm]), me == 0 ? 0 : findfirst(==(me), perm)
end

exiters(g::Game, w::Int, isexit) =
    [k for k in 1:g.nf if g.states[w][k] > 0 && isexit[k, w]]

"State reached when the firms in `E` leave at once, tracking `me`."
function after_exit(g::Game, w::Int, E, me::Int)
    ns = copy(g.states[w])
    ns[E] .= 0
    return settle(g, ns, me)
end

"Follow instantaneous exits until a state with no exiting firm is reached."
function resolve_exits(g::Game, w::Int, isexit)
    seen = 0
    while true
        E = exiters(g, w, isexit)
        isempty(E) && return w
        w = after_exit(g, w, E, 0)[1]
        (seen += 1) > g.nf && error("exit chain did not terminate")
    end
end

"""
Jump events with possibly positive rate at a state, tracking firm `me`:
tuples `(kind, actor, target_state, rank_of_me)`. Up moves at `kmax` and a
down move when every active firm is at state 1 are self-loops and are omitted.
"""
function jumps(g::Game, w::Int, me::Int)
    s = g.states[w]
    out = Tuple{Symbol,Int,Int,Int}[]
    for k in 1:g.nf
        0 < s[k] < g.kmax || continue
        ns = copy(s)
        ns[k] += 1
        push!(out, (:up, k, settle(g, ns, me)...))
    end
    if any(>(1), s)
        ns = [x > 0 ? max(x - 1, 1) : 0 for x in s]
        push!(out, (:down, 0, settle(g, ns, me)...))
    end
    if s[end] == 0
        ns = copy(s)
        ns[end] = g.entry_k
        push!(out, (:entry, 0, settle(g, ns, me)...))
    end
    return out
end

event_rate(g::Game, ev, w, X, eta) =
    ev[1] === :up ? hazard(g, X[ev[2], w]) :
    ev[1] === :down ? g.lambda_d : eta[w]

"Entry probability per arrival implied by the values `V` at an entry state."
function entry_prob(g::Game, w::Int, V)
    s = g.states[w]
    s[end] == 0 || return 0.0
    ns = copy(s)
    ns[end] = g.entry_k
    wt, r = settle(g, ns, g.nf)
    return clamp((V[r, wt] - g.xl) / (g.xh - g.xl), 0.0, 1.0)
end

"""
Coefficients of the period-Δ Bellman equation divided by Δ:
(c0 + b Σ r) V − b Σ r V_e = π − x, with c0 = (1 − e^{−ρΔ})/Δ and b = e^{−ρΔ}.
Δ = 0 is the continuous-time HJB: c0 = ρ, b = 1.
"""
coefs(g::Game, Δ) = Δ == 0 ? (g.rho, 1.0) : (-expm1(-g.rho * Δ) / Δ, exp(-g.rho * Δ))

"Exact value of every active firm under fixed policies (sparse linear solve)."
function evaluate(g::Game, X, isexit, eta; Δ::Real = 0.0)
    c0, b = coefs(g, Δ)
    idx = zeros(Int, g.nf, g.wmax)
    n = 0
    for w in 1:g.wmax, i in 1:g.nf
        g.states[w][i] > 0 && (idx[i, w] = (n += 1))
    end
    I = Int[]; J = Int[]; A = Float64[]
    rhs = zeros(n)
    entry!(r, c, v) = (push!(I, r); push!(J, c); push!(A, v))
    for w in 1:g.wmax
        E = exiters(g, w, isexit)
        for i in 1:g.nf
            r = idx[i, w]
            r == 0 && continue
            if isexit[i, w]
                entry!(r, r, 1.0)
                rhs[r] = g.phi
            elseif !isempty(E)
                wt, rk = after_exit(g, w, E, i)
                idx[rk, wt] > 0 || error("tracked firm inactive after exit")
                entry!(r, r, 1.0)
                entry!(r, idx[rk, wt], -1.0)
            else
                total = 0.0
                for ev in jumps(g, w, i)
                    λ = event_rate(g, ev, w, X, eta)
                    λ == 0 && continue
                    total += λ
                    entry!(r, idx[ev[4], ev[3]], -b * λ)
                end
                Δ > 0 && total * Δ > 1 + 1e-12 &&
                    error("period Δ=$Δ too long: total event probability $(total * Δ)")
                entry!(r, r, c0 + b * total)
                rhs[r] = g.profit[i, w] - X[i, w]
            end
        end
    end
    sol = sparse(I, J, A, n, n) \ rhs
    V = fill(g.phi, g.nf, g.wmax)
    for w in 1:g.wmax, i in 1:g.nf
        idx[i, w] > 0 && (V[i, w] = sol[idx[i, w]])
    end
    return V
end

"Golden-section maximizer of a unimodal function on [lo, hi]."
function golden_max(f, lo::Float64, hi::Float64; tol::Float64 = 1e-13)
    r = (sqrt(5.0) - 1) / 2
    a, b = lo, hi
    c, d = b - r * (b - a), a + r * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol * (1 + abs(a) + abs(b))
        if fc > fd
            b, d, fd = d, c, fc
            c = b - r * (b - a)
            fc = f(c)
        else
            a, c, fc = c, d, fd
            d = a + r * (b - a)
            fd = f(d)
        end
    end
    return (a + b) / 2
end

"""
Investment maximizing −x + b·h(x)·ΔV, found numerically (no closed-form FOC).
The maximizer lies in [0, b·ΔV] because the objective is negative beyond it.
"""
function best_x(g::Game, ΔV::Real; b::Real = 1.0)
    ΔV > 0 || return 0.0
    gain(x) = -x + b * hazard(g, x) * ΔV
    x = golden_max(gain, 0.0, Float64(b * ΔV))
    return gain(x) > 0 ? x : 0.0
end

"""
One application of the Bellman operator to `V`, holding rivals' investment,
exit and entry policies at `(X, isexit, eta)`. Returns the updated values,
the best-response investment and exit decisions, and the entry rates implied
by `V`. At an equilibrium `T == V` and the policies reproduce themselves.
"""
function improve(g::Game, V, X, isexit, eta; Δ::Real = 0.0)
    c0, b = coefs(g, Δ)
    T = copy(V)
    Xn = zeros(g.nf, g.wmax)
    En = falses(g.nf, g.wmax)
    for w in 1:g.wmax
        s = g.states[w]
        for i in 1:g.nf
            if s[i] == 0
                En[i, w] = true
                continue
            end
            E = [k for k in exiters(g, w, isexit) if k != i]
            xi = 0.0
            if !isempty(E)
                wt, rk = after_exit(g, w, E, i)
                cont = V[rk, wt]
            else
                evs = jumps(g, w, i)
                own = findfirst(ev -> ev[1] === :up && ev[2] == i, evs)
                ΔV = own === nothing ? 0.0 : V[evs[own][4], evs[own][3]] - V[i, w]
                xi = best_x(g, ΔV; b)
                num = g.profit[i, w] - xi
                den = c0
                for (q, ev) in enumerate(evs)
                    λ = q == own ? hazard(g, xi) : event_rate(g, ev, w, X, eta)
                    num += b * λ * V[ev[4], ev[3]]
                    den += b * λ
                end
                cont = num / den
            end
            if g.phi >= cont
                En[i, w] = true
                T[i, w] = g.phi
            else
                T[i, w] = cont
                Xn[i, w] = xi
            end
        end
    end
    etan = [g.lambda_E * entry_prob(g, w, V) for w in 1:g.wmax]
    return T, Xn, En, etan
end

"""
Equilibrium of the period-Δ game by best-response policy iteration with exact
evaluation, started from given policies (to select the same equilibrium).
"""
function solve_period_game(g::Game, X0, isexit0, eta0; Δ::Real, maxiter::Int = 300,
                           tol::Float64 = 1e-7)
    # `tol` is set by the golden-section precision of investment (~1e-8).
    X, isexit, eta = copy(X0), copy(isexit0), copy(eta0)
    dx = de = Inf
    flips = -1
    for iter in 1:maxiter
        V = evaluate(g, X, isexit, eta; Δ)
        _, Xn, En, etan = improve(g, V, X, isexit, eta; Δ)
        dx = maximum(abs.(Xn .- X))
        de = maximum(abs.(etan .- eta))
        flips = count(En .!= isexit)
        X, isexit, eta = Xn, En, etan
        if dx < tol && de < tol && flips == 0
            return (; V = evaluate(g, X, isexit, eta; Δ), X, isexit, eta,
                    iter, converged = true, dx, de, flips)
        end
    end
    return (; V = evaluate(g, X, isexit, eta; Δ), X, isexit, eta, iter = maxiter,
            converged = false, dx, de, flips)
end

"""
Generator over states with no pending exit (exits resolved instantly), under
the given policies. Returns (Q, list of states kept, index map).
"""
function generator(g::Game, h, isexit, eta)
    keep = [w for w in 1:g.wmax if isempty(exiters(g, w, isexit))]
    pos = zeros(Int, g.wmax)
    pos[keep] .= 1:length(keep)
    I = Int[]; J = Int[]; A = Float64[]
    for w in keep
        out = 0.0
        for ev in jumps(g, w, 0)
            λ = ev[1] === :up ? h[ev[2], w] : ev[1] === :down ? g.lambda_d : eta[w]
            λ > 0 || continue
            t = resolve_exits(g, ev[3], isexit)
            t == w && continue
            push!(I, pos[w]); push!(J, pos[t]); push!(A, λ)
            out += λ
        end
        push!(I, pos[w]); push!(J, pos[w]); push!(A, -out)
    end
    n = length(keep)
    return sparse(I, J, A, n, n), keep, pos
end

"""
Exact expected fraction of [0, T] spent in each kept state from `w0`, by
uniformization: (1/T)∫₀ᵀ p(t) dt = Σₙ p₀Pⁿ · P(N(ΛT) > n)/(ΛT).
"""
function expected_occupancy(Q, w0pos::Int, T::Real)
    n = size(Q, 1)
    Λ = maximum(-Q[i, i] for i in 1:n) * 1.0001 + 1e-12
    P = sparse(I, n, n) + Q ./ Λ
    Pt = sparse(transpose(P))
    m = Λ * T
    p = zeros(n); p[w0pos] = 1.0
    occ = zeros(n)
    logpmf = -m
    cdf = 0.0
    nmax = ceil(Int, m + 12 * sqrt(m) + 200)
    for k in 0:nmax
        cdf += exp(logpmf)
        occ .+= p .* max(1.0 - cdf, 0.0)
        p = Pt * p
        logpmf += log(m) - log(k + 1)
    end
    return occ ./ m
end

end # module CTReference
