module Model

# ==============================================================================
# Thin user-facing layer over the DT (Pakes–McGuire) and CT (Doraszelski–Judd)
# MPE solvers. Lets you override any primitive by keyword, call `solve!` with
# :dt / :ct / :both, and inspect or compare the results without touching the
# internal configs directly.
#
# Usage:
#
#     using BBL
#     using BBL.Model
#
#     # Paper defaults
#     m = BBLModel()
#
#     # Override any primitive from BBLConfig.get_params() by keyword
#     m = BBLModel(betad = 0.95, delta = 0.6, a = 1.5, phi = 5.0,
#                  kmax = 15, rlnfirms = 3, entry_k = 6)
#
#     solve!(m; method = :both)    # DT and CT
#     describe(m)                  # print config + solver status
#     compare(m)                   # CT-vs-DT field-wise table
#     log = simulate(m; T = 500.0) # CT event-time simulator (needs CT solved)
# ==============================================================================

using Random
using Statistics
using Printf

using ..BBLConfig: get_params
using ..BBLStateSpace: num_states
using ..PakesMcGuire: solve_mpe, MPEResult
using ..ContinuousTime: CTConfig, CTMPEResult, CTEventLog,
                        ct_config_from_dt, solve_ct_mpe, simulate_ct

export BBLModel, solve!, simulate, describe, compare

mutable struct BBLModel
    cfg::NamedTuple
    ctcfg::Union{Nothing, CTConfig}
    dt::Union{Nothing, MPEResult}
    ct::Union{Nothing, CTMPEResult}
end

"""
    BBLModel(; kwargs...)

Build a model with paper defaults, overriding any field of
`BBLConfig.get_params()` via keyword. If `kmax` or `rlnfirms` are changed, the
state-space sizes `wmax` / `wmax2` are re-derived.
"""
function BBLModel(; kwargs...)
    # Route all overrides through the canonical constructor so derived state
    # sizes are recomputed and every primitive is validated in one place.
    cfg = get_params(; kwargs...)
    return BBLModel(cfg, nothing, nothing, nothing)
end

"""
    solve!(m; method = :dt, tol = 1e-4, maxiter = 500, damp = 0.3, verbose = true)

Solve the MPE and store the result on `m`. `method` is `:dt`, `:ct`, or `:both`.
"""
function solve!(m::BBLModel;
                method::Symbol = :dt,
                tol::Float64   = 1e-4,
                maxiter::Int   = 500,
                damp::Float64  = 0.3,
                verbose::Bool  = true,
                allow_nonconverged::Bool = false)
    method in (:dt, :ct, :both) ||
        error("solve!: method must be :dt, :ct, or :both (got $method)")

    if method === :dt || method === :both
        verbose && println("--- Solving DT MPE (Pakes–McGuire) ---")
        m.dt = solve_mpe(m.cfg; tol = tol, maxiter = maxiter,
                         damp = damp, verbose = verbose)
        if !m.dt.converged && !allow_nonconverged
            error("DT MPE did not converge (residual=$(m.dt.max_diff)); " *
                  "increase maxiter/change damping, or pass allow_nonconverged=true")
        end
    end
    if method === :ct || method === :both
        m.ctcfg === nothing && (m.ctcfg = ct_config_from_dt(m.cfg))
        verbose && println("--- Solving CT MPE (Doraszelski–Judd HJB) ---")
        m.ct = solve_ct_mpe(m.ctcfg; tol = tol, maxiter = maxiter,
                            damp = damp, verbose = verbose)
        if !m.ct.converged && !allow_nonconverged
            error("CT MPE did not converge (residual=$(m.ct.max_diff)); " *
                  "increase maxiter/change damping, or pass allow_nonconverged=true")
        end
    end
    return m
end

"""
    simulate(m; T = 500.0, start_state = fill(10, rlnfirms), seed = 20260421)

Gillespie event-time simulator. Requires the CT MPE to be solved first.
Returns a `CTEventLog`.
"""
function simulate(m::BBLModel;
                  T::Real = 500.0,
                  start_state::AbstractVector{<:Integer} = fill(10, m.cfg.rlnfirms),
                  seed::Int = 20260421,
                  allow_nonconverged::Bool = false)
    m.ct === nothing &&
        error("simulate requires the CT MPE to be solved; call solve!(m; method = :ct) first.")
    !m.ct.converged && !allow_nonconverged &&
        error("refusing to simulate a non-converged CT policy; " *
              "pass allow_nonconverged=true to override")
    rng = MersenneTwister(seed)
    return simulate_ct(m.ct, m.ctcfg;
                       T_end = T, start_state = start_state, rng = rng,
                       allow_nonconverged = allow_nonconverged)
end

"""
    describe(m)

Pretty-print primitives and solver status.
"""
function describe(io::IO, m::BBLModel)
    println(io, "=== BBLModel ===")
    println(io, "  primitives:")
    @printf(io, "    betad=%.3f  delta=%.3f  a=%.3f  phi=%.2f\n",
            m.cfg.betad, m.cfg.delta, m.cfg.a, m.cfg.phi)
    @printf(io, "    kmax=%d  rlnfirms=%d  wmax=%d  entry_k=%d\n",
            m.cfg.kmax, m.cfg.rlnfirms, m.cfg.wmax, m.cfg.entry_k)
    @printf(io, "    entry_cost ~ U[%.2f, %.2f]\n",
            m.cfg.x_entryl, m.cfg.x_entryh)
    @printf(io, "    market: M=%.2f  mc=%.2f  income=%.2f  α=%.2f  β=%.2f  wstar=%.2f\n",
            m.cfg.M, m.cfg.mc, m.cfg.income, m.cfg.alpha, m.cfg.beta, m.cfg.wstar)

    if m.dt === nothing
        println(io, "  DT MPE: not solved")
    else
        println(io, "  DT MPE:")
        @printf(io, "    converged=%s  iter=%d  max Δ=%.3g\n",
                m.dt.converged, m.dt.iter, m.dt.max_diff)
        @printf(io, "    V ∈ [%.3f, %.3f]   X ∈ [%.3f, %.3f]   exit cells=%d/%d\n",
                minimum(m.dt.v), maximum(m.dt.v),
                minimum(m.dt.x), maximum(m.dt.x),
                count(m.dt.isexit), length(m.dt.isexit))
    end

    if m.ct === nothing
        println(io, "  CT MPE: not solved")
    else
        @printf(io, "  CT MPE (ρ=%.4f  λ_d=%.4f  λ_E=%.2f):\n",
                m.ctcfg.rho, m.ctcfg.lambda_d, m.ctcfg.lambda_E)
        @printf(io, "    converged=%s  iter=%d  max Δ=%.3g\n",
                m.ct.converged, m.ct.iter, m.ct.max_diff)
        @printf(io, "    V ∈ [%.3f, %.3f]   X ∈ [%.3f, %.3f]   h ∈ [%.3f, %.3f]   exit cells=%d/%d\n",
                minimum(m.ct.v), maximum(m.ct.v),
                minimum(m.ct.x), maximum(m.ct.x),
                minimum(m.ct.h), maximum(m.ct.h),
                count(m.ct.isexit), length(m.ct.isexit))
    end
end
describe(m::BBLModel) = describe(stdout, m)

Base.show(io::IO, m::BBLModel) = print(io, "BBLModel(",
    "rlnfirms=", m.cfg.rlnfirms, ", kmax=", m.cfg.kmax, ", wmax=", m.cfg.wmax,
    m.dt === nothing ? "" : (m.dt.converged ? ", DT=converged" : ", DT=not-converged"),
    m.ct === nothing ? "" : (m.ct.converged ? ", CT=converged" : ", CT=not-converged"), ")")
Base.show(io::IO, ::MIME"text/plain", m::BBLModel) = describe(io, m)

"""
    compare(m)

Print a field-wise CT-vs-DT comparison (correlation, max|Δ|, mean|Δ|). Requires
both DT and CT solved.
"""
function compare(m::BBLModel; allow_nonconverged::Bool = false)
    (m.dt === nothing || m.ct === nothing) &&
        error("compare requires both DT and CT solved; call solve!(m; method = :both) first.")
    (!m.dt.converged || !m.ct.converged) && !allow_nonconverged &&
        error("compare requires converged DT and CT solutions; " *
              "pass allow_nonconverged=true to override")

    println("--- CT vs DT (field-wise) ---")
    _compare("V",       m.ct.v,       m.dt.v)
    _compare("X",       m.ct.x,       m.dt.x)
    # Convert the CT Poisson rate to its isolated unit-horizon event
    # probability before comparing it with a one-period DT probability.
    ct_up_probability = @. -expm1(-m.ct.h)
    _compare("up prob (1 unit)", ct_up_probability, m.dt.p_success)
    _compare("isentry", m.ct.isentry, m.dt.isentry)
    _compare("profit",  m.ct.profit,  m.dt.profit)
    _compare("share",   m.ct.share,   m.dt.share)

    agree = count(m.ct.isexit .== m.dt.isexit)
    total = length(m.ct.isexit)
    @printf("  exit agreement: %d / %d cells match (%d disagree)\n",
            agree, total, total - agree)
end

function _compare(name::AbstractString, a, b)
    a_f = vec(Float64.(a)); b_f = vec(Float64.(b))
    mask = isfinite.(a_f) .& isfinite.(b_f)
    any(mask) || (println(@sprintf("  %-12s  (no finite overlap)", name)); return)
    d = a_f[mask] .- b_f[mask]
    corr = length(d) > 1 && std(a_f[mask]) > 0 && std(b_f[mask]) > 0 ?
        cor(a_f[mask], b_f[mask]) : NaN
    @printf("  %-12s  max|Δ|=%8.4f   mean|Δ|=%8.4f   corr=% .4f   (n=%d)\n",
            name, maximum(abs.(d)), mean(abs.(d)), corr, length(d))
end

end # module
