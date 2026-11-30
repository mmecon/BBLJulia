# ==============================================================================
# EQUILIBRIUM-BASED BBL DRIVER
# ==============================================================================
# Simulates data from the true Pakes–McGuire MPE policies loaded from the
# original BBLcode binaries (bmarkov.3ot, bconsur.3f, bqp.3f), then runs an
# explicitly selected validation pipeline and compares estimates to truth.
# `validation_mode=:oracle` isolates the dynamic second stage by supplying true
# static profits and entry CCPs; `:end_to_end` re-estimates those first stages.
# ==============================================================================

using BBLJulia

# Preserve the compact module-qualified names used by this validation driver
# without loading a second legacy copy through `include("BBL.jl")`.
const BBL = BBLJulia.BBL
using BBLJulia.BBL.BBLTypes
using BBLJulia.BBL.BBLStateSpace
using BBLJulia.BBL.BertrandProfitProc
using BBLJulia.BBL.DemandCostProc
using BBLJulia.BBL.EstProc
using BBLJulia.BBL.GmOpt
using BBLJulia.BBL.IneqProc
using BBLJulia.BBL.WProc
using BBLJulia.BBL.EstEntryProc
using BBLJulia.BBL.LoadEquil

using Random, Statistics, LinearAlgebra

"""
    simulate_equilibrium(eq, cfg, binom; T, rng)

Forward-simulate `T` time periods from the MPE encoded in `eq`. Exit is
deterministic (v == phi per main.prg:151). Investment, transitions, and entry
follow the saved MPE policies. Returns a fully populated `BBLData`.
"""
function simulate_equilibrium(eq::EquilibriumData, cfg, binom;
                              T::Int = cfg.numtimes,
                              rng::AbstractRNG = Random.default_rng())

    validate_equilibrium_calibration(eq, cfg)
    nf = cfg.rlnfirms
    T >= 2 || throw(ArgumentError("T must be at least two"))
    for (name, field) in ((:v, eq.v), (:x, eq.x), (:sprice, eq.sprice),
                          (:squant, eq.squant))
        size(field) == (nf, cfg.wmax) || throw(ArgumentError(
            "equilibrium $name has size $(size(field)); expected $((nf, cfg.wmax))",
        ))
        all(isfinite, field) || throw(ArgumentError("equilibrium $name must be finite"))
    end
    all(>=(0), eq.x) || throw(ArgumentError("equilibrium investment must be nonnegative"))
    length(eq.isentry) == cfg.wmax ||
        throw(ArgumentError("equilibrium isentry length must equal wmax"))
    all(x -> isfinite(x) && 0 <= x <= 1, eq.isentry) ||
        throw(ArgumentError("equilibrium entry probabilities must lie in [0,1]"))
    data = BBLData(nf, T, cfg.wmax, cfg.kmax)
    data.observed .= false
    data.firm_ids = Any[Symbol("rank_$j") for j in 1:nf]
    fill!(data.firm_id_at, nothing)
    fill!(data.cluster_ids, nothing)

    # Starting state: match Gauss main.prg:62 (three iid uniform draws on 6..13).
    init_low = max(1, min(6, cfg.kmax))
    init_high = max(init_low, min(13, cfg.kmax))
    raw_state = [rand(rng, init_low:init_high) for _ in 1:nf]
    perm0 = sortperm(raw_state; rev = true, alg = Base.Sort.MergeSort)
    state = raw_state[perm0]
    firm_ids = perm0
    next_firm_id = nf + 1

    # Exit indicator from MPE value function: v[j,w] == phi means firm j exits.
    exit_ind = isapprox.(eq.v, cfg.phi; atol = 1e-10, rtol = 1e-10)

    for t in 1:T
        w = BBLStateSpace.encode(state, binom, nf)

        # 1. Record observed variables
        for j in 1:nf
            k = state[j]
            data.dstate[t, j] = k
            data.dfirmns[t, j] = firm_ids[j]
            if k > 0
                data.observed[t, j] = true
                data.cluster_ids[t, j] = firm_ids[j]
                data.firm_id_at[t, j] = firm_ids[j]
                data.dinvest[t, j] = eq.x[j, w]
                data.dexit[t, j] = exit_ind[j, w] ? 1.0 : 0.0
            end
        end

        # 2. Incumbent exits.  Official Gauss timing evaluates entry on this
        # post-exit, pre-investment/common-shock state.
        post_exit_state = copy(state)
        post_exit_ids = copy(firm_ids)
        for j in 1:nf
            k = state[j]
            if k == 0
                post_exit_state[j] = 0
                post_exit_ids[j] = 0
            elseif exit_ind[j, w]
                post_exit_state[j] = 0
                post_exit_ids[j] = 0
            end
        end
        perm = sortperm(post_exit_state; rev = true, alg = Base.Sort.MergeSort)
        post_exit_state = post_exit_state[perm]
        post_exit_ids = post_exit_ids[perm]

        # GAUSS simdata records market outcomes after exits. Retain the
        # pre-exit observation layout, mapping each survivor's post-exit rank
        # back to its original slot. Exiting firms have zero sales/prices.
        w_market = BBLStateSpace.encode(post_exit_state, binom, nf)
        for (rank, original_slot) in enumerate(perm)
            post_exit_state[rank] > 0 || continue
            data.dprice[t, original_slot] = eq.sprice[rank, w_market]
            data.dquant[t, original_slot] = eq.squant[rank, w_market]
        end

        # Terminal-period market outcomes are observed, but its next-period
        # transition and entry decision cannot be recovered from the panel.
        t == T && break

        # 3. Entry is inserted before the transition shocks.  Consequently the
        # accepted entrant is exposed to the same common shock as incumbents.
        entrant_id = 0
        if post_exit_state[nf] == 0
            w_entry = BBLStateSpace.encode(post_exit_state, binom, nf)
            if rand(rng) < eq.isentry[w_entry]
                post_exit_state[nf] = cfg.entry_k
                entrant_id = next_firm_id
                post_exit_ids[nf] = entrant_id
                next_firm_id += 1
                perm = sortperm(post_exit_state; rev = true,
                                alg = Base.Sort.MergeSort)
                post_exit_state = post_exit_state[perm]
                post_exit_ids = post_exit_ids[perm]
            end
        end

        # 4. Investment successes and the common shock determine t+1.  Loaded
        # incumbent policies are indexed by the original state/rank; persistent
        # IDs keep those choices attached after exit/entry reordering.
        x_by_id = Dict(firm_ids[j] => eq.x[j, w]
                       for j in 1:nf if firm_ids[j] > 0)
        og = rand(rng) < cfg.delta
        next_state = zeros(Int, nf)
        next_ids = copy(post_exit_ids)
        for j in 1:nf
            k = post_exit_state[j]
            id = post_exit_ids[j]
            k == 0 && continue
            xj = id == entrant_id ? 0.0 : x_by_id[id]
            ax = cfg.a * xj
            up = id != entrant_id && rand(rng) < ax / (1.0 + ax)
            next_state[j] = clamp(k + (up ? 1 : 0) - (og ? 1 : 0),
                                  1, cfg.kmax)
        end
        perm = sortperm(next_state; rev = true, alg = Base.Sort.MergeSort)
        next_state = next_state[perm]
        next_ids = next_ids[perm]
        state = next_state
        firm_ids = next_ids
    end

    return data
end

"""Use the loaded reference payoffs for oracle validation, in either mode."""
function validation_profit_matrix(eq::EquilibriumData, model_params, cfg;
                                   validation_mode::Symbol,
                                   replication_mode::Symbol)
    validate_equilibrium_calibration(eq, cfg)
    validation_mode in (:oracle, :end_to_end) ||
        throw(ArgumentError("validation_mode must be :oracle or :end_to_end"))
    replication_mode in (:gauss, :extended) ||
        throw(ArgumentError("replication_mode must be :gauss or :extended"))
    if validation_mode === :oracle
        size(eq.profit) == (cfg.rlnfirms, cfg.wmax) && all(isfinite, eq.profit) ||
            throw(ArgumentError("reference profits must be finite and rlnfirms×wmax"))
        return copy(eq.profit)
    end
    return statprofs(model_params, cfg.kmax; replication_mode)
end

"""Estimate entry CCPs from simulated persistent-ID transitions (no oracle policy)."""
function estimate_entry_ccp_from_panel(data::BBLData, cfg, binom;
                                       return_records::Bool = false)
    opportunities = zeros(Int, cfg.wmax)
    entries = zeros(Int, cfg.wmax)
    freq_compact = zeros(cfg.wmax2)
    records = Vector{Union{Nothing,Tuple{Int,Bool}}}(undef, data.numtimes)
    fill!(records, nothing)
    for t in 1:(data.numtimes - 1)
        data.transition_valid[t] || continue
        current_ids = Set(Int(x) for x in @view(data.dfirmns[t, :]) if x > 0)
        next_ids = Int.(@view data.dfirmns[t + 1, :])
        opportunity_state = Int.(@view data.dstate[t, :])
        @inbounds for j in eachindex(opportunity_state)
            if data.dexit[t, j] >= 0.5
                opportunity_state[j] = 0
            end
        end
        sort!(opportunity_state; rev = true)
        new_ids = unique([id for id in next_ids if id > 0 && !(id in current_ids)])
        length(new_ids) <= 1 || throw(ArgumentError(
            "more than one new firm appears between periods $t and $(t + 1)",
        ))
        if opportunity_state[end] != 0
            isempty(new_ids) || throw(ArgumentError(
                "a new firm appears without a post-exit vacancy in period $t",
            ))
            continue
        end
        did_enter = !isempty(new_ids)
        w = encode(opportunity_state, binom, cfg.rlnfirms)
        opportunities[w] += 1
        entries[w] += did_enter
        compact = encode(@view(opportunity_state[1:cfg.rlnfirms - 1]),
                         binom, cfg.rlnfirms - 1)
        freq_compact[compact] += 1
        records[t] = (compact, did_enter)
    end
    ccp = zeros(cfg.wmax)
    for w in eachindex(ccp)
        if opportunities[w] > 0
            ccp[w] = (entries[w] + 0.5) / (opportunities[w] + 1.0)
        end
    end
    return return_records ? (ccp, freq_compact, records) : (ccp, freq_compact)
end

# ==============================================================================
# Main
# ==============================================================================
"""
    main(; cfg, rng, validation_mode=:oracle, replication_mode=:gauss,
         equil_dir=nothing, gauss_exact=false)

`gauss_exact=true` (requires `replication_mode=:gauss`) switches on the opt-in
GAUSS numerics: the `llreg2` absolute-tolerance rank rule for the investment,
exit and entry-CCP fits and the entry-CDF regression; entry-CDF support limited
to incumbent states with at least one observed entry; and the raw, unclamped,
non-monotonized entry CDF. It does not reproduce GAUSS's pre-exit entry
regressors, terminal zero rows, `invlik` boundary filter, RNG streams, or
optimizer paths. The default `false` leaves every result unchanged.
"""
function main(; cfg = BBL.BBLConfig.get_params(), rng = MersenneTwister(2026),
              validation_mode::Symbol = :oracle,
              replication_mode::Symbol = :gauss,
              equil_dir::Union{Nothing,AbstractString} = nothing,
              gauss_exact::Bool = false)
    validation_mode in (:oracle, :end_to_end) ||
        throw(ArgumentError("validation_mode must be :oracle or :end_to_end"))
    replication_mode in (:gauss, :extended) ||
        throw(ArgumentError("replication_mode must be :gauss or :extended"))
    gauss_exact && replication_mode !== :gauss &&
        throw(ArgumentError("gauss_exact=true requires replication_mode=:gauss"))
    rank_rule = gauss_exact ? :gauss : :relative
    println("=== BBL Equilibrium-Based Driver ($(validation_mode), $(replication_mode)" *
            (gauss_exact ? ", gauss_exact" : "") * ") ===")
    validation_mode === :oracle && println(
        "    Oracle mode supplies true static profits and entry CCPs; it is not an end-to-end validation.",
    )

    # ------------------------------------------------------------------
    # 1. Config + true MPE
    # ------------------------------------------------------------------
    BBL.BBLConfig.validate_config(cfg)
    simulation_seed, md_seed, optimizer_seed, entry_seed = rand(rng, UInt64, 4)
    binom = gen_binom_matrix(cfg.rlnfirms, cfg.kmax)
    resolved_equil_dir = find_equilibrium_dir(
        equil_dir; nfirms = cfg.rlnfirms, required = true,
    )
    println("--- 1. Loading MPE equilibrium from $resolved_equil_dir ---")
    eq = load_equilibrium(resolved_equil_dir, cfg.rlnfirms, cfg.wmax)
    validate_equilibrium_calibration(eq, cfg)
    println("    v range [$(minimum(eq.v)), $(round(maximum(eq.v), digits=3))]")
    println("    x range [0, $(round(maximum(eq.x), digits=3))]")
    println("    exit cells: $(count(==(cfg.phi), eq.v)) / $(length(eq.v))")

    # ------------------------------------------------------------------
    # 2. Simulate data from MPE
    # ------------------------------------------------------------------
    println("--- 2. Simulating $(cfg.numtimes) periods from true MPE ---")
    data = simulate_equilibrium(eq, cfg, binom; T = cfg.numtimes,
                                rng = MersenneTwister(simulation_seed))
    exit_rate = mean(data.dexit[data.observed])
    println("    Mean investment (active): $(round(mean(data.dinvest[data.observed]), digits=3))")
    println("    Exit rate: $(round(exit_rate, digits=3))")

    raw_entry_policy, estimated_entry_freq, entry_records =
        estimate_entry_ccp_from_panel(data, cfg, binom; return_records = true)
    estimated_entry_policy = if validation_mode === :end_to_end
        entry_bw = Float64.(cfg.entrybw) .* cfg.state_scale
        estimate_entry_policy(
            entry_records, cfg, entry_bw;
            state_scale = cfg.state_scale,
            state_intercept = cfg.state_intercept,
            rank_rule,
            verbose = false,
        )
    else
        raw_entry_policy
    end
    entry_policy_full = validation_mode === :oracle ? eq.isentry : estimated_entry_policy

    demand_cost_est = nothing
    if validation_mode === :oracle
        model_params = ModelParams(cfg.rlnfirms, cfg.wmax, cfg.M,
                                   fill(cfg.mc, cfg.rlnfirms),
                                   cfg.income, cfg.alpha, cfg.beta, cfg.wstar,
                                   cfg.state_scale, cfg.state_intercept)
    else
        println("--- 2b. Estimating demand and marginal cost (end-to-end mode) ---")
        demand_cost_est = estimate_demand_and_cost(
            data, cfg; method = replication_mode === :gauss ? :ols : :iv,
        )
        demand_cost_est.ok || error(
            "demand/cost first stage failed: $(demand_cost_est.message)",
        )
        model_params = ModelParams(cfg.rlnfirms, cfg.wmax, cfg.M,
                                   demand_cost_est.estmc, cfg.income,
                                   demand_cost_est.alpha_hat,
                                   demand_cost_est.beta_hat, cfg.wstar,
                                   cfg.state_scale, cfg.state_intercept)
    end
    profit_matrix = validation_profit_matrix(eq, model_params, cfg;
                                             validation_mode, replication_mode)

    # ------------------------------------------------------------------
    # 3. First-stage policy estimation
    # ------------------------------------------------------------------
    # Build invmat in the "rank-aware" format EstProc expects:
    # [rescaled_state..., rank, invest, exit], one row per firm per period.
    println("--- 3. Policy estimation (local-linear) ---")
    rows_est = Vector{Vector{Float64}}()
    rows_gm  = Vector{Vector{Float64}}()
    periods_gm = Int[]
    for t in 1:cfg.numtimes
        st_int = Int.(@view data.dstate[t, :])
        st_w = BBL.BBLConfig.rescale(st_int, cfg)
        for j in 1:cfg.rlnfirms
            k = st_int[j]
            k == 0 && continue
            inv = data.dinvest[t, j]
            ex  = data.dexit[t, j]
            obs = vcat(st_w, Float64(j), inv, ex)
            push!(rows_est, obs)

            # Transitions for GmOpt: [change, invest, current_k]
            if t < cfg.numtimes && data.transition_valid[t] && ex < 0.5
                firm_id = Int(data.dfirmns[t, j])
                next_rank = findfirst(==(Float64(firm_id)),
                                      @view(data.dfirmns[t + 1, :]))
                if next_rank !== nothing
                    next_k = Int(data.dstate[t + 1, next_rank])
                    change = next_k - k
                    if change in (-1, 0, 1)
                        push!(rows_gm, [Float64(change), inv, Float64(k),
                                        Float64(firm_id)])
                        push!(periods_gm, t)
                    end
                end
            end
        end
    end
    data.invmat = hcat(rows_est...)'
    data.invmat = Matrix(data.invmat)  # ensure dense
    inv_bw = Float64.(cfg.invbw) .* cfg.state_scale
    exit_bw = Float64.(cfg.exitbw) .* cfg.state_scale
    pol_invest, pol_exit = estimate_policy_functions(
        data, inv_bw, exit_bw;
        state_scale = cfg.state_scale,
        state_intercept = cfg.state_intercept,
        replication_mode = replication_mode,
        rank_rule,
    )
    println("    Max predicted investment: $(round(maximum(pol_invest), digits=3))")

    # Quick recovery check: compare policy fit on observed states
    mae_inv = mean(abs.(pol_invest .- eq.x))
    mae_exit = mean(abs.((pol_exit .> 0.5) .- (eq.v .== cfg.phi)))
    println("    MAE(invest fit on full state space):  $(round(mae_inv, digits=4))")
    println("    MAE(exit-indicator fit):              $(round(mae_exit, digits=4))")

    # ------------------------------------------------------------------
    # 4. Investment transition parameters
    # ------------------------------------------------------------------
    println("--- 4. Transition params (a, δ) via Nelder-Mead MLE ---")
    data.invmat = hcat(rows_gm...)'
    data.invmat = Matrix(data.invmat)
    est_a, est_delta, transition_diag = estimate_investment_params_optim(
        data; period_ids = periods_gm, return_diagnostics = true,
    )
    transition_diag.converged || error(
        "joint transition likelihood did not converge (objective=$(transition_diag.objective))",
    )
    println("    True a=$(cfg.a), δ=$(cfg.delta)")
    println("    Est  a=$(round(est_a, digits=3)), δ=$(round(est_delta, digits=3))")

    # ------------------------------------------------------------------
    # 5. Minimum-distance for (ξ, ϕ)
    # ------------------------------------------------------------------
    println("--- 5. Minimum-Distance W-vectors (ξ, ϕ) ---")
    wp = WSimParams(cfg.rlnfirms, cfg.kmax, cfg.entry_k, cfg.nsim,
                    cfg.nper, cfg.betad, [est_a, est_delta],
                    pol_invest, pol_exit, profit_matrix, entry_policy_full)
    rng_md = MersenneTwister(md_seed)
    ni_md = cfg.ni
    alt_inv  = cfg.sd1 .* randn(rng_md, ni_md)
    alt_exit = cfg.sd2 .* randn(rng_md, ni_md)
    md_states = Vector{Vector{Int}}(undef, ni_md)
    md_me     = Vector{Int}(undef, ni_md)
    active_cells = findall(data.observed)
    isempty(active_cells) && error("minimum-distance stage has no active firm observations")
    for i in 1:ni_md
        cell = rand(rng_md, active_cells)
        τ, j = Tuple(cell)
        s = Int.(@view data.dstate[τ, :])
        issorted(s; rev = true) || error("simulated industry state is not rank-sorted")
        md_states[i] = s
        md_me[i] = j
    end
    wvector, _ = compute_wvector(alt_inv, alt_exit, md_states, md_me, wp, binom;
                                 rng = rng_md)
    b_md, obj_md, md_diag = estimate_md_params(
        wvector; b0 = [-1.0, cfg.phi], rng = MersenneTwister(optimizer_seed),
        return_diagnostics = true,
    )
    md_diag.converged || error("minimum-distance optimizer did not converge")
    md_diag.weak_identification && error(
        "minimum-distance stage is weakly identified (loading rank=$(md_diag.loading_rank), " *
        "active rank=$(md_diag.active_loading_rank), curvature ratio=$(md_diag.curvature_ratio), " *
        "binding share=$(md_diag.binding_share))",
    )
    b_md[1] < 0 || error("invalid MD investment-cost coefficient $(b_md[1])")
    xi_est = -b_md[1]; phi_est = b_md[2]
    println("    True (ξ, ϕ)      = (1.0, $(cfg.phi))")
    println("    Est  (ξ, ϕ)      = ($(round(xi_est, digits=3)), $(round(phi_est, digits=3)))")
    println("    wmd obj          = $(round(obj_md, digits=5))")

    # ------------------------------------------------------------------
    # 6. Entry cost quantiles
    # ------------------------------------------------------------------
    println("--- 6. Entry cost quantiles ---")
    # Build frequencies1 by counting (nf-1 incumbent states) seen in data
    freq1 = validation_mode === :end_to_end ? copy(estimated_entry_freq) :
            zeros(cfg.wmax2)
    if validation_mode === :oracle
        for t in 1:(cfg.numtimes - 1)
            data.transition_valid[t] || continue
            st = Int.(@view data.dstate[t, :])
            @inbounds for j in eachindex(st)
                data.dexit[t, j] >= 0.5 && (st[j] = 0)
            end
            sort!(st, rev = true)
            if st[cfg.rlnfirms] == 0
                idx = BBLStateSpace.encode(@view(st[1:cfg.rlnfirms - 1]),
                                           binom, cfg.rlnfirms - 1)
                freq1[idx] += 1
            end
        end
    end
    if gauss_exact
        # GAUSS estentryqs uses states with frequencies1 = entries/opportunities
        # > 0, i.e. at least one observed entry, in either validation mode.
        freq1 = zeros(cfg.wmax2)
        for record in entry_records
            record === nothing && continue
            compact, did_enter = record
            did_enter && (freq1[compact] += 1)
        end
    end

    ep = EntryParams(cfg.rlnfirms, cfg.wmax2, cfg.nentrysim, cfg.nper,
                     cfg.kmax, cfg.entry_k, cfg.betad,
                     freq1, entry_policy_full, pol_invest, pol_exit, profit_matrix,
                     [est_a, est_delta])
    entry_quants, entry_diagnostics = estentryqs(
        collect(cfg.quants), cfg.entrycostbw, [xi_est, phi_est], ep;
        rng = MersenneTwister(entry_seed), return_diagnostics = true,
        monotone = !gauss_exact, bound = !gauss_exact, rank_rule,
    )
    # True quantiles: CDF of Uniform(x_entryl, x_entryh) clipped to [0,1]
    truee = clamp.((collect(cfg.quants) .- cfg.x_entryl) /
                   (cfg.x_entryh - cfg.x_entryl), 0.0, 1.0)

    println("    quant    true     est")
    for i in eachindex(entry_quants)
        println("    $(rpad(string(round(cfg.quants[i], digits=2)), 6)) ",
                "$(rpad(string(round(truee[i], digits=3)), 7)) ",
                "$(round(entry_quants[i], digits=3))")
    end

    # ------------------------------------------------------------------
    # 7. Summary
    # ------------------------------------------------------------------
    println("\n=== SUMMARY ===")
    println("Transition:  a: $(cfg.a) → $(round(est_a, digits=3));  ",
            "δ: $(cfg.delta) → $(round(est_delta, digits=3))")
    println("Payoff:      ξ: 1.0 → $(round(xi_est, digits=3));  ",
            "ϕ: $(cfg.phi) → $(round(phi_est, digits=3))")
    println("Policy fit:  MAE(x) $(round(mae_inv, digits=3));  ",
            "MAE(exit) $(round(mae_exit, digits=3))")

    return (; cfg, eq, data, validation_mode, replication_mode, gauss_exact, demand_cost_est,
              pol_invest, pol_exit, entry_policy_full, est_a, est_delta,
              transition_diag, xi_est, phi_est, md_diag, entry_quants, truee,
              profit_matrix, obj_md, simulation_seed, md_seed, optimizer_seed,
              entry_seed, entry_diagnostics)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
