module BBLTypes

using Dates
using ..BBLStateSpace: num_states

export BBLData, ModelParams, EntryParams,
       long_panels, validate_panel, panel_diagnostics, observed_rows

"""
    BBLData

Wide `time × model-slot` storage used by the estimators. `observed[t,j]`
distinguishes an absent/unobserved panel cell from an economically inactive firm
whose observed state is zero. With `slot_mode=:persistent`, a column has a fixed
firm identity. With `slot_mode=:dynamic`, a column is a reusable model slot and
`firm_id_at[t,j]` records the persistent firm occupying it. Code that uses the
anonymous BBL state representation must sort a period's state and explicitly
track the corresponding rank and persistent identity.

Optional excluded instruments and cost shifters use `(time, firm, variable)`
layout. `cluster_ids` has `(time, firm)` layout and may contain firm, market, or
user-supplied cluster labels. `transition_valid[t]` says whether period `t` may
be linked to period `t+1`; block bootstrap boundaries set it to false.
"""
mutable struct BBLData
    rlnfirms::Int
    numtimes::Int
    wmax::Int
    kmax::Int

    dstate::Matrix{Float64}
    dfirmns::Matrix{Float64}
    dexit::Matrix{Float64}
    dinvest::Matrix{Float64}
    dquant::Matrix{Float64}
    dprice::Matrix{Float64}

    invmat::Matrix{Float64}
    entrymat::Vector{Float64}

    observed::BitMatrix
    firm_ids::Vector{Any}
    firm_id_at::Matrix{Any}
    time_ids::Vector{Any}
    market_id::Any
    cluster_ids::Matrix{Any}
    demand_instruments::Array{Float64,3}
    cost_shifters::Array{Float64,3}
    demand_instrument_names::Vector{Symbol}
    cost_shifter_names::Vector{Symbol}
    transition_valid::BitVector
end

"""Backward-compatible constructor for balanced simulated panels."""
function BBLData(n_firms::Int, n_periods::Int, w_max::Int, k_max::Int)
    n_firms > 0 || throw(ArgumentError("n_firms must be positive"))
    n_periods > 0 || throw(ArgumentError("n_periods must be positive"))
    firm_ids = Any[1:n_firms...]
    time_ids = Any[1:n_periods...]
    clusters = Matrix{Any}(undef, n_periods, n_firms)
    for t in 1:n_periods, j in 1:n_firms
        clusters[t, j] = firm_ids[j]
    end
    return BBLData(
        n_firms, n_periods, w_max, k_max,
        zeros(n_periods, n_firms), zeros(n_periods, n_firms),
        zeros(n_periods, n_firms), zeros(n_periods, n_firms),
        zeros(n_periods, n_firms), zeros(n_periods, n_firms),
        zeros(0, 0), Float64[], trues(n_periods, n_firms),
        firm_ids, repeat(reshape(firm_ids, 1, n_firms), n_periods, 1),
        time_ids, nothing, clusters,
        Array{Float64}(undef, n_periods, n_firms, 0),
        Array{Float64}(undef, n_periods, n_firms, 0),
        Symbol[], Symbol[], trues(max(n_periods - 1, 0)),
    )
end

function _rows(table)
    table isa AbstractVector && return table
    applicable(eachrow, table) && return eachrow(table)
    return table
end

function _column(row, name::Symbol)
    if row isa AbstractDict
        haskey(row, name) && return row[name]
        haskey(row, String(name)) && return row[String(name)]
    end
    hasproperty(row, name) && return getproperty(row, name)
    try
        return row[name]
    catch
        throw(ArgumentError("row type $(typeof(row)) does not expose column :$name"))
    end
end

function _required(row, name::Symbol)
    value = try
        _column(row, name)
    catch
        throw(ArgumentError("long panel is missing required column :$name"))
    end
    (value === missing || value === nothing) &&
        throw(ArgumentError("column :$name contains missing/nothing in an observed row"))
    return value
end

function _finite_float(row, name::Symbol)
    value = _required(row, name)
    x = try
        Float64(value)
    catch
        throw(ArgumentError("column :$name must be numeric; got $(repr(value))"))
    end
    isfinite(x) || throw(ArgumentError("column :$name must be finite; got $x"))
    return x
end

function _unique_preserve(xs)
    out = Any[]
    seen = Set{Any}()
    for x in xs
        if !(x in seen)
            push!(seen, x)
            push!(out, x)
        end
    end
    return out
end

function _ordered_times(xs)
    values = _unique_preserve(xs)
    try
        sort!(values)
    catch
        throw(ArgumentError(
            "time identifiers must be mutually sortable; convert them to a common type",
        ))
    end
    return values
end

function _matches_time_step(a, b, step)
    if a isa Union{Date,DateTime} && b isa Union{Date,DateTime} && step isa Month
        month_gap = 12 * (year(b) - year(a)) + month(b) - month(a)
        same_clock = a isa Date && b isa Date ||
                     (a isa DateTime && b isa DateTime && Time(a) == Time(b))
        both_month_end = day(a) == daysinmonth(Date(a)) &&
                         day(b) == daysinmonth(Date(b))
        month_gap == Dates.value(step) && same_clock && both_month_end && return true
    end
    try
        a + step == b && return true
    catch
    end
    try
        b - a == step && return true
    catch
    end
    return false
end

function _regular_calendar_month_step(times)
    all(t -> t isa Union{Date,DateTime}, times) || return nothing
    length(times) <= 1 && return nothing
    month_number(t) = 12 * year(t) + month(t)
    gaps = [month_number(times[t + 1]) - month_number(times[t])
            for t in 1:(length(times) - 1)]
    m = first(gaps)
    m > 0 && all(==(m), gaps) || return nothing
    step = Month(m)
    all(t -> _matches_time_step(times[t], times[t + 1], step),
        1:(length(times) - 1)) || return nothing
    return step
end

function _infer_transition_valid(times; expected_time_step = nothing)
    T = length(times)
    T <= 1 && return falses(0)
    if expected_time_step !== nothing
        return BitVector([
            _matches_time_step(times[t], times[t + 1], expected_time_step)
            for t in 1:(T - 1)
        ])
    end

    # Calendar-month inference correctly recognizes monthly, quarterly, and
    # annual Date/DateTime panels even when their day counts differ.
    calendar_step = _regular_calendar_month_step(times)
    calendar_step !== nothing && return trues(T - 1)

    differences = try
        [times[t + 1] - times[t] for t in 1:(T - 1)]
    catch
        throw(ArgumentError(
            "cannot infer adjacency for these time identifiers; pass " *
            "expected_time_step or an explicit transition_valid mask",
        ))
    end
    all(==(first(differences)), differences) || throw(ArgumentError(
        "time intervals are irregular; pass expected_time_step to mark gaps " *
        "automatically or pass an explicit transition_valid mask",
    ))
    return trues(T - 1)
end

"""
    BBLData(table; id, time, state, invest, exit, price, quantity, ...)

Convert a Tables.jl-compatible long panel (including `DataFrame`, CSV table,
`Tables.rowtable`, or a vector of named tuples) to `BBLData`.

The `(time,id)` key must be unique. With `balanced=true`, every persistent firm
must occur at every time. With `balanced=false`, entry/exit spells may make the
panel unbalanced; internal gaps are rejected unless `allow_gaps=true`.

When `market` is supplied, a single market is accepted. Multiple markets are
rejected rather than silently concatenated; call `long_panels` to split them.
"""
function BBLData(table;
                 id::Symbol = :firm_id,
                 time::Symbol = :time,
                 state::Symbol = :state,
                 invest::Symbol = :invest,
                 exit::Symbol = :exit,
                 price::Symbol = :price,
                 quantity::Symbol = :quantity,
                 market::Union{Nothing,Symbol} = nothing,
                 cluster::Union{Nothing,Symbol} = nothing,
                 demand_instruments::AbstractVector{Symbol} = Symbol[],
                 cost_shifters::AbstractVector{Symbol} = Symbol[],
                 balanced::Bool = false,
                 allow_gaps::Bool = false,
                 firm_order = nothing,
                 max_firms::Union{Nothing,Integer} = nothing,
                 slot_mode::Symbol = :persistent,
                 kmax::Union{Nothing,Integer} = nothing,
                 transition_valid = nothing,
                 expected_time_step = nothing)
    rows = collect(_rows(table))
    isempty(rows) && throw(ArgumentError("long panel is empty"))

    ids_raw = Any[_required(row, id) for row in rows]
    times_raw = Any[_required(row, time) for row in rows]
    times = _ordered_times(times_raw)
    unique_firms = _unique_preserve(ids_raw)
    slot_mode in (:persistent, :dynamic) || throw(ArgumentError(
        "slot_mode must be :persistent or :dynamic",
    ))
    slot_mode === :dynamic && firm_order !== nothing && throw(ArgumentError(
        "firm_order is incompatible with slot_mode=:dynamic; dynamic columns are reusable model slots",
    ))
    transition_valid !== nothing && expected_time_step !== nothing && throw(ArgumentError(
        "pass either transition_valid or expected_time_step, not both",
    ))
    time_index = Dict(x => i for (i, x) in enumerate(times))
    keys_seen = Set{Tuple{Any,Any}}()
    for (tm, fid) in zip(times_raw, ids_raw)
        key = (tm, fid)
        key in keys_seen && throw(ArgumentError(
            "duplicate panel key (time=$(repr(tm)), id=$(repr(fid)))",
        ))
        push!(keys_seen, key)
    end
    simultaneous = [count(==(tm), times_raw) for tm in times]
    max_simultaneous = maximum(simultaneous)
    if slot_mode === :persistent && max_firms === nothing &&
       length(unique_firms) > max_simultaneous
        throw(ArgumentError(
            "panel contains $(length(unique_firms)) historical firm IDs but at most " *
            "$max_simultaneous simultaneous firms. Refusing to treat all entrants as " *
            "simultaneous players; pass slot_mode=:dynamic, max_firms=$max_simultaneous",
        ))
    end

    if !allow_gaps
        for fid in unique_firms
            obs_t = sort([time_index[times_raw[r]] for r in eachindex(rows) if ids_raw[r] == fid])
            length(obs_t) == last(obs_t) - first(obs_t) + 1 || throw(ArgumentError(
                "firm $(repr(fid)) has an internal observation gap; pass allow_gaps=true only if intentional",
            ))
        end
    end

    assignments = Dict{Tuple{Any,Any},Int}()
    firm_id_at = nothing
    firms = Any[]
    if slot_mode === :persistent
        firms = firm_order === nothing ? copy(unique_firms) : Any[firm_order...]
        all(x -> x in firms, unique_firms) || throw(ArgumentError(
            "firm_order omits one or more observed firm identifiers",
        ))
        if max_firms !== nothing
            Int(max_firms) >= length(firms) || throw(ArgumentError("max_firms is too small"))
            while length(firms) < Int(max_firms)
                push!(firms, Symbol("__vacant_slot_$(length(firms)+1)"))
            end
        end
        firm_index = Dict(x => j for (j, x) in enumerate(firms))
        for (tm, fid) in zip(times_raw, ids_raw)
            assignments[(tm, fid)] = firm_index[fid]
        end
        firm_id_at = Matrix{Any}(undef, length(times), length(firms))
        fill!(firm_id_at, nothing)
        for (tm, fid) in zip(times_raw, ids_raw)
            firm_id_at[time_index[tm], firm_index[fid]] = fid
        end
    else
        max_firms === nothing && throw(ArgumentError(
            "slot_mode=:dynamic requires max_firms (the maximum simultaneous model slots)",
        ))
        Nslots = Int(max_firms)
        Nslots >= max_simultaneous || throw(ArgumentError(
            "max_firms=$Nslots is below observed simultaneous count $max_simultaneous",
        ))
        firms = Any[Symbol("slot_$j") for j in 1:Nslots]
        firm_id_at = Matrix{Any}(undef, length(times), Nslots)
        fill!(firm_id_at, nothing)
        previous = Dict{Any,Int}()
        for tm in times
            ids_t = _unique_preserve([ids_raw[r] for r in eachindex(rows) if times_raw[r] == tm])
            current = Dict{Any,Int}()
            used = Set{Int}()
            for fid in ids_t
                if haskey(previous, fid)
                    slot = previous[fid]
                    current[fid] = slot
                    push!(used, slot)
                end
            end
            free = [j for j in 1:Nslots if !(j in used)]
            for fid in ids_t
                haskey(current, fid) && continue
                isempty(free) && throw(ArgumentError("no vacant dynamic slot at time $(repr(tm))"))
                current[fid] = popfirst!(free)
            end
            t = time_index[tm]
            for (fid, slot) in current
                assignments[(tm, fid)] = slot
                firm_id_at[t, slot] = fid
            end
            previous = current
        end
    end

    market_id = nothing
    if market !== nothing
        markets = _unique_preserve(Any[_required(row, market) for row in rows])
        length(markets) == 1 || throw(ArgumentError(
            "panel contains $(length(markets)) markets; use long_panels(...; market=:$market)",
        ))
        market_id = only(markets)
    end

    T, N = length(times), length(firms)
    id_codes = Dict(fid => code for (code, fid) in enumerate(unique_firms))
    observed = falses(T, N)
    shape = (T, N)
    dstate = fill(NaN, shape)
    dfirmns = fill(NaN, shape)
    dexit = fill(NaN, shape)
    dinvest = fill(NaN, shape)
    dquant = fill(NaN, shape)
    dprice = fill(NaN, shape)
    clusters = Matrix{Any}(undef, T, N)
    fill!(clusters, nothing)
    Zin = fill(NaN, T, N, length(demand_instruments))
    Xcost = fill(NaN, T, N, length(cost_shifters))

    for row in rows
        id_value = _required(row, id)
        time_value = _required(row, time)
        t, j = time_index[time_value], assignments[(time_value, id_value)]
        observed[t, j] && throw(ArgumentError(
            "duplicate panel key (time=$(repr(time_value)), id=$(repr(id_value)))",
        ))

        k = _finite_float(row, state)
        isinteger(k) || throw(ArgumentError("state must be integer-valued; got $k"))
        k >= 0 || throw(ArgumentError("state must be nonnegative; got $k"))
        inv = _finite_float(row, invest)
        ex = _finite_float(row, exit)
        p = _finite_float(row, price)
        q = _finite_float(row, quantity)
        inv >= 0 || throw(ArgumentError("investment must be nonnegative"))
        ex in (0.0, 1.0) || throw(ArgumentError("exit must be coded 0/1"))
        p >= 0 && q >= 0 || throw(ArgumentError("price and quantity must be nonnegative"))

        observed[t, j] = true
        dstate[t, j] = k
        dfirmns[t, j] = id_codes[id_value]
        dinvest[t, j] = inv
        dexit[t, j] = ex
        dprice[t, j] = p
        dquant[t, j] = q
        clusters[t, j] = cluster === nothing ? id_value : _required(row, cluster)
        for (ell, name) in enumerate(demand_instruments)
            Zin[t, j, ell] = _finite_float(row, name)
        end
        for (ell, name) in enumerate(cost_shifters)
            Xcost[t, j, ell] = _finite_float(row, name)
        end
    end

    if balanced && !all(observed)
        missing_cells = count(!, observed)
        throw(ArgumentError("balanced panel requested but $missing_cells firm-time cells are absent"))
    end
    inferred_kmax = maximum(dstate[observed])
    K = kmax === nothing ? max(1, Int(round(inferred_kmax))) : Int(kmax)
    inferred_kmax <= K || throw(ArgumentError(
        "observed state $inferred_kmax exceeds kmax=$K",
    ))
    valid_transitions = if transition_valid === nothing
        _infer_transition_valid(times; expected_time_step)
    else
        bits = BitVector(transition_valid)
        length(bits) == max(T - 1, 0) || throw(ArgumentError(
            "transition_valid must have length T-1",
        ))
        bits
    end
    data = BBLData(
        N, T, num_states(N, K), K,
        dstate, dfirmns, dexit, dinvest, dquant, dprice,
        zeros(0, 0), Float64[], observed, firms, firm_id_at,
        times, market_id, clusters,
        Zin, Xcost, collect(demand_instruments), collect(cost_shifters),
        valid_transitions,
    )
    validate_panel(data; balanced = balanced, allow_gaps = allow_gaps)
    return data
end

"""Split a multi-market Tables.jl long table into independent `BBLData` paths."""
function long_panels(table; market::Symbol, kwargs...)
    groups = Dict{Any,Vector{Any}}()
    for row in _rows(table)
        key = _required(row, market)
        push!(get!(groups, key, Any[]), row)
    end
    isempty(groups) && throw(ArgumentError("long panel is empty"))
    return Dict(key => BBLData(rows; market = market, kwargs...) for (key, rows) in groups)
end

"""Validate dimensions, masks, identifiers, and finite observed values."""
function validate_panel(data::BBLData; balanced::Bool = false, allow_gaps::Bool = true)
    T, N = data.numtimes, data.rlnfirms
    expected = (T, N)
    for (name, value) in ((:dstate, data.dstate), (:dfirmns, data.dfirmns),
                          (:dexit, data.dexit), (:dinvest, data.dinvest),
                          (:dquant, data.dquant), (:dprice, data.dprice),
                          (:observed, data.observed), (:firm_id_at, data.firm_id_at),
                          (:cluster_ids, data.cluster_ids))
        size(value) == expected || throw(ArgumentError("$name has size $(size(value)); expected $expected"))
    end
    (size(data.demand_instruments, 1), size(data.demand_instruments, 2)) == expected ||
        throw(ArgumentError("demand_instruments must have T×N leading dimensions"))
    (size(data.cost_shifters, 1), size(data.cost_shifters, 2)) == expected ||
        throw(ArgumentError("cost_shifters must have T×N leading dimensions"))
    length(data.firm_ids) == N || throw(ArgumentError("firm_ids length mismatch"))
    length(unique(data.firm_ids)) == N || throw(ArgumentError("firm_ids must be unique"))
    length(data.time_ids) == T || throw(ArgumentError("time_ids length mismatch"))
    length(unique(data.time_ids)) == T || throw(ArgumentError("time_ids must be unique"))
    length(data.transition_valid) == max(T - 1, 0) ||
        throw(ArgumentError("transition_valid length mismatch"))
    length(data.demand_instrument_names) == size(data.demand_instruments, 3) ||
        throw(ArgumentError("demand instrument-name count does not match instrument array"))
    length(data.cost_shifter_names) == size(data.cost_shifters, 3) ||
        throw(ArgumentError("cost-shifter name count does not match shifter array"))
    balanced && !all(data.observed) && throw(ArgumentError("panel is not balanced"))
    for matrix in (data.dstate, data.dfirmns, data.dexit, data.dinvest,
                   data.dquant, data.dprice)
        all(isfinite, matrix[data.observed]) || throw(ArgumentError("observed panel values must be finite"))
    end
    all(x -> 0 <= x <= data.kmax, data.dstate[data.observed]) ||
        throw(ArgumentError("observed states must lie in 0:kmax"))
    all(isinteger, data.dstate[data.observed]) ||
        throw(ArgumentError("observed states must be integer-valued"))
    all(I -> data.firm_id_at[I] !== nothing, findall(data.observed)) ||
        throw(ArgumentError("every observed cell must have a persistent firm ID"))
    all(I -> data.firm_id_at[I] === nothing, findall(.!data.observed)) ||
        throw(ArgumentError("unobserved cells must not carry a persistent firm ID"))
    for t in 1:T
        ids_t = filter(!isnothing, collect(@view data.firm_id_at[t, :]))
        length(unique(ids_t)) == length(ids_t) || throw(ArgumentError(
            "a persistent firm ID occupies multiple model slots at time $(repr(data.time_ids[t]))",
        ))
    end
    all(x -> x in (0.0, 1.0), data.dexit[data.observed]) ||
        throw(ArgumentError("observed exit values must be coded 0/1"))
    all(>=(0), data.dinvest[data.observed]) ||
        throw(ArgumentError("observed investment must be nonnegative"))
    all(>=(0), data.dprice[data.observed]) && all(>=(0), data.dquant[data.observed]) ||
        throw(ArgumentError("observed price and quantity must be nonnegative"))
    inactive = data.observed .& (data.dstate .== 0.0)
    if any(inactive)
        all(==(0.0), data.dexit[inactive]) || throw(ArgumentError(
            "state-zero rows are inactive slots and cannot be coded as exits",
        ))
        all(==(0.0), data.dinvest[inactive]) || throw(ArgumentError(
            "state-zero rows are inactive slots and must have zero investment",
        ))
        all(==(0.0), data.dquant[inactive]) || throw(ArgumentError(
            "state-zero rows are inactive slots and must have zero quantity",
        ))
        all(==(0.0), data.dprice[inactive]) || throw(ArgumentError(
            "state-zero rows are inactive slots and must have zero price",
        ))
    end
    if !allow_gaps
        actual_ids = unique(filter(!isnothing, vec(data.firm_id_at)))
        for fid in actual_ids
            idx = sort(unique([I[1] for I in findall(==(fid), data.firm_id_at)]))
            length(idx) == last(idx) - first(idx) + 1 ||
                throw(ArgumentError("firm $(repr(fid)) has an internal gap"))
        end
    end
    return data
end

observed_rows(data::BBLData) = findall(data.observed)

function panel_diagnostics(data::BBLData)
    nobs = count(data.observed)
    possible = data.numtimes * data.rlnfirms
    spells = [count(@view data.observed[:, j]) for j in 1:data.rlnfirms]
    return (
        n_firms = data.rlnfirms,
        n_periods = data.numtimes,
        n_observations = nobs,
        balanced = nobs == possible,
        observation_share = nobs / possible,
        observations_by_firm = spells,
        n_demand_instruments = size(data.demand_instruments, 3),
        n_cost_shifters = size(data.cost_shifters, 3),
        n_persistent_firm_ids = length(unique(filter(!isnothing, vec(data.firm_id_at)))),
        n_valid_transitions = count(data.transition_valid),
        market_id = data.market_id,
    )
end

# Static-profit parameters.
struct ModelParams
    rlnfirms::Int
    wmax::Int
    M::Float64
    estmc::Vector{Float64}
    income::Float64
    alphain::Float64
    betain::Float64
    wstar::Float64
    state_scale::Float64
    state_intercept::Float64
end

# Preserve the original constructor and Gauss state transform.
ModelParams(rlnfirms::Int, wmax::Int, M::Float64, estmc::Vector{Float64},
            income::Float64, alphain::Float64, betain::Float64, wstar::Float64) =
    ModelParams(rlnfirms, wmax, M, estmc, income, alphain, betain, wstar, 1.5, -25.0)

# Dynamic entry/exit parameters. `frequencies1` remains compact-wmax2; the
# preferred `entryllrg` representation is official full-wmax state indexing.
struct EntryParams
    rlnfirms::Int
    wmax2::Int
    nentrysim::Int
    nper::Int
    kmax::Int
    entry_k::Int
    betad::Float64
    frequencies1::Vector{Float64}
    entryllrg::Vector{Float64}
    predinvest::Matrix{Float64}
    predexit::Matrix{Float64}
    newprofit::Matrix{Float64}
    invparams::Vector{Float64}
end

end # module BBLTypes
