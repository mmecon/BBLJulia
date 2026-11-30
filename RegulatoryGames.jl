module RegulatoryGames

using ..BBLTypes
using ..BBLStateSpace
using ..BertrandProfitProc
using Statistics
using Random

export RegParams, TechRaceParams,
       calc_emissions, calc_excess_A,
       payoff_game_A, clear_credit_market,
       evolve_tech_race

# ==============================================================================
# 1. Configuration Structures
# ==============================================================================

"""
    RegParams

Regulatory environment parameters:

  • `target_co2`   :: τ_t — regulatory fleet CO₂ target (g/km).
  • `penalty_A`    :: λᴬ — per-unit penalty in Game A (€/gram/vehicle).
  • `penalty_short`:: penalty for being short credits in Game B (e.g. €/gram).
  • `base_e`       :: baseline emissions when technology index k = 0.
  • `e_decay`      :: emissions decay per unit of technology (higher k → lower e).

The emissions mapping is:
    e(k) = max(0, base_e - e_decay * k)
"""
struct RegParams
    target_co2::Float64
    penalty_A::Float64
    penalty_short::Float64
    base_e::Float64
    e_decay::Float64
end

"""
    TechRaceParams

Parameters for the technology race (Game C):

  • `a_EV`   :: intensity parameter for EV R&D (success prob).
  • `a_ICE`  :: intensity parameter for ICE R&D (success prob).
  • `kmin`   :: minimum technology index (usually 1 for active firms).
  • `kmax`   :: maximum technology index.
"""
struct TechRaceParams
    a_EV::Float64
    a_ICE::Float64
    kmin::Int
    kmax::Int
end

function _validate_regparams(p::RegParams)
    all(isfinite, (p.target_co2, p.penalty_A, p.penalty_short,
                   p.base_e, p.e_decay)) ||
        throw(ArgumentError("all regulatory parameters must be finite"))
    p.target_co2 >= 0 || throw(ArgumentError("target_co2 must be nonnegative"))
    p.penalty_A >= 0 || throw(ArgumentError("penalty_A must be nonnegative"))
    p.penalty_short >= 0 ||
        throw(ArgumentError("penalty_short must be nonnegative"))
    p.base_e >= 0 || throw(ArgumentError("base_e must be nonnegative"))
    p.e_decay >= 0 || throw(ArgumentError("e_decay must be nonnegative"))
    return p
end

function _validate_techparams(p::TechRaceParams)
    isfinite(p.a_EV) && p.a_EV >= 0 ||
        throw(ArgumentError("a_EV must be finite and nonnegative"))
    isfinite(p.a_ICE) && p.a_ICE >= 0 ||
        throw(ArgumentError("a_ICE must be finite and nonnegative"))
    p.kmin <= p.kmax || throw(ArgumentError("kmin must not exceed kmax"))
    return p
end

# ==============================================================================
# 2. Emissions Accounting
# ==============================================================================

"""
    calc_emissions(k::Integer, p::RegParams) -> Float64

Maps a *technology state* `k` to an emissions value.

Higher `k` = better technology = lower emissions, via:
    e(k) = max(0, p.base_e - p.e_decay * k)

If `k ≤ 0`, the firm is treated as inactive and returns 0.0 emissions.
"""
function calc_emissions(k::Integer, p::RegParams)
    _validate_regparams(p)
    if k <= 0
        return 0.0
    end
    return max(0.0, p.base_e - p.e_decay * k)
end

"""
    calc_excess_A(tech_state::AbstractVector{<:Integer},
                  quantities::AbstractVector{<:Real},
                  p::RegParams)

Computes, for Game A, firm-level excess emissions x_it (g/km) as:

    x_it = max(e_it - τ_t, 0),

where `e_it` is mapped from the scalar technology state `tech_state[i]`
using `calc_emissions`, and `τ_t = p.target_co2`.

Returns a vector `excess::Vector{Float64}` with the same length as `tech_state`.

Note: This is one-sided (only deficits). Game B needs *signed* deviations.
"""
function calc_excess_A(tech_state::AbstractVector{<:Integer},
                       quantities::AbstractVector{<:Real},
                       p::RegParams)
    n = length(tech_state)
    length(quantities) == n ||
        throw(ArgumentError("tech_state and quantities must have the same length"))
    _validate_regparams(p)
    all(x -> isfinite(x) && x >= 0, quantities) ||
        throw(ArgumentError("quantities must be finite and nonnegative"))

    excess = zeros(Float64, n)

    for i in 1:n
        if tech_state[i] <= 0 || quantities[i] <= 1e-6
            # Inactive or essentially no sales → no excess
            continue
        end

        e_val = calc_emissions(tech_state[i], p)
        excess[i] = max(0.0, e_val - p.target_co2)
    end

    return excess
end

# ==============================================================================
# 3. Game A: Direct Penalties
# ==============================================================================

"""
    payoff_game_A(base_profit::Real,
                  excess::Real,
                  quantity::Real,
                  p::RegParams) -> Float64

Implements Game A's regulatory cost:

    C_reg^A = λᴬ * x_it * q_it,

where `x_it = excess` (g/km) and `q_it = quantity` (units sold).

Returns the net payoff:

    π_it^A = base_profit - C_reg^A
"""
function payoff_game_A(base_profit::Real,
                       excess::Real,
                       quantity::Real,
                       p::RegParams)
    _validate_regparams(p)
    isfinite(base_profit) || throw(ArgumentError("base_profit must be finite"))
    isfinite(excess) && excess >= 0 ||
        throw(ArgumentError("excess must be finite and nonnegative"))
    isfinite(quantity) && quantity >= 0 ||
        throw(ArgumentError("quantity must be finite and nonnegative"))
    reg_cost = p.penalty_A * excess * quantity
    return float(base_profit) - reg_cost
end

# ==============================================================================
# 4. Game B: Credit Market Clearing
# ==============================================================================

"""
    clear_credit_market(tech_state::AbstractVector{<:Integer},
                        quantities::AbstractVector{<:Real},
                        p::RegParams)

Implements a one-period credit-clearing mechanism for Game B.

For each firm i, define the *signed* emissions deviation (per vehicle):

    d_it = e_it - τ_t,     (can be positive or negative)

and the net emissions position:

    net_i = d_it * q_it.

Then:

Actual trade is `min(total demand, total supply)` and is allocated pro rata on
each side, so inter-firm payments sum to zero. Uncovered positive positions pay
`penalty_short` per unit. The default return remains
`(net_costs, kappa, net_positions)`; `detailed=true` returns a named tuple with
trade transfers, penalties, purchases, sales, and unmet deficits separately.
"""
function clear_credit_market(tech_state::AbstractVector{<:Integer},
                             quantities::AbstractVector{<:Real},
                             p::RegParams;
                             friction_price::Real = 0.1,
                             detailed::Bool = false)
    n = length(tech_state)
    length(quantities) == n ||
        throw(ArgumentError("tech_state and quantities must have the same length"))
    _validate_regparams(p)
    all(x -> isfinite(x) && x >= 0, quantities) ||
        throw(ArgumentError("quantities must be finite and nonnegative"))
    isfinite(friction_price) && friction_price >= 0 ||
        throw(ArgumentError("friction_price must be finite and nonnegative"))

    net_positions = zeros(Float64, n)

    for i in 1:n
        if tech_state[i] <= 0 || quantities[i] <= 1e-6
            continue
        end
        e_val = calc_emissions(tech_state[i], p)
        d_it = e_val - p.target_co2      # signed deviation
        net_positions[i] = d_it * quantities[i]
    end

    credit_demand = max.(net_positions, 0.0)
    credit_supply = max.(-net_positions, 0.0)
    total_demand = sum(credit_demand)
    total_supply = sum(credit_supply)
    traded_credits = min(total_demand, total_supply)

    # Without explicit bid/ask curves only a bounded reduced-form price can be
    # identified.  Crucially, quantities traded are rationed to actual supply.
    kappa = if traded_credits <= 0.0
        0.0
    elseif total_demand > total_supply
        p.penalty_short
    else
        min(friction_price, p.penalty_short)
    end

    purchases = total_demand > 0 ?
                traded_credits .* credit_demand ./ total_demand : zeros(n)
    sales = total_supply > 0 ?
            traded_credits .* credit_supply ./ total_supply : zeros(n)
    trade_transfers = kappa .* (purchases .- sales)
    unmet_deficits = credit_demand .- purchases
    shortfall_penalties = p.penalty_short .* unmet_deficits
    net_costs = trade_transfers .+ shortfall_penalties

    # Inter-firm credit payments clear exactly; regulator receipts are reported
    # separately through shortfall penalties.
    abs(sum(trade_transfers)) <= 1e-8 * max(1.0, traded_credits) ||
        error("internal credit-clearing imbalance")

    if detailed
        return (; net_costs, kappa, net_positions, trade_transfers,
                shortfall_penalties, purchases, sales, unmet_deficits,
                traded_credits)
    end
    return net_costs, kappa, net_positions
end

# ==============================================================================
# 5. Game C: Technology Race Transition
# ==============================================================================

"""
    evolve_tech_race(k_EV::Integer,
                     k_ICE::Integer,
                     inv_EV::Real,
                     inv_ICE::Real,
                     tech_p::TechRaceParams;
                     global_shock::Bool = false,
                     rng = Random.default_rng())

Evolves the EV and ICE technology stocks for Game C.

Success probabilities (logistic in investment):

    p_success_EV  = (a_EV  * inv_EV)  / (1 + a_EV  * inv_EV)
    p_success_ICE = (a_ICE * inv_ICE) / (1 + a_ICE * inv_ICE)

On success, the corresponding technology index increases by 1.
If `global_shock == true`, both indices are hit by a one-step negative shock
in the same period.

The next-period tech levels are:

    k_EV_next  = clamp(k_EV  + (success_EV  ? 1 : 0) - (global_shock ? 1 : 0),
                       tech_p.kmin, tech_p.kmax)

    k_ICE_next = clamp(k_ICE + (success_ICE ? 1 : 0) - (global_shock ? 1 : 0),
                       tech_p.kmin, tech_p.kmax)

Returns `(k_EV_next::Int, k_ICE_next::Int)`.
"""
function evolve_tech_race(k_EV::Integer,
                          k_ICE::Integer,
                          inv_EV::Real,
                          inv_ICE::Real,
                          tech_p::TechRaceParams;
                          global_shock::Bool = false,
                          rng::AbstractRNG = Random.default_rng())

    _validate_techparams(tech_p)
    tech_p.kmin <= k_EV <= tech_p.kmax ||
        throw(ArgumentError("k_EV must lie in kmin:kmax"))
    tech_p.kmin <= k_ICE <= tech_p.kmax ||
        throw(ArgumentError("k_ICE must lie in kmin:kmax"))
    isfinite(inv_EV) && inv_EV >= 0 ||
        throw(ArgumentError("inv_EV must be finite and nonnegative"))
    isfinite(inv_ICE) && inv_ICE >= 0 ||
        throw(ArgumentError("inv_ICE must be finite and nonnegative"))

    # EV tech evolution
    p_ev  = (tech_p.a_EV * inv_EV) / (1.0 + tech_p.a_EV * inv_EV)
    p_ev  = clamp(p_ev, 0.0, 1.0)
    success_ev = rand(rng) < p_ev
    Δ_EV = (success_ev ? 1 : 0) - (global_shock ? 1 : 0)
    next_EV = clamp(Int(k_EV + Δ_EV), tech_p.kmin, tech_p.kmax)

    # ICE tech evolution (often assumed somewhat harder to improve)
    p_ice_raw = tech_p.a_ICE * inv_ICE
    p_ice = p_ice_raw / (1.0 + p_ice_raw)
    p_ice = clamp(p_ice, 0.0, 1.0)
    success_ice = rand(rng) < p_ice
    Δ_ICE = (success_ice ? 1 : 0) - (global_shock ? 1 : 0)
    next_ICE = clamp(Int(k_ICE + Δ_ICE), tech_p.kmin, tech_p.kmax)

    return next_EV, next_ICE
end

end # module
