module PlotBBL

using ..BBLTypes
using ..BBLStateSpace

export make_bbl_plots

"""
    make_bbl_plots(args...; kwargs...)

Create the standard BBL diagnostic plots. Plotting is an optional feature:
load `Plots` first (`using Plots`) to activate this method when BBLJulia is
used as a package. Keeping Plots optional lets estimation and simulation run
on headless workers without initializing a graphics backend.
"""
function make_bbl_plots(args...; kwargs...)
    throw(ArgumentError(
        "plotting is optional; run `using Plots` before calling " *
        "`BBLJulia.make_bbl_plots`",
    ))
end

"""
    make_bbl_plots(data, profit_matrix, pol_invest, cfg;
                   competitor_state=nothing, true_invest=nothing,
                   true_invest_label="True Policy")

Generates three key visualizations for the BBL model:
1. Static Profits: Profit vs. Own Capital (holding competitors fixed).
2. Investment Policy: Estimated Policy vs. Industry State.
3. Industry Dynamics: Time series of firm capital stocks.
"""
function _make_bbl_plots(plotmod,
                         data::BBLData,
                         profit_matrix::AbstractMatrix{<:Real},
                         pol_invest::AbstractMatrix{<:Real},
                         cfg;
                         competitor_state = nothing,
                         true_invest = nothing,
                         true_invest_label::AbstractString = "True Policy",
                         display_plot::Bool = true)

    println("--- Generating Plots ---")
    
    # 1. SETUP
    # Define a fixed competitor scenario for any configured firm count.  The
    # default preserves [10,5] for the paper's three-firm/kmax=20 calibration
    # and interpolates the same high-to-low profile for other N.
    n_competitors = cfg.rlnfirms - 1
    comp_k_fixed = if competitor_state === nothing
        hi = clamp(round(Int, cfg.kmax / 2), 0, cfg.kmax)
        lo = clamp(round(Int, cfg.kmax / 4), 0, cfg.kmax)
        round.(Int, range(hi, lo; length = n_competitors))
    else
        Int.(collect(competitor_state))
    end
    length(comp_k_fixed) == n_competitors || throw(ArgumentError(
        "competitor_state must have length rlnfirms-1 ($n_competitors)",
    ))
    all(k -> 0 <= k <= cfg.kmax, comp_k_fixed) ||
        throw(ArgumentError("competitor_state entries must lie in 0:kmax"))
    
    k_range = 1:cfg.kmax
    my_profits = zeros(length(k_range))
    my_invest  = zeros(length(k_range))
    
    binom = BBLStateSpace.gen_binom_matrix(cfg.rlnfirms, cfg.kmax)
    
    # 2. DATA EXTRACTION LOOP
    for k_own in k_range
        # Construct the full state vector
        sorted_state = vcat(k_own, comp_k_fixed)
        my_idx_in_sorted = BBLStateSpace.sort_and_track!(sorted_state, 1)
        
        # Encode to get the linear index (w_idx)
        w_idx = BBLStateSpace.encode(sorted_state, binom, cfg.rlnfirms)
        
        # Extract Data
        # A. Static Profit (Firm specific)
        if w_idx <= size(profit_matrix, 2)
            my_profits[k_own] = profit_matrix[my_idx_in_sorted, w_idx]
        end
        
        # B. Policy (Rank-specific for the firm that has k_own in this state)
        if w_idx <= size(pol_invest, 2)
            my_invest[k_own]  = pol_invest[my_idx_in_sorted, w_idx]
        end
    end
    
    # 3. GENERATE PLOTS
    
    # PLOT A: Static Profit Function
    # Shows the incentive to grow: does profit increase with capital?
    p1 = plotmod.plot(k_range, my_profits,
              title="Static Profit Function",
              xlabel="Own Capital Stock", 
              ylabel="Period Profit",
              label="Competitors = $comp_k_fixed",
              lw=3, color=:blue, legend=:bottomright)
    
    # PLOT B: Estimated Investment Policy
    # Shows the recovered behavior from the data
    p2 = plotmod.plot(k_range, my_invest,
              title="Estimated Investment Policy",
              xlabel="Own Capital Stock", 
              ylabel="Investment Level",
              label="Competitors = $comp_k_fixed",
              lw=3, color=:red, legend=:topright)
    if true_invest !== nothing
        length(true_invest) == length(k_range) ||
            throw(ArgumentError("true_invest must have one value per k in 1:kmax"))
        p2 = plotmod.plot!(p2, k_range, true_invest,
                  label=true_invest_label,
                  lw=2, ls=:dash, color=:black)
    end
              
    # PLOT C: Industry Time Series (History)
    # Visualizes the industry structure evolution over time
    rank_labels = permutedims(["Rank $j" for j in 1:data.rlnfirms])
    p3 = plotmod.plot(1:data.numtimes, data.dstate,
              title="Industry Evolution (Simulation)",
              xlabel="Time Period",
              ylabel="Capital Stock",
              label=rank_labels,
              lw=2, alpha=0.8)
              
    # 4. COMBINE AND DISPLAY
    final_plot = plotmod.plot(p1, p2, p3, layout=(3, 1), size=(800, 1000))
    if display_plot
        display(final_plot)
        println("Plots displayed.")
    end
    return final_plot
end

end # module
