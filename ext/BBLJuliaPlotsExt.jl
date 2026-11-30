module BBLJuliaPlotsExt

using BBLJulia
using Plots

import BBLJulia: make_bbl_plots

function make_bbl_plots(data::BBLJulia.BBLData,
                        profit_matrix::AbstractMatrix{<:Real},
                        pol_invest::AbstractMatrix{<:Real},
                        cfg;
                        kwargs...)
    return BBLJulia.PlotBBL._make_bbl_plots(
        Plots,
        data,
        profit_matrix,
        pol_invest,
        cfg;
        kwargs...,
    )
end

end # module BBLJuliaPlotsExt
