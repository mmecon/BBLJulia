using Test
using BBLJulia

include("headless_package_load.jl")
include("config_state_tests.jl")
include("demand_cost_tests.jl")
module EstimationLLRegEntrySuite
include("estimation_llreg_entry.jl")
end
module EstimationWGMIneqSuite
include("estimation_w_gm_ineq.jl")
end
include("inference_panel_resampling.jl")
include("model_regression_tests.jl")
include("continuous_time_validation_tests.jl")
include("gauss_replication_tests.jl")
include("gauss_block_tests.jl")
include("gauss_exact_numerics_tests.jl")
include("confidence_regions.jl")

# This fixture deliberately provides a tiny fake Plots package to exercise
# Julia's weak-dependency extension wiring without initializing a GUI backend.
include("optional_plots_extension.jl")
