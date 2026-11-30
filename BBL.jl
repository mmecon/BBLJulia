module BBL

# Single compatibility wrapper. The package entry point includes this file, and
# existing scripts may continue using `include("BBL.jl"); using .BBL...`.
# Keep this list in dependency order.
include("BBLStateSpace.jl")
include("BBLTypes.jl")
include("BBLConfig.jl")
include("LLReg.jl")
include("BertrandProfitProc.jl")
include("DemandCostProc.jl")
include("EstProc.jl")
include("GmOpt.jl")
include("MomentIdentification.jl")
include("IneqProc.jl")
include("EstEntryProc.jl")
include("PlotBBL.jl")
include("WProc.jl")
include("ExactW.jl")
include("DGPSim.jl")
include("Estimation.jl")
include("SubsampleSE.jl")
include("BootstrapCI.jl")
include("ConfidenceRegions.jl")
include("LoadEquil.jl")
include("PakesMcGuire.jl")
include("ContinuousTime.jl")
include("Model.jl")
include("RegulatoryGames.jl")

end
