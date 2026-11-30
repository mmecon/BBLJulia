module BBLJulia

# Keep one implementation source so package use and legacy `include("BBL.jl")`
# cannot drift apart.
include(joinpath(@__DIR__, "..", "BBL.jl"))

const BBLStateSpace = BBL.BBLStateSpace
const BBLTypes = BBL.BBLTypes
const BBLConfig = BBL.BBLConfig
const LLReg = BBL.LLReg
const BertrandProfitProc = BBL.BertrandProfitProc
const DemandCostProc = BBL.DemandCostProc
const EstProc = BBL.EstProc
const GmOpt = BBL.GmOpt
const IneqProc = BBL.IneqProc
const EstEntryProc = BBL.EstEntryProc
const PlotBBL = BBL.PlotBBL
const WProc = BBL.WProc
const ExactW = BBL.ExactW
const ConfidenceRegions = BBL.ConfidenceRegions
const DGPSim = BBL.DGPSim
const Estimation = BBL.Estimation
const SubsampleSE = BBL.SubsampleSE
const BootstrapCI = BBL.BootstrapCI
const LoadEquil = BBL.LoadEquil
const PakesMcGuire = BBL.PakesMcGuire
const ContinuousTime = BBL.ContinuousTime
const Model = BBL.Model
const RegulatoryGames = BBL.RegulatoryGames

using .BBL.BBLTypes: BBLData, ModelParams, EntryParams, long_panels,
                     validate_panel, panel_diagnostics, observed_rows
using .BBL.BBLConfig: get_params, validate_config, state_to_quality,
                      quality_to_state, StateTransformCalibration,
                      calibrate_state_transform, discretize_quality
using .BBL.Estimation: EstimateResult, StageDiagnostic, estimate_from_sim,
                       estimate_from_data, prepare_empirical_data, pack_params,
                       save_estimate, save_checkpoint, load_checkpoint
using .BBL.BootstrapCI: bootstrap_ci, monte_carlo_ci, empirical_bootstrap,
                        percentile_ci, summarize
using .BBL.ConfidenceRegions: InequalityDesign, PayoffConfidenceRegion,
    PayoffInferenceResult, payoff_confidence_region, confidence_test,
    project_region, save_confidence_region
using .BBL.SubsampleSE: subsample_se, block_subsample, moving_block_indices,
                        resample_periods
using .BBL.LoadEquil: load_equilibrium, find_equilibrium_dir
using .BBL.Model: BBLModel, solve!, simulate, describe, compare
using .BBL.PlotBBL: make_bbl_plots

export BBL,
       BBLStateSpace, BBLTypes, BBLConfig, LLReg, BertrandProfitProc,
       DemandCostProc, EstProc, GmOpt, IneqProc, EstEntryProc, PlotBBL,
       WProc, DGPSim, Estimation, SubsampleSE, BootstrapCI, LoadEquil,
       ExactW, ConfidenceRegions, InequalityDesign, PayoffConfidenceRegion,
       PayoffInferenceResult, payoff_confidence_region, confidence_test,
       project_region, save_confidence_region,
       PakesMcGuire, ContinuousTime, Model, RegulatoryGames,
       BBLData, ModelParams, EntryParams, long_panels, validate_panel,
       panel_diagnostics, observed_rows,
       get_params, validate_config, state_to_quality, quality_to_state,
       StateTransformCalibration, calibrate_state_transform,
       discretize_quality,
       EstimateResult, StageDiagnostic, estimate_from_sim, estimate_from_data,
       prepare_empirical_data, pack_params, save_estimate, save_checkpoint,
       load_checkpoint, bootstrap_ci, monte_carlo_ci, empirical_bootstrap,
       percentile_ci, summarize, subsample_se, block_subsample,
       moving_block_indices, resample_periods,
       load_equilibrium, find_equilibrium_dir,
       BBLModel, solve!, simulate, describe, compare,
       make_bbl_plots

end # module BBLJulia
