module ConfidenceRegions

using Random, Statistics, LinearAlgebra, Dates, TOML, Serialization
using ..BBLTypes
using ..BBLStateSpace
using ..BBLConfig
using ..Estimation
using ..EstProc
using ..DemandCostProc
using ..BertrandProfitProc
using ..GmOpt
using ..WProc
using ..ExactW
using ..SubsampleSE

export InequalityDesign, PayoffConfidenceRegion, PayoffInferenceResult,
       fit_payoff_inputs, payoff_confidence_region, region_from_moments,
       confidence_test, project_region, save_confidence_region

"""Fixed state/focal-rank/alternative-policy restrictions.

Use a prespecified design or a separate pilot sample. Reuse this same design
in the full sample and every subsample; do not select it from fitted violations.
"""
struct InequalityDesign
    states::Vector{Vector{Int}}
    focal::Vector{Int}
    altinvest::Vector{Float64}
    altexit::Vector{Float64}
    function InequalityDesign(states,focal,altinvest,altexit)
        n=length(states)
        n>0 && n==length(focal)==length(altinvest)==length(altexit) ||
            throw(DimensionMismatch("design arrays must be nonempty and equally sized"))
        all(isfinite,altinvest) && all(isfinite,altexit) ||
            throw(ArgumentError("policy shifts must be finite"))
        new([collect(Int,s) for s in states],collect(Int,focal),
            collect(Float64,altinvest),collect(Float64,altexit))
    end
end

struct PayoffConfidenceRegion
    full_moments::Matrix{Float64}
    subsample_moments::Vector{Matrix{Float64}}
    sample_size::Int
    subsample_size::Int
    alpha::Float64
    lower::Vector{Float64} # economic coordinates [xi, phi], not [-xi, phi]
    upper::Vector{Float64}
end

struct PayoffInferenceResult
    ok::Bool
    region::Union{Nothing,PayoffConfidenceRegion}
    message::String
    design::InequalityDesign
    block_starts::Vector{Int}
    failures::Dict{Int,String} # 0 is the full sample
    metadata::Dict{String,Any}
end

function region_from_moments(full,subsamples; sample_size::Int,subsample_size::Int,
                             alpha::Real=.05,lower=[0.,0.],upper=[20.,30.])
    1 < subsample_size < sample_size || throw(ArgumentError("require 1 < b < T"))
    0 < alpha < 1 || throw(ArgumentError("alpha must lie in (0,1)"))
    size(full,1)>0 && size(full,2)==3 && all(isfinite,full) ||
        throw(ArgumentError("full moments must be a finite, nonempty I×3 matrix"))
    length(subsamples)>=2 || throw(ArgumentError("at least two subsamples are required"))
    all(w->size(w)==size(full) && all(isfinite,w),subsamples) ||
        throw(ArgumentError("every subsample must supply the same finite inequality matrix"))
    length(lower)==length(upper)==2 && all(isfinite,lower) && all(isfinite,upper) &&
        all(0 .<= lower .< upper) || throw(ArgumentError("invalid [xi,phi] parameter box"))
    PayoffConfidenceRegion(Matrix{Float64}(full),Matrix{Float64}.(subsamples),
        sample_size,subsample_size,Float64(alpha),Float64.(lower),Float64.(upper))
end

# The fixed number of inequalities is the denominator, including zero rows.
# Dropping different zero rows across resamples would change critical values.
function _criterion(W,xi,phi)
    total=0.0
    @inbounds for i in axes(W,1)
        g=W[i,1]-xi*W[i,2]+phi*W[i,3]
        total += min(g,0)^2
    end
    total/size(W,1)
end

_upper_quantile(values,alpha) = sort(values)[clamp(ceil(Int,(1-alpha)*length(values)),1,length(values))]

"""BBL (2007), section 4.3: invert T Q_T(theta) <= quantile[b Q_b(theta)].

This is a joint region for the true vector (xi,phi), allowing partial
identification. It is not simultaneous coverage of the entire identified set.
Membership is continuous in the supplied parameter coordinates and does not
depend on a plotting grid or an optimizer-selected point estimate.
"""
function confidence_test(r::PayoffConfidenceRegion,theta::AbstractVector{<:Real})
    length(theta)==2 && all(isfinite,theta) || throw(ArgumentError("theta must be finite [xi,phi]"))
    stat=r.sample_size*_criterion(r.full_moments,theta...)
    draws=[r.subsample_size*_criterion(w,theta...) for w in r.subsample_moments]
    critical=_upper_quantile(draws,r.alpha)
    in_box=all(r.lower .<= theta .<= r.upper)
    # No arbitrary additive tolerance: all-zero moments have an exact zero
    # statistic and critical value and are accepted, not divided by zero.
    (; accepted=in_box && stat<=critical,statistic=stat,critical_value=critical,
       in_parameter_box=in_box)
end

function _criterion_bounds(W,xlo,xhi,plo,phi)
    low,high=0.0,0.0
    @inbounds for i in axes(W,1)
        ax,ap=-W[i,2],W[i,3]
        gmin=W[i,1]+min(ax*xlo,ax*xhi)+min(ap*plo,ap*phi)
        gmax=W[i,1]+max(ax*xlo,ax*xhi)+max(ap*plo,ap*phi)
        low+=min(gmax,0)^2
        high+=min(gmin,0)^2
    end
    low/size(W,1),high/size(W,1)
end

"""Conservative outer grid-cell approximation and coordinate projections.

A cell is removed only when interval bounds prove that every parameter in it
is rejected. This retains between-grid accepted points and disconnected parts.
Intervals are hulls of projections, not a rectangular joint confidence region.
`touches_bounds` reports truncation by the researcher's parameter box.
"""
function project_region(r::PayoffConfidenceRegion; xi_points::Int=101,phi_points::Int=121)
    xi_points>=2 && phi_points>=2 || throw(ArgumentError("each grid needs at least two points"))
    xs=collect(range(r.lower[1],r.upper[1];length=xi_points))
    ps=collect(range(r.lower[2],r.upper[2];length=phi_points))
    cells=falses(xi_points-1,phi_points-1)
    critical_upper=zeros(length(r.subsample_moments))
    for j in 1:phi_points-1, i in 1:xi_points-1
        lo,_=_criterion_bounds(r.full_moments,xs[i],xs[i+1],ps[j],ps[j+1])
        for (k,w) in enumerate(r.subsample_moments)
            _,hi=_criterion_bounds(w,xs[i],xs[i+1],ps[j],ps[j+1])
            critical_upper[k]=r.subsample_size*hi
        end
        cells[i,j]=r.sample_size*lo<=_upper_quantile(critical_upper,r.alpha)
    end
    retained=findall(cells)
    isempty(retained) && return (; xi=[NaN,NaN],phi=[NaN,NaN],empty=true,
        touches_bounds=falses(2,2),xi_grid=xs,phi_grid=ps,retained_cells=cells)
    imin,imax=extrema(i[1] for i in retained)
    jmin,jmax=extrema(i[2] for i in retained)
    (; xi=[xs[imin],xs[imax+1]],phi=[ps[jmin],ps[jmax+1]],empty=false,
       touches_bounds=Bool[imin==1 imax==xi_points-1; jmin==1 jmax==phi_points-1],
       xi_grid=xs,phi_grid=ps,retained_cells=cells)
end

"""Fit the observable first stages needed for payoff-region inference.

The data are copied; no point-estimate/curvature/entry-CDF success filter is
applied. A flat payoff criterion is allowed. Actual first-stage failures stop
inference. Empirical IV retains the external-instrument and strength checks.
"""
function fit_payoff_inputs(data::BBLData,cfg;
                           replication_mode::Symbol=:gauss,
                           demand_method::Symbol=:iv,demand_cluster=:time,
                           require_external_instruments::Bool=demand_method===:iv,
                           min_first_stage_f::Real=10.,cost_structure::Symbol=:symmetric)
    isfinite(min_first_stage_f) && min_first_stage_f>0 ||
        throw(ArgumentError("min_first_stage_f must be finite and positive"))
    sample=deepcopy(data)
    prepared=prepare_empirical_data(sample,cfg)
    dc=estimate_demand_and_cost(sample,cfg;method=demand_method,cluster=demand_cluster,
                               require_external_instruments,cost_structure)
    dc.ok || error("demand/cost first stage: $(dc.message)")
    if demand_method===:iv
        isfinite(dc.first_stage_f) && dc.first_stage_f>=min_first_stage_f ||
            error("weak demand first stage: F=$(dc.first_stage_f)")
    end
    isempty(prepared.raw_obs_estproc) && error("no policy observations")
    sample.invmat=reduce(vcat,permutedims.(prepared.raw_obs_estproc))
    inv,ex=estimate_policy_functions(sample,cfg.state_scale .* cfg.invbw,
        cfg.state_scale .* cfg.exitbw;state_scale=cfg.state_scale,
        state_intercept=cfg.state_intercept,replication_mode,verbose=false)
    isempty(prepared.raw_obs_gmopt) && error("no transition observations")
    sample.invmat=reduce(vcat,permutedims.(prepared.raw_obs_gmopt))
    a,delta,td=estimate_investment_params_optim(sample;
        period_ids=prepared.period_idx_gmopt,return_diagnostics=true)
    td.converged && td.n_groups>=2 || error("transition first stage did not converge")
    entry,ed=estimate_entry_policy(prepared.entry_per_period,cfg,
        cfg.state_scale .* cfg.entrybw;state_scale=cfg.state_scale,
        state_intercept=cfg.state_intercept,verbose=false,return_diagnostics=true)
    mp=ModelParams(cfg.rlnfirms,cfg.wmax,cfg.M,dc.estmc,cfg.income,
        dc.alpha_hat,dc.beta_hat,cfg.wstar,cfg.state_scale,cfg.state_intercept)
    profit=statprofs(mp,cfg.kmax;replication_mode)
    inputs=WSimParams(cfg.rlnfirms,cfg.kmax,cfg.entry_k,1,cfg.nper,cfg.betad,
                     [a,delta],inv,ex,profit,entry)
    metadata=Dict{String,Any}("alpha"=>dc.alpha_hat,"beta"=>dc.beta_hat,
        "mc"=>dc.estmc,"a"=>a,"delta"=>delta,"entry_opportunities"=>ed.n_opportunities,
        "transition_groups"=>td.n_groups,"first_stage_f"=>dc.first_stage_f)
    (; inputs,metadata)
end

"""Fit BBL payoff confidence regions using distinct contiguous subsamples.

No failed block is discarded or replaced. Any full-sample or block failure
returns `ok=false, region=nothing`, retaining all attempted block errors.
`fit_fn` is an injection point for a deliberately specified first-stage model;
the default re-estimates demand/cost, policies, transitions and entry CCPs.
"""
function payoff_confidence_region(data::BBLData,cfg,design::InequalityDesign;
                                  subsample_length::Int=cfg.subsamplen,
                                  nsubsamples::Int=min(199,data.numtimes-subsample_length+1),
                                  alpha::Real=.05,
                                  lower=[0.,0.],upper=[20.,30.],
                                  rng::AbstractRNG=MersenneTwister(20261021),
                                  fit_fn::Function=fit_payoff_inputs,
                                  verbose::Bool=true,fit_kwargs...)
    T=data.numtimes; b=subsample_length
    1<b<T || throw(ArgumentError("require 1 < block length < panel length"))
    0<alpha<1 || throw(ArgumentError("alpha must lie in (0,1)"))
    length(lower)==length(upper)==2 && all(isfinite,lower) && all(isfinite,upper) &&
        all(0 .<= lower .< upper) || throw(ArgumentError("invalid [xi,phi] parameter box"))
    ceil(Int,1/alpha)<=nsubsamples<=T-b+1 || throw(ArgumentError(
        "request at least ceil(1/alpha) and at most T-b+1 distinct subsamples"))
    all(data.transition_valid) || throw(ArgumentError(
        "confidence-region subsampling requires one contiguous regularly spaced path"))
    # Validate the entire design before fitting or consuming resampling draws.
    tab=gen_binom_matrix(cfg.rlnfirms,cfg.kmax)
    for (state,me) in zip(design.states,design.focal)
        encode(state,tab,cfg.rlnfirms)
        1<=me<=cfg.rlnfirms && state[me]>0 || throw(ArgumentError("invalid focal rank"))
    end
    starts=randperm(rng,T-b+1)[1:nsubsamples]
    failures=Dict{Int,String}()
    meta=Dict{String,Any}("method"=>"BBL_4.3_pointwise_subsample_inversion",
        "sample_size"=>T,"subsample_size"=>b,"alpha"=>Float64(alpha),
        "nsubsamples"=>nsubsamples,"n_inequalities"=>length(design.states),
        "evaluation"=>"exact_infinite_horizon","created_at"=>string(now()),
        "fit_options"=>Dict(string(k)=>string(v) for (k,v) in fit_kwargs))
    full=nothing
    function moments(sample)
        fit=fit_fn(sample,cfg;fit_kwargs...)
        W=exact_wvector(design.altinvest,design.altexit,design.states,design.focal,fit.inputs)
        W,fit.metadata
    end
    try
        full,meta["full_sample_first_stage"]=moments(data)
    catch err
        failures[0]=sprint(showerror,err)
        return PayoffInferenceResult(false,nothing,"full-sample fit failed",design,starts,failures,meta)
    end
    subs=Matrix{Float64}[]
    block_meta=Dict{String,Any}[]
    for (k,start) in enumerate(starts)
        try
            W,info=moments(block_subsample(data,start,b))
            push!(subs,W)
            push!(block_meta,merge(Dict("block"=>k,"start"=>start),info))
        catch err
            failures[k]=sprint(showerror,err)
        end
        verbose && (k==1 || k%10==0 || k==nsubsamples) &&
            (println("Confidence-region first stages: $k/$nsubsamples; failures=$(length(failures))");flush(stdout))
    end
    meta["subsample_first_stages"]=block_meta
    if !isempty(failures)
        return PayoffInferenceResult(false,nothing,
            "$(length(failures)) subsamples failed; no selected-sample confidence region reported",
            design,starts,failures,meta)
    end
    region=region_from_moments(full,subs;sample_size=T,subsample_size=b,alpha,lower,upper)
    PayoffInferenceResult(true,region,"completed",design,starts,failures,meta)
end

"""Save an auditable inference result without overwriting previous output."""
function save_confidence_region(directory::AbstractString,result::PayoffInferenceResult;
                                xi_points::Int=101,phi_points::Int=121)
    ispath(directory) && throw(ArgumentError("output directory already exists: $directory"))
    mkpath(directory)
    serialize(joinpath(directory,"confidence_region.jls"),result)
    payload=copy(result.metadata)
    payload["ok"]=result.ok; payload["message"]=result.message
    payload["block_starts"]=result.block_starts
    payload["failures"]=Dict(string(k)=>v for (k,v) in result.failures)
    if result.ok
        projection=project_region(result.region;xi_points,phi_points)
        payload["xi_projection"]=projection.xi; payload["phi_projection"]=projection.phi
        payload["empty_outer_region"]=projection.empty
        payload["touches_bounds"]=[collect(row) for row in eachrow(projection.touches_bounds)]
        payload["parameter_lower"]=result.region.lower
        payload["parameter_upper"]=result.region.upper
        payload["xi_grid"]=projection.xi_grid; payload["phi_grid"]=projection.phi_grid
        payload["retained_cells"]=[collect(Tuple(i)) for i in findall(projection.retained_cells)]
    end
    open(joinpath(directory,"summary.toml"),"w") do io
        TOML.print(io,payload)
    end
    abspath(directory)
end
end
